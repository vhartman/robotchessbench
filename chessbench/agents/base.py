"""Base agent interface, persistent background thread executor, and dynamic plugin loader."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import replace as dataclass_replace
import importlib
import importlib.util
import os
import threading
import time
from typing import Callable, Dict, Optional, Union

from chessbench.config import Color
from chessbench.env.types import EnvInfo, Observation, RobotAction
from chessbench.env.chess_env import DualObservation


class ChessAgent(ABC):
    """Base interface for all ChessBench agents (classical, RL, VLA, LLM, or hybrid)."""

    def __init__(self, name: Optional[str] = None) -> None:
        self.name = name or self.__class__.__name__
        self.color: Color = Color.WHITE
        self.env_info: Optional[EnvInfo] = None

    def setup(self, color: Color, env_info: EnvInfo) -> None:
        """Called once before `run_game` starts. Agents may precompute IK tables or warm up models here."""
        self.color = color
        self.env_info = env_info

    def update(self, obs: Union[Observation, DualObservation]) -> None:
        """Receive latest observation (called every step, including during opponent's turn!)."""
        player_obs = obs.for_player(self.color) if isinstance(obs, DualObservation) else obs
        self.on_obs(player_obs)

    def on_obs(self, obs: Observation) -> None:
        """Override in subclasses to consume per-player `Observation`."""
        pass

    @abstractmethod
    def get_action(self) -> RobotAction:
        """Return robot action for the current control step."""

    def close(self) -> None:
        """Release any background threads, subprocesses, or GPU resources."""
        pass


class AsyncAgentExecutor(ChessAgent):
    """Runs any `ChessAgent` in a persistent background thread for non-blocking real-time execution.

    While the background agent is computing (e.g. a heavy VLM/VLA forward pass or motion planner),
    `get_action()` immediately returns the most recent action emitted by the agent (defaulting to
    `RobotAction.hold()`), so the MuJoCo physics clock continues ticking realistically.
    During the opponent's turn, observations continue streaming into the background thread so the
    agent gets real persistent pondering compute.
    """

    def __init__(self, inner: ChessAgent, poll_sleep_sec: float = 0.002) -> None:
        super().__init__(name=f"Async({inner.name})")
        self.inner = inner
        self.poll_sleep_sec = poll_sleep_sec
        self._lock = threading.Lock()
        self._latest_obs: Optional[Observation] = None
        self._obs_seq: int = 0
        self._processed_seq: int = -1
        self._latest_action: RobotAction = RobotAction.hold()
        self._worker_busy: bool = False
        self._last_images: Dict[str, object] = {}
        self._last_depths: Dict[str, object] = {}
        self._prev_is_my_turn: Optional[bool] = None
        self._pending_turn_edge_obs: Optional[Observation] = None
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def setup(self, color: Color, env_info: EnvInfo) -> None:
        super().setup(color, env_info)
        self.inner.setup(color, env_info)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=self.poll_sleep_sec)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            with self._lock:
                edge_obs = self._pending_turn_edge_obs
                self._pending_turn_edge_obs = None
                obs = self._latest_obs
                seq = self._obs_seq
                if edge_obs is None and (obs is None or seq == self._processed_seq):
                    continue
                self._worker_busy = True
            try:
                if edge_obs is not None and edge_obs is not obs:
                    self.inner.on_obs(edge_obs)
                if obs is not None:
                    self.inner.on_obs(obs)
                    act = self.inner.get_action()
                else:
                    act = self.inner.get_action()
            finally:
                with self._lock:
                    self._worker_busy = False
            with self._lock:
                self._latest_action = act
                self._processed_seq = seq

    def on_obs(self, obs: Observation) -> None:
        # Materialize lazy EGL/OpenGL camera dicts on the MAIN thread before handing off to the
        # background worker thread (calling mujoco.Renderer from a worker thread segfaults EGL!).
        has_lazy_img = hasattr(obs.images, "_loaders")
        has_lazy_dep = hasattr(obs.depths, "_loaders")
        turn_changed = self._prev_is_my_turn is not None and obs.is_my_turn != self._prev_is_my_turn
        if has_lazy_img or has_lazy_dep:
            with self._lock:
                busy = self._worker_busy
            if (not busy) or turn_changed:
                mat_img = {k: obs.images[k] for k in obs.images} if has_lazy_img else obs.images
                mat_dep = {k: obs.depths[k] for k in obs.depths} if has_lazy_dep else obs.depths
                self._last_images = mat_img
                self._last_depths = mat_dep
            else:
                mat_img = self._last_images if has_lazy_img else obs.images
                mat_dep = self._last_depths if has_lazy_dep else obs.depths
            obs = dataclass_replace(obs, images=mat_img, depths=mat_dep)
        with self._lock:
            if self._prev_is_my_turn is True and not obs.is_my_turn:
                # Never drop a 1-step `is_my_turn: True -> False` transition (e.g. vs instant magic opponent).
                self._pending_turn_edge_obs = obs
            self._prev_is_my_turn = obs.is_my_turn
            self._latest_obs = obs
            self._obs_seq += 1
        self._wake_event.set()

    def get_action(self) -> RobotAction:
        with self._lock:
            act = self._latest_action
            if act.magic_uci is not None:
                # Magic moves are one-shot commands; revert to hold once dispatched.
                self._latest_action = RobotAction.hold()
            return act

    def close(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.inner.close()


AGENT_REGISTRY: Dict[str, Callable[..., ChessAgent]] = {}


def register_agent(name: str, factory: Callable[..., ChessAgent]) -> None:
    AGENT_REGISTRY[name.lower()] = factory


def _parse_kv_opts(opt_str: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not opt_str.strip():
        return out
    for part in opt_str.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def load_external_agent(spec: str, **kwargs) -> ChessAgent:
    """Load an external user agent/VLA from `path/to/file.py:ClassName` or `pkg.mod:ClassName`."""
    if ":" not in spec:
        raise ValueError(
            f"Unknown agent {spec!r}. Use a built-in name ({list(AGENT_REGISTRY)}) "
            f"or 'path/to/my_agent.py:MyAgentClass'."
        )
    mod_part, cls_part = spec.split(":", 1)
    # Check if trailing options were provided like `my_agent.py:MyVLA:lr=1`
    extra_opts: Dict[str, str] = {}
    if ":" in cls_part:
        cls_part, opt_s = cls_part.split(":", 1)
        extra_opts = _parse_kv_opts(opt_s)

    if mod_part.endswith(".py") or os.path.isfile(mod_part):
        abspath = os.path.abspath(mod_part)
        mod_name = f"_chessbench_ext_{os.path.splitext(os.path.basename(abspath))[0]}"
        spec_obj = importlib.util.spec_from_file_location(mod_name, abspath)
        if spec_obj is None or spec_obj.loader is None:
            raise ImportError(f"Could not load Python file {abspath}")
        module = importlib.util.module_from_spec(spec_obj)
        spec_obj.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_part)

    target = getattr(module, cls_part)
    merged_kwargs = {**extra_opts, **kwargs}
    return target(**merged_kwargs)


def make_agent(spec: str, seed: int = 0) -> ChessAgent:
    """Instantiate any built-in or external custom/VLA agent from a string specification.

    Examples:
      - `'simple'` or `'simple:depth=2,speed=0.30'`
      - `'fast'` or `'fast:depth=3,speed=0.65'`
      - `'magic'` or `'magic:delay=1.5,depth=2'`
      - `'random'`
      - `'examples/custom_vla_policy.py:DemoVLAPolicy'`
    """
    spec = spec.strip()
    base_name = spec.split(":", 1)[0].lower()
    if base_name in AGENT_REGISTRY:
        opt_str = spec.split(":", 1)[1] if ":" in spec else ""
        opts = _parse_kv_opts(opt_str)
        merged = {"seed": seed, **opts}
        return AGENT_REGISTRY[base_name](**merged)
    return load_external_agent(spec)
