# RobotChessBench: Over-the-Board Robotic Bullet Chess Benchmark

**RobotChessBench** is a robotic manipulation benchmark (MuJoCo + zero-shot NVIDIA PhysX 5 / SAPIEN 3 transfer) where **speed, accuracy, and long-horizon physical reliability** all matter simultaneously. Two robots sit across a chessboard with a physical spring-loaded chess clock and capture trays, playing bullet chess under real FIDE over-the-board rules:

- **Physical Clock Completion**: A turn only ends when the robot physically depresses its side of the chess clock *and* the continuous 3D board state matches a legal chess move.
- **FIDE Piece-Restoration Penalty**: If a policy knocks over a piece, drops a piece between squares, or leaves a captured piece on the board, pressing the clock is **rejected**—the robot must physically restore the displaced piece(s) on its own ticking clock time.
- **ELO Leaderboard**: Compare wildly different approaches—classical manipulation stacks, Vision-Language Models (VLMs), Vision-Language-Action (VLA) models, RL policies, or interactive human play—directly head-to-head via calibrated Stockfish-17 ELO ratings.

---

## Installation

```bash
pip install -e ".[dev]"
```

Optional extras:
- `pip install -e ".[physx]"` — NVIDIA PhysX 5 (`sapien`) zero-shot sim-to-sim transfer backend (`--sim-backend sapien`).
- `pip install -e ".[vhacd]"` — PyBullet V-HACD convex decomposition (optional; Staunton pieces automatically use pure-`trimesh` multi-slab convex hulls when `pybullet` is not installed).
- `pip install -e ".[rl]"` — JAX (`jax`) for running the residual tracking / contact recovery training scripts under `chessbench/rl/`.
- `pip install -e ".[video]"` — `imageio-ffmpeg` for MP4 export via `--video`.

The built-in C chess engine (`chessbench/chess_core/fast_engine.c`) compiles automatically on first use via `gcc -O3`. To play against Stockfish UCI anchors (`magic_sf1320`..`magic_sf2500`, `apex:engine=stockfish_3000`), install Stockfish on your `PATH` (e.g. `sudo apt install stockfish`) or place a binary at `chessbench/chess_core/bin/stockfish`.

---

## Quickstart

### Live Web Interface (MuJoCo Server)

```bash
python3 main.py --web --white human --black apex --robot-black agilus --ee-black finray --pieces staunton
# Open http://127.0.0.1:8080 in your browser
```

### Pure-Browser Demo (MuJoCo WASM, No Server Needed)

```bash
python3 -m http.server 8000 --directory web_demo
# Open http://127.0.0.1:8000 in your browser (supports drag-and-drop, premoves, untimed human mode, & selectable ELO)
```

### Physical 1v1 Bullet Match (`RealMed` Dynamics + Staunton Pieces)

```bash
python3 main.py \
  --white apex \
  --black apex \
  --pieces staunton \
  --robot-white agilus \
  --ee-white finray \
  --robot-black fanuc \
  --ee-black robotiq \
  --dynamics-realism medium \
  --off-turn-mode safe_zone \
  --time-control 60+1
```

### Zero-Shot NVIDIA PhysX 5 (SAPIEN 3) Sim-to-Sim Transfer

```bash
python3 main.py \
  --white apex \
  --black apex \
  --pieces staunton \
  --robot-white agilus \
  --ee-white finray \
  --robot-black fanuc \
  --ee-black robotiq \
  --dynamics-realism medium \
  --sim-backend sapien \
  --time-control 60+1
```

### Zero-GT RGB-D + Wrist Camera Perception (`obs.privileged = None`)

```bash
# Dot-free overhead RGB-D + wrist camera state estimator:
python3 main.py \
  --white apex_rgbd \
  --black never_timeout \
  --pieces staunton \
  --robot-white agilus \
  --ee-white finray \
  --dynamics-realism medium \
  --randomize medium \
  --time-control 60+1

# Intermediate Gaussian pose-noise mode (4.5 mm XY noise):
python3 main.py --white apex_noisy --black never_timeout --pieces staunton --time-control 60+1
```

### Round-Robin ELO Tournament

```bash
python3 main.py \
  --mode tournament \
  --pieces staunton \
  --agents apex apex_rgbd never_timeout simple magic_1000 \
  --robot-white agilus \
  --ee-white finray \
  --robot-black agilus \
  --ee-black finray \
  --dynamics-realism medium \
  --time-control 60+1 \
  --workers 4 \
  --rounds 1 \
  --elo-out elo_results.json
```

---

## Plugging in a VLM, LLM, VLA, or Custom Policy

### Option 1: Multimodal VLM Harnesses (`VLMMoveAgent` & `VLMEEPoseAgent`)

Feed perspective-aligned camera images (`overhead`, `board_angled`, `wrist`) directly to Gemini, DeepSeek, OpenAI, or local OpenAI-compatible VLMs—either returning a **UCI move** (`VLMMoveAgent`) or commanding **3D Cartesian end-effector waypoints** (`VLMEEPoseAgent`). See [`examples/vlm_and_estimator_example.py`](examples/vlm_and_estimator_example.py).

```python
from chessbench import GameConfig, ObservationConfig, VLMMoveAgent, VLMObservationPacket, MagicAgent, run_game

def my_vlm_move_fn(packet: VLMObservationPacket) -> str:
    messages = packet.to_openai_messages()  # Ready for OpenAI / Gemini / DeepSeek / vLLM!
    return f'{{"thought": "Develop center", "move": "{packet.legal_moves_uci[0]}"}}'

cfg = GameConfig(white_obs=ObservationConfig(mode="pixels", cameras=("overhead", "board_angled")))
result = run_game(cfg, VLMMoveAgent(vlm_move_fn=my_vlm_move_fn), MagicAgent(move_delay_sec=0.5))
```

API keys for built-in HTTP VLM providers (`make_vlm_backend` / `--white vlm_move:provider=gemini,...`) are read from environment variables (`GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`) or `~/.config/chessbench/secrets.env`.

### Option 2: Low-Level VLA / RL Callable (`VLAPolicyAgent`)

ChessBench natively supports `ee_delta`, `ee_pose`, `joint_pos`, and `joint_delta` action spaces (in `"base"` or `"world"` frame), action chunking `(H, action_dim)`, and async inference threads:

```python
import numpy as np
from chessbench import GameConfig, ObservationConfig, VLAPolicyAgent, MagicAgent, run_game

def my_vla_forward(obs_dict: dict) -> np.ndarray:
    overhead_rgb = obs_dict["images"]["overhead"]
    wrist_rgb    = obs_dict["images"]["wrist"]
    ee_state     = obs_dict["proprio"]["state_ee_base"]
    return np.zeros((8, 7), dtype=np.float64)  # (H, 7) action chunk

vla_agent = VLAPolicyAgent(policy_fn=my_vla_forward, action_type="ee_delta", frame="base", replan_every=4)
cfg = GameConfig(white_obs=ObservationConfig(mode="both", cameras=("overhead", "wrist")))
result = run_game(cfg, vla_agent, MagicAgent(move_delay_sec=2.0), verbose=True)
```

### Option 3: Load Any External Python File via CLI

```bash
python3 main.py \
  --white examples/custom_vla_example.py:DemoChunkedVLAAgent \
  --black magic:delay=1.5 \
  --obs-white both \
  --max-plies 6
```

---

## Configuration & Extensibility

| Dimension | Built-in CLI / Config Options | Extension Hook |
| :--- | :--- | :--- |
| **Physics Backends** | `--sim-backend`: `mujoco` (default), `sapien` (NVIDIA PhysX 5 TGS contact solver + optional Vulkan rendering) | `GameConfig.sim_backend` |
| **Dynamics Realism** | `--dynamics-realism`: `off` (nominal), `mild`, `medium` (`RealMed`: servo lag, jitter, friction/mass DR), `hard` | `DynamicsRealismConfig.preset(...)` |
| **Visual / Sensor DR** | `--randomize`: `off`, `mild`, `medium`, `hard` (lighting, board tint, clutter, depth/RGB noise) | `RandomizationConfig.preset(...)` |
| **Piece Shapes** | `--pieces`: `cylinder` (default), `staunton` (3D tournament Staunton + multi-convex hulls, no `pybullet` required), `sculpted`, `box`, `mesh` (`--mesh-dir`) | `chessbench.scene.register_piece_set(name, PieceSetCls)` |
| **Robots** | `--robot-white` / `--robot-black`: `fanuc` (LR Mate 200iD), `agilus` (KUKA KR 4 R600), `openarm` (7-DOF), `yaskawa` (Motoman GP7), `ur5e`, `franka`, `scara` (SG650) | `chessbench.scene.register_robot(name, RobotSpecCls)` |
| **End-Effectors** | `--ee-white` / `--ee-black`: `robotiq` (Robotiq 2F-85), `finray` (compliant FinRay fingers), `dual_grip` (2-zone single-hand capture), `parallel_jaw`, `suction` | `chessbench.scene.register_end_effector(name, EESpecCls)` |
| **Agents** | `apex` (closed-loop + wrist F/T + 2-phase SE(3) recovery), `apex_v1`–`apex_v4` (frozen open-loop ladder), `apex_rgbd` / `apex_rgbd_overhead` / `apex_rgbd_wrist`, `apex_noisy`, `never_timeout`, `simple`, `human`, `vlm_move`, `vlm_ee`, `magic_apex`, `magic_sf1320`–`magic_sf2500`, `magic_1000`, `magic`, `random`, `VLAPolicyAgent` | `chessbench.agents.register_agent(name, factory)` |
| **Observations** | `--obs-white` / `--obs-black`: `privileged` (3D poses + FEN), `state` (proprio + F/T + clock), `pixels` (RGB / RGB-D + proprio), `both` | `ObservationConfig` |
| **Off-Turn Rules** | `--off-turn-mode`: `safe_zone` (off-turn pondering + pre-positioning outside board airspace), `locked`, `unrestricted` | `GameConfig.off_turn_mode` |
| **Chess Engines** | `native` (built-in C alpha-beta engine), `strong` (Python), `builtin:depth=2`, `random`, `stockfish` / `uci:/path/to/stockfish` | Subclass `chessbench.chess_core.ChessEngine` |

---

## Running Tests

```bash
python3 -m pytest tests/ -v
```
