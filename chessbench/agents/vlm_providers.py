"""Zero-dependency HTTP VLM / LLM provider backends for ChessBench (`vlm_move` & `vlm_ee`).

Supports four native multimodal protocols via Python's standard `urllib.request` (no extra SDK installs):
  - `openai`    : OpenAI Chat Completions API (`OPENAI_API_KEY`) and any OpenAI-compatible server
                  (OpenRouter, vLLM, SGLang, LM Studio, Together, Groq via `base_url=...`).
  - `gemini`    : Google Gemini Generative Language REST API (`GEMINI_API_KEY` or `GOOGLE_API_KEY`).
  - `anthropic` : Anthropic Messages API (`ANTHROPIC_API_KEY`).
  - `ollama`    : Local Ollama OpenAI-compatible endpoint (`http://127.0.0.1:11434/v1`, no API key required).

Usage examples in ChessBench CLI / tournaments:
  `--white vlm_move:provider=gemini,model=gemini-2.5-flash`
  `--white vlm_move:provider=openai,model=gpt-4o-mini,prompt=vision_only`
  `--white vlm_move:provider=anthropic,model=claude-sonnet-4-20250514,mode=magic`
  `--white vlm_move:provider=ollama,model=qwen2.5vl:7b`
  `--white vlm_ee:provider=gemini,model=gemini-2.5-flash,frame=world`
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple
import urllib.error
import urllib.request

import cv2
import numpy as np

from .vlm_harness import VLMObservationPacket

ProviderName = Literal["openai", "gemini", "anthropic", "ollama", "openrouter", "deepseek", "opencode"]

DEFAULT_MODELS: Dict[str, str] = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-flash-latest",
    "anthropic": "claude-sonnet-4-20250514",
    "ollama": "qwen2.5vl:7b",
    "openrouter": "google/gemini-2.5-flash",
    "deepseek": "deepseek-flash",
    "opencode": "opencode/deepseek-v4.1-flash",
}

DEFAULT_BASE_URLS: Dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com/v1",
    "ollama": "http://127.0.0.1:11434/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "opencode": "https://opencode.ai/inference/openai/v1",
}

ENV_KEY_MAP: Dict[str, Tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "opencode": ("OPENCODE_API_KEY", "OPENCODE_ZEN_API_KEY"),
    "ollama": (),
}

_SECRETS_PATHS: Tuple[str, ...] = (
    os.path.expanduser("~/.config/chessbench/secrets.env"),
    os.path.expanduser("~/.config/chessbench/.env"),
)
_SECRETS_LOADED = False


def _load_local_secrets_once() -> None:
    """Silently load local key=value pairs from `~/.config/chessbench/secrets.env` via `setdefault`."""
    global _SECRETS_LOADED
    if _SECRETS_LOADED:
        return
    _SECRETS_LOADED = True
    for path in _SECRETS_PATHS:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    if line.startswith("export "):
                        line = line[7:].strip()
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and v:
                        os.environ.setdefault(k, v)
        except OSError:
            continue


@dataclass
class VLMTelemetry:
    """Cumulative API latency, token usage, and parse-reliability statistics for a VLM agent."""

    calls: int = 0
    errors: int = 0
    parse_retries: int = 0
    fallbacks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_sec: float = 0.0
    last_call_latency_sec: float = 0.0
    rate_limit_retries: int = 0
    total_backoff_sec: float = 0.0
    last_raw_response: str = ""

    @property
    def avg_latency_sec(self) -> float:
        return self.total_latency_sec / max(1, self.calls)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "errors": self.errors,
            "parse_retries": self.parse_retries,
            "fallbacks": self.fallbacks,
            "rate_limit_retries": self.rate_limit_retries,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_latency_sec": round(self.total_latency_sec, 4),
            "avg_latency_sec": round(self.avg_latency_sec, 4),
            "total_backoff_sec": round(self.total_backoff_sec, 4),
        }


def _overhead_board_frac_bounds(
    square_size: float = 0.050,
    board_top_z: float = 0.020,
    cam_z: float = 0.880,
    fovy_deg: float = 54.0,
) -> Tuple[float, float]:
    """Return exact `(f_min, f_max)` image-fraction span of the 8x8 playing surface in `overhead`."""
    dz = max(0.05, float(cam_z) - float(board_top_z))
    half_view = dz * float(np.tan(0.5 * np.deg2rad(fovy_deg)))
    play_hw = 4.0 * float(square_size)
    half_frac = float(np.clip(play_hw / max(1e-6, 2.0 * half_view), 0.10, 0.48))
    return 0.5 - half_frac, 0.5 + half_frac


def annotate_overhead_grid(
    rgb: np.ndarray,
    player_color: str = "white",
    square_size: float = 0.050,
    board_top_z: float = 0.020,
    crop_board: bool = True,
    rotate_for_black: bool = True,
    out_size: Optional[int] = None,
) -> np.ndarray:
    """Overlay pixel-exact algebraic `a–h` / `1–8` rim markers onto an `overhead` image for VLM grounding.

    Uses only static known camera & board geometry (zero privileged piece state!).
    When `crop_board=True`, tightly frames the 8x8 board + wooden rim so squares occupy ~80% of
    the image width (~3x higher linear detail per square than full-table overhead).
    When `rotate_for_black=True` and `player_color=='black'` (with `crop_board=True`), rotates 180 deg
    so Black's pieces sit at the bottom (`h..a` left-to-right, `1..8` top-to-bottom).
    """
    h_in, w_in = rgb.shape[:2]
    f_min, f_max = _overhead_board_frac_bounds(square_size=square_size, board_top_z=board_top_z)
    flip_black = bool(rotate_for_black and crop_board and str(player_color).lower() == "black")

    if crop_board:
        # Include the wooden rim + crisp label border (~1.2 squares outside the 8x8 playing grid)
        sq_frac = (f_max - f_min) / 8.0
        pad = 1.15 * sq_frac
        c0 = max(0.0, f_min - pad)
        c1 = min(1.0, f_max + pad)
        y0_c, y1_c = int(round(c0 * h_in)), int(round(c1 * h_in))
        x0_c, x1_c = int(round(c0 * w_in)), int(round(c1 * w_in))
        cropped = rgb[y0_c:y1_c, x0_c:x1_c]
        target_sz = int(out_size) if out_size is not None else max(h_in, w_in)
        interp = cv2.INTER_CUBIC if target_sz > cropped.shape[0] else cv2.INTER_AREA
        out = cv2.resize(cropped, (target_sz, target_sz), interpolation=interp)
        if flip_black:
            out = cv2.rotate(out, cv2.ROTATE_180)
        h, w = out.shape[:2]
        # Exact mapped coordinates of the 8x8 playing grid inside the cropped image (symmetric under 180 deg!)
        x0 = (f_min - c0) / (c1 - c0) * w
        x1 = (f_max - c0) / (c1 - c0) * w
        y0 = (f_min - c0) / (c1 - c0) * h
        y1 = (f_max - c0) / (c1 - c0) * h
    else:
        out = rgb.copy()
        h, w = out.shape[:2]
        x0, x1 = f_min * w, f_max * w
        y0, y1 = f_min * h, f_max * h

    dx = (x1 - x0) / 8.0
    dy = (y1 - y0) / 8.0
    files = "hgfedcba" if flip_black else "abcdefgh"
    ranks = "12345678" if flip_black else "87654321"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.36, min(w, h) / 620.0)
    thick = max(1, int(round(min(w, h) / 360.0)))

    # Crisp subtle tick marks at every file/rank boundary right outside the 8x8 playing edge
    tick = max(3, int(round(0.14 * dx)))
    for i in range(9):
        gx = int(round(x0 + i * dx))
        gy = int(round(y0 + i * dy))
        cv2.line(out, (gx, int(round(y0)) - tick), (gx, int(round(y0))), (245, 245, 225), 1, cv2.LINE_AA)
        cv2.line(out, (gx, int(round(y1))), (gx, int(round(y1)) + tick), (245, 245, 225), 1, cv2.LINE_AA)
        cv2.line(out, (int(round(x0)) - tick, gy), (int(round(x0)), gy), (245, 245, 225), 1, cv2.LINE_AA)
        cv2.line(out, (int(round(x1)), gy), (int(round(x1)) + tick, gy), (245, 245, 225), 1, cv2.LINE_AA)

    margin_x = max(10, int(round(0.50 * dx)))
    margin_y = max(10, int(round(0.52 * dy)))

    for i, f_ch in enumerate(files):
        (tw, th), _ = cv2.getTextSize(f_ch, font, scale, thick)
        cx = int(round(x0 + (i + 0.5) * dx - 0.5 * tw))
        for cy in (
            max(th + 3, int(round(y0 - margin_y + 0.5 * th))),
            min(h - 4, int(round(y1 + margin_y + 0.5 * th))),
        ):
            cv2.putText(out, f_ch, (cx, cy), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(out, f_ch, (cx, cy), font, scale, (255, 250, 220), thick, cv2.LINE_AA)

    for j, r_ch in enumerate(ranks):
        (tw, th), _ = cv2.getTextSize(r_ch, font, scale, thick)
        cy = int(round(y0 + (j + 0.5) * dy + 0.5 * th))
        for cx in (
            max(3, int(round(x0 - margin_x - 0.5 * tw))),
            min(w - tw - 3, int(round(x1 + margin_x - 0.5 * tw))),
        ):
            cv2.putText(out, r_ch, (cx, cy), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(out, r_ch, (cx, cy), font, scale, (255, 250, 220), thick, cv2.LINE_AA)
    return out


def annotate_angled_grid(
    rgb: np.ndarray,
    player_color: str = "white",
    square_size: float = 0.050,
    board_top_z: float = 0.020,
    cam_pos: Optional[Tuple[float, float, float]] = None,
    cam_target: Tuple[float, float, float] = (0.0, 0.0, 0.035),
    fovy_deg: float = 43.0,
) -> np.ndarray:
    """Project exact `a–h` / `1–8` rim markers onto `board_angled` (white) or `board_angled_black` (black)."""
    out = rgb.copy()
    h, w = out.shape[:2]
    is_black = str(player_color).lower() == "black"
    if cam_pos is None:
        cam_pos = (-0.52, 0.38, 0.54) if is_black else (0.52, -0.38, 0.54)
    p = np.asarray(cam_pos, dtype=np.float64)
    t = np.asarray(cam_target, dtype=np.float64)
    fwd = t - p
    fwd /= np.linalg.norm(fwd)
    z_cam = -fwd
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(up_w, z_cam)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    rot = np.column_stack((x_cam, y_cam, z_cam))
    f = 0.5 * h / float(np.tan(0.5 * np.deg2rad(fovy_deg)))

    def _proj(pt3: Tuple[float, float, float]) -> Tuple[int, int]:
        rel = rot.T @ (np.asarray(pt3, dtype=np.float64) - p)
        u = 0.5 * w + f * (rel[0] / max(1e-6, -rel[2]))
        v = 0.5 * h - f * (rel[1] / max(1e-6, -rel[2]))
        return int(round(u)), int(round(v))

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.36, min(w, h) / 680.0)
    thick = max(1, int(round(min(w, h) / 380.0)))
    rim_off = 4.0 * float(square_size) + 0.015

    # White view: files a–h on front rank-1 rim (y=-rim_off), ranks 1–8 on right h-file rim (x=+rim_off)
    # Black view: files a–h on front rank-8 rim (y=+rim_off), ranks 1–8 on right a-file rim (x=-rim_off)
    file_y = rim_off if is_black else -rim_off
    rank_x = -rim_off if is_black else rim_off

    for i, f_ch in enumerate("abcdefgh"):
        fx = (i - 3.5) * float(square_size)
        u, v = _proj((fx, file_y, board_top_z + 0.002))
        (tw, th), _ = cv2.getTextSize(f_ch, font, scale, thick)
        px, py = int(np.clip(u - tw // 2, 2, w - tw - 2)), int(np.clip(v + th // 2, th + 2, h - 2))
        cv2.putText(out, f_ch, (px, py), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(out, f_ch, (px, py), font, scale, (255, 250, 220), thick, cv2.LINE_AA)

    for j, r_ch in enumerate("12345678"):
        ry = (j - 3.5) * float(square_size)
        u, v = _proj((rank_x, ry, board_top_z + 0.002))
        (tw, th), _ = cv2.getTextSize(r_ch, font, scale, thick)
        px, py = int(np.clip(u - tw // 2, 2, w - tw - 2)), int(np.clip(v + th // 2, th + 2, h - 2))
        cv2.putText(out, r_ch, (px, py), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(out, r_ch, (px, py), font, scale, (255, 250, 220), thick, cv2.LINE_AA)
    return out


def _resolve_api_key(provider: str, explicit_key: Optional[str] = None) -> str:
    if explicit_key:
        return explicit_key
    _load_local_secrets_once()
    for env_var in ENV_KEY_MAP.get(provider, ()):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val
    return ""


def _safe_url_for_log(url: str) -> str:
    return url.split("?", 1)[0]


class _RetryableHTTPError(RuntimeError):
    def __init__(self, code: int, msg: str, retry_after: Optional[float] = None) -> None:
        super().__init__(msg)
        self.code = int(code)
        self.retry_after = retry_after


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout_sec: float = 45.0,
) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    safe_url = _safe_url_for_log(url)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        msg = f"VLM HTTP {exc.code} from {safe_url}: {err_body}"
        if exc.code in (429, 500, 502, 503, 504):
            ra_hdr = exc.headers.get("Retry-After") if exc.headers else None
            ra_val: Optional[float] = None
            if ra_hdr:
                try:
                    ra_val = float(ra_hdr)
                except ValueError:
                    ra_val = None
            raise _RetryableHTTPError(exc.code, msg, retry_after=ra_val) from exc
        raise RuntimeError(msg) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"VLM connection error to {safe_url}: {exc.reason}") from exc


class HTTPVLMBackend:
    """Callable VLM backend (`backend(packet) -> str`) supporting OpenAI, Gemini, DeepSeek, OpenCode, Anthropic, Ollama, OpenRouter."""

    def __init__(
        self,
        provider: str = "openai",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 256,
        timeout_sec: float = 45.0,
        json_mode: bool = True,
        thinking_budget: Optional[int] = None,
        thinking_level: Optional[str] = None,
        max_calls: Optional[int] = None,
        max_http_retries: int = 4,
        min_interval_sec: float = 0.0,
        http_fn: Optional[Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]]] = None,
    ) -> None:
        p = provider.strip().lower()
        if p not in DEFAULT_MODELS:
            raise ValueError(f"Unknown VLM provider {provider!r}; expected one of {sorted(DEFAULT_MODELS)}")
        self.provider = p
        self.model = (model or DEFAULT_MODELS[p]).strip()
        self.api_key = _resolve_api_key(p, api_key)
        self.base_url = (base_url or DEFAULT_BASE_URLS[p]).rstrip("/")
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_sec = float(timeout_sec)
        self.json_mode = bool(json_mode)
        self.thinking_budget = int(thinking_budget) if thinking_budget is not None else None
        self.thinking_level = str(thinking_level).strip().lower() if thinking_level else None
        self.max_calls = int(max_calls) if max_calls is not None else None
        self.max_http_retries = max(0, int(max_http_retries))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._last_request_end: float = 0.0
        self._http_fn = http_fn or _http_post_json
        self.telemetry = VLMTelemetry()

    def build_request(self, packet: VLMObservationPacket) -> Tuple[str, Dict[str, Any], Dict[str, str]]:
        """Build `(url, payload, headers)` for the configured provider protocol."""
        encoded_imgs = packet.encode_images_png_base64()
        headers: Dict[str, str] = {"Content-Type": "application/json"}

        if self.provider in ("openai", "ollama", "openrouter", "deepseek", "opencode"):
            url = f"{self.base_url}/chat/completions"
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            elif self.provider != "ollama":
                env_hint = "/".join(ENV_KEY_MAP[self.provider])
                raise RuntimeError(f"Missing API key for provider={self.provider!r}; set {env_hint}.")
            messages = packet.to_openai_messages()
            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            if self.json_mode and self.provider != "ollama":
                payload["response_format"] = {"type": "json_object"}
            if self.thinking_level is not None and self.provider in ("openai", "deepseek", "openrouter", "opencode"):
                if self.provider == "deepseek" and self.thinking_level in ("off", "none", "disabled", "minimal"):
                    payload["thinking"] = {"type": "disabled"}
                else:
                    payload["reasoning_effort"] = self.thinking_level
            return url, payload, headers

        if self.provider == "gemini":
            if not self.api_key:
                raise RuntimeError("Missing API key for provider='gemini'; set GEMINI_API_KEY or GOOGLE_API_KEY.")
            url = f"{self.base_url}/models/{self.model}:generateContent"
            headers["x-goog-api-key"] = self.api_key
            parts: List[Dict[str, Any]] = [{"text": packet.user_prompt}]
            for cam_name, b64 in encoded_imgs.items():
                parts.append({"text": f"[Camera: {cam_name}]"})
                parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
            gen_cfg: Dict[str, Any] = {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            }
            if self.json_mode:
                gen_cfg["responseMimeType"] = "application/json"
            if self.thinking_level is not None:
                gen_cfg["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
            elif self.thinking_budget is not None:
                gen_cfg["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}
            payload = {
                "system_instruction": {"parts": [{"text": packet.system_prompt}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": gen_cfg,
            }
            return url, payload, headers

        # Anthropic Messages API
        if not self.api_key:
            raise RuntimeError("Missing API key for provider='anthropic'; set ANTHROPIC_API_KEY.")
        url = f"{self.base_url}/messages"
        headers["x-api-key"] = self.api_key
        headers["anthropic-version"] = "2023-06-01"
        content: List[Dict[str, Any]] = [{"type": "text", "text": packet.user_prompt}]
        for cam_name, b64 in encoded_imgs.items():
            content.append({"type": "text", "text": f"[Camera: {cam_name}]"})
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": b64},
                }
            )
        payload = {
            "model": self.model,
            "system": packet.system_prompt,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": content}],
        }
        return url, payload, headers

    def extract_text_and_usage(self, response: Dict[str, Any]) -> Tuple[str, int, int]:
        """Parse provider response JSON into `(text, prompt_tokens, completion_tokens)`."""
        if self.provider in ("openai", "ollama", "openrouter", "deepseek", "opencode"):
            choices = response.get("choices") or []
            if not choices:
                raise RuntimeError(f"Empty choices in OpenAI-compatible VLM response: {response}")
            msg = choices[0].get("message") or {}
            text = str(msg.get("content") or "")
            usage = response.get("usage") or {}
            return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))

        if self.provider == "gemini":
            cands = response.get("candidates") or []
            if not cands:
                raise RuntimeError(f"Empty candidates in Gemini response: {response}")
            parts = (cands[0].get("content") or {}).get("parts") or []
            text_parts = [str(p.get("text", "")) for p in parts if "text" in p and not p.get("thought")]
            if not text_parts:
                text_parts = [str(p.get("text", "")) for p in parts if "text" in p]
            text = "\n".join(text_parts)
            usage = response.get("usageMetadata") or {}
            return text, int(usage.get("promptTokenCount", 0)), int(usage.get("candidatesTokenCount", 0))

        # Anthropic
        blocks = response.get("content") or []
        text = "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")
        usage = response.get("usage") or {}
        return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))

    def __call__(self, packet: VLMObservationPacket) -> str:
        if self.max_calls is not None and self.telemetry.calls >= self.max_calls:
            raise RuntimeError(f"VLM call budget reached (max_calls={self.max_calls}).")
        if self.min_interval_sec > 0.0 and self._last_request_end > 0.0:
            gap = time.perf_counter() - self._last_request_end
            if gap < self.min_interval_sec:
                sleep_s = self.min_interval_sec - gap
                time.sleep(sleep_s)
                self.telemetry.total_backoff_sec += sleep_s

        self.telemetry.calls += 1
        url, payload, headers = self.build_request(packet)
        attempt = 0
        while True:
            t0 = time.perf_counter()
            try:
                resp = self._http_fn(url, payload, headers, self.timeout_sec)
                lat = time.perf_counter() - t0
                self._last_request_end = time.perf_counter()
                text, p_tok, c_tok = self.extract_text_and_usage(resp)
                self.telemetry.total_latency_sec += lat
                self.telemetry.last_call_latency_sec = lat
                self.telemetry.prompt_tokens += p_tok
                self.telemetry.completion_tokens += c_tok
                self.telemetry.last_raw_response = text
                return text
            except _RetryableHTTPError as exc:
                if attempt < self.max_http_retries:
                    attempt += 1
                    self.telemetry.rate_limit_retries += 1
                    delay = exc.retry_after if (exc.retry_after is not None and exc.retry_after > 0.0) else min(30.0, 2.0 * (2 ** (attempt - 1)))
                    time.sleep(delay)
                    self.telemetry.total_backoff_sec += delay
                    continue
                self.telemetry.errors += 1
                self._last_request_end = time.perf_counter()
                raise
            except Exception:
                self.telemetry.errors += 1
                self._last_request_end = time.perf_counter()
                raise


def make_vlm_backend(
    provider: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 0.1,
    max_tokens: int = 256,
    timeout_sec: float = 45.0,
    thinking_budget: Optional[int] = None,
    thinking_level: Optional[str] = None,
    max_calls: Optional[int] = None,
    max_http_retries: int = 4,
    min_interval_sec: float = 0.0,
) -> HTTPVLMBackend:
    """Factory helper creating an `HTTPVLMBackend` from CLI/registry kwargs."""
    return HTTPVLMBackend(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_sec=timeout_sec,
        thinking_budget=thinking_budget,
        thinking_level=thinking_level,
        max_calls=max_calls,
        max_http_retries=max_http_retries,
        min_interval_sec=min_interval_sec,
    )
