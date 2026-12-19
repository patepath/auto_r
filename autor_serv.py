#!/usr/bin/env python3
"""
camera_server_v5.py — Dual Arducam Mira220 Streaming Server
============================================================
v5 changes vs v4:
  - Snapshot → 16-bit TIFF (Y16, Mira220 Mono)
  - Real-time Gain + Exposure sliders on web page (apply instantly)
  - FPS display (measured actual fps, updated every 2 s)
  - POST /controls  — update gain/exposure without restart
  - GET  /status    — JSON: fps / gain / exposure per camera
  - --gain / --exposure CLI arguments for initial values

Install deps (if not already):
  sudo apt install python3-libgpiod          # required for GPIO switch control
  sudo apt install python3-numpy python3-pil
  # or: pip3 install numpy Pillow --break-system-packages

Usage
  python3 autor_serv.py --protocol http --width 1600 --height 1400 --cameras 0
  python3 autor_serv.py --protocol http --gain 4.0 --exposure 5000 --cameras 0
"""

import argparse
import io
import json
import logging
import queue
import signal
import socket
import subprocess
import threading
import time
from datetime import timedelta

import numpy as np
from PIL import Image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULT_WIDTH    = 640
DEFAULT_HEIGHT   = 480
DEFAULT_FPS      = 30
DEFAULT_CAMERAS  = [0, 1]
DEFAULT_GAIN     = 1.0
DEFAULT_EXPOSURE = 2000   # µs  (sensor range: 11 – 999949 µs)

HTTP_PORT     = 8080
API_PORT      = 80
STREAM_BASE_PORT = 8081   # camera 1 → 8081, camera 2 → 8082
RTSP_PORT     = 8554
TCP_BASE_PORT = 9000

MEDIAMTX_BIN    = "/usr/local/bin/mediamtx"
MEDIAMTX_CONFIG = "/tmp/camera_server_mediamtx.yml"

# ── GPIO switch controller ────────────────────────────────────────────────────

GPIO_CHIP = "/dev/gpiochip4"
SW1_PIN = 27
SW2_PIN = 22
OUT1_PIN = 4
OUT2_PIN = 17
GPIO_DEBOUNCE_MS = 50

SW_TO_OUT = {
    SW1_PIN: (OUT1_PIN, "SW1"),
    SW2_PIN: (OUT2_PIN, "SW2"),
}


def run_gpio_toggle(
    stop: threading.Event,
    commands: queue.Queue[tuple[int, threading.Event, list[str]]],
    gpio_state: dict[int, bool],
    gpio_state_lock: threading.Lock,
) -> None:
    """Toggle the two GPIO outputs from their corresponding switch inputs."""
    import gpiod
    from gpiod.line import Bias, Direction, Edge, Value

    sw_cfg = {
        (SW1_PIN, SW2_PIN): gpiod.LineSettings(
            direction=Direction.INPUT,
            bias=Bias.PULL_UP,
            edge_detection=Edge.FALLING,
            debounce_period=timedelta(milliseconds=GPIO_DEBOUNCE_MS),
        )
    }
    out_cfg = {
        (OUT1_PIN, OUT2_PIN): gpiod.LineSettings(
            direction=Direction.OUTPUT,
            output_value=Value.INACTIVE,
        )
    }
    state = {
        OUT1_PIN: Value.INACTIVE,
        OUT2_PIN: Value.INACTIVE,
    }

    with (
        gpiod.request_lines(GPIO_CHIP, consumer="gpio-sw", config=sw_cfg) as sw_req,
        gpiod.request_lines(GPIO_CHIP, consumer="gpio-out", config=out_cfg) as out_req,
    ):
        def toggle_output(out_pin: int, sw_label: str) -> None:
            new_value = (
                Value.ACTIVE
                if state[out_pin] == Value.INACTIVE
                else Value.INACTIVE
            )
            out_req.set_value(out_pin, new_value)
            state[out_pin] = new_value
            with gpio_state_lock:
                gpio_state[out_pin] = new_value == Value.ACTIVE
            level = "HIGH" if new_value == Value.ACTIVE else "LOW"
            log.info(f"{sw_label} toggled → GPIO{out_pin} = {level}")

        log.info(f"GPIO toggle ready: SW1 GPIO{SW1_PIN} → OUT1 GPIO{OUT1_PIN}; "
                 f"SW2 GPIO{SW2_PIN} → OUT2 GPIO{OUT2_PIN}")
        try:
            while not stop.is_set():
                while True:
                    try:
                        out_pin, completed, command_errors = commands.get_nowait()
                    except queue.Empty:
                        break
                    try:
                        sw_label = next(
                            label for _, (pin, label) in SW_TO_OUT.items()
                            if pin == out_pin
                        )
                        toggle_output(out_pin, sw_label)
                    except Exception as exc:
                        command_errors.append(str(exc))
                        raise
                    finally:
                        completed.set()

                if not sw_req.wait_edge_events(timeout=timedelta(milliseconds=100)):
                    continue

                for event in sw_req.read_edge_events():
                    out_pin, sw_label = SW_TO_OUT[event.line_offset]
                    toggle_output(out_pin, sw_label)
        finally:
            out_req.set_values({
                OUT1_PIN: Value.INACTIVE,
                OUT2_PIN: Value.INACTIVE,
            })
            with gpio_state_lock:
                gpio_state[OUT1_PIN] = False
                gpio_state[OUT2_PIN] = False
            log.info(f"GPIO{OUT1_PIN}=LOW GPIO{OUT2_PIN}=LOW; GPIO controller stopped")


# ── Global camera state (set by capture thread, read by HTTP handler) ─────────

cams:         dict[int, object] = {}   # cam_id → Picamera2
cam_controls: dict[int, dict]   = {}   # cam_id → {gain, exposure_us}
snap_locks:   dict[int, threading.Lock] = {}


# ── Frame buffer ──────────────────────────────────────────────────────────────

class FrameBuffer:
    """Thread-safe MJPEG broadcast buffer with FPS measurement."""

    def __init__(self):
        self._frame: bytes | None = None
        self._cond  = threading.Condition()
        self._fps   = 0.0
        self._count = 0
        self._t0    = time.monotonic()

    def put(self, frame: bytes) -> None:
        with self._cond:
            self._frame = frame
            # FPS counter
            self._count += 1
            now = time.monotonic()
            dt  = now - self._t0
            if dt >= 1.0:
                self._fps   = self._count / dt
                self._count = 0
                self._t0    = now
            self._cond.notify_all()

    def get(self, timeout: float = 2.0) -> bytes | None:
        with self._cond:
            self._cond.wait(timeout)
            return self._frame

    @property
    def fps(self) -> float:
        with self._cond:
            return round(self._fps, 1)


# ── picamera2 capture ─────────────────────────────────────────────────────────

def capture_picamera2(cam_id: int, buf: FrameBuffer,
                      width: int, height: int, fps: int,
                      gain: float, exposure_us: int,
                      stop: threading.Event) -> None:
    from picamera2 import Picamera2
    from picamera2.encoders import MJPEGEncoder
    from picamera2.outputs import FileOutput

    class _Out(io.BufferedIOBase):
        def write(self, data: bytes) -> int:
            buf.put(bytes(data))
            return len(data)

    cam = Picamera2(cam_id)
    cams[cam_id]         = cam
    cam_controls[cam_id] = {"gain": gain, "exposure_us": exposure_us}
    snap_locks[cam_id]   = threading.Lock()

    cfg = cam.create_video_configuration(
        main={"size": (width, height), "format": "BGR888"},
        raw={"size": (width, height), "format": "SRGGB12"},
        controls={
            "FrameRate":    float(fps),
            "AeEnable":     False,
            "AwbEnable":    False,
            "AnalogueGain": float(gain),
            "ExposureTime": int(exposure_us),
            # NoiseReductionMode intentionally omitted:
            # setting it to 0 conflicts with TDN in Mira220 tuning file
        },
    )
    cam.configure(cfg)
    cam.start_recording(MJPEGEncoder(), FileOutput(_Out()))
    log.info(f"cam{cam_id}: {width}x{height}@{fps}fps  "
             f"gain={gain:.1f}  exp={exposure_us}µs")

    stop.wait()
    cam.stop_recording()
    cam.close()
    log.info(f"cam{cam_id}: stopped")


class CameraManager:
    """Manage the capture thread and lifecycle for every configured camera."""

    def __init__(self, cameras: list[int], buffers: dict[int, FrameBuffer],
                 width: int, height: int, fps: int,
                 gain: float, exposures: dict[int, int]):
        self.cameras = cameras
        self.buffers = buffers
        self.width = width
        self.height = height
        self.fps = fps
        self.gain = gain
        self.exposures = exposures
        self._lock = threading.Lock()
        self._failure_lock = threading.Lock()
        self._threads: dict[int, threading.Thread] = {}
        self._stops: dict[int, threading.Event] = {}
        self._failures: dict[int, Exception] = {}

    def _capture(self, cam_id: int, stop: threading.Event) -> None:
        try:
            capture_picamera2(
                cam_id, self.buffers[cam_id], self.width, self.height,
                self.fps, self.gain,
                self.exposures.get(cam_id, DEFAULT_EXPOSURE), stop,
            )
        except Exception as exc:
            with self._failure_lock:
                self._failures[cam_id] = exc
            log.exception(f"Camera capture cam{cam_id} failed")

    def failure(self) -> tuple[int, Exception] | None:
        with self._failure_lock:
            return next(iter(self._failures.items()), None)

    def open_all(self) -> None:
        with self._lock:
            for cam_id in self.cameras:
                thread = self._threads.get(cam_id)
                if thread is not None and thread.is_alive():
                    continue
                stop = threading.Event()
                with self._failure_lock:
                    self._failures.pop(cam_id, None)
                thread = threading.Thread(
                    target=self._capture,
                    args=(cam_id, stop),
                    daemon=True,
                    name=f"camera-{cam_id}",
                )
                self._stops[cam_id] = stop
                self._threads[cam_id] = thread
                thread.start()
        log.info(f"Opened cameras: {self.cameras}")

    def close_all(self) -> None:
        with self._lock:
            active = [
                (cam_id, self._stops[cam_id], self._threads[cam_id])
                for cam_id in self.cameras
                if cam_id in self._stops and cam_id in self._threads
            ]
            for _, stop, _ in active:
                stop.set()
            for cam_id, _, thread in active:
                thread.join(timeout=5)
                if thread.is_alive():
                    log.warning(
                        f"Camera thread cam{cam_id} did not stop within 5 seconds"
                    )
        log.info("Closed all cameras")

    def status(self) -> dict:
        with self._lock:
            return {
                f"cam{cam_id}": {
                    "open": bool(
                        self._threads.get(cam_id)
                        and self._threads[cam_id].is_alive()
                    ),
                    "fps": self.buffers[cam_id].fps,
                }
                for cam_id in self.cameras
            }


# ── 16-bit TIFF snapshot ──────────────────────────────────────────────────────

def snapshot_tiff(cam_id: int) -> bytes:
    """
    Capture a 16-bit raw frame without switching away from the video mode.
    Returns raw bytes of a 16-bit grayscale TIFF.
    """
    cam  = cams.get(cam_id)
    lock = snap_locks.get(cam_id)
    if cam is None or lock is None:
        raise RuntimeError(f"cam{cam_id} not initialised yet")

    with lock:  # serialise: one TIFF capture at a time per camera
        # Capture raw 12-bit Bayer data (SRGGB12 unpacked → uint16) from
        # the always-active raw stream; changing modes can stall recording.
        arr = cam.capture_array("raw")
        # picamera2 may return SRGGB12 as uint8 (H, W*2) — reinterpret as uint16 (H, W)
        if arr.dtype == np.uint8:
            arr = arr.view(np.uint16)
        # arr: uint16 shape (height, width), values 0–4095 (12-bit)

    # PIL fromarray with uint16 creates mode "I;16" → saves as 16-bit TIFF
    img = Image.fromarray(arr)
    out = io.BytesIO()
    img.save(out, format="TIFF")
    return out.getvalue()


# ── HTTP / MJPEG server ───────────────────────────────────────────────────────

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _send_tiff_response(handler: BaseHTTPRequestHandler, cam_id: int,
                        data: bytes) -> str:
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"cam{cam_id}_{timestamp}.tiff"
    handler.send_response(200)
    handler.send_header("Content-Type", "image/tiff")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Content-Disposition", f'attachment; filename="{filename}"')
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(data)
    return filename


_INDEX_TEMPLATE = """\
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Camera Server v5</title>
  <style>
    *    {{ box-sizing:border-box }}
    body {{ background:#111; color:#eee; font-family:sans-serif; margin:16px }}
    h2   {{ margin:0 0 6px }}
    .grid{{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr));
            gap:16px; align-items:start }}
    .cam {{ min-width:0 }}
    img  {{ display:block; width:100%; height:auto; aspect-ratio:4 / 3;
           object-fit:contain; border:2px solid #444; border-radius:6px }}
    @media (max-width:900px) {{ .grid{{ grid-template-columns:1fr }} }}
    .info{{ font-size:.75rem; color:#888; margin:4px 0 0; line-height:1.6 }}
    .btn-save {{
      display:inline-block; margin-top:8px; padding:6px 18px;
      background:#1a6a8a; color:#fff; border:none; border-radius:4px;
      font-size:.85rem; cursor:pointer; text-decoration:none;
    }}
    .btn-save:hover {{ background:#22aabf }}
    .ctrl-panel {{
      background:#1a1a1a; border:1px solid #333; border-radius:6px;
      padding:12px; margin-top:10px;
    }}
    .ctrl-row {{
      display:flex; align-items:center; gap:8px; margin-bottom:8px;
    }}
    .ctrl-row label  {{ width:90px; font-size:.8rem; color:#aaa; flex-shrink:0 }}
    .ctrl-row input[type=range]  {{ flex:1; cursor:pointer }}
    .ctrl-row input[type=number] {{
      width:80px; background:#222; color:#eee;
      border:1px solid #555; border-radius:3px;
      padding:2px 4px; font-size:.8rem;
    }}
    .unit {{ font-size:.75rem; color:#666; width:28px; flex-shrink:0 }}
    .fps-badge {{
      display:inline-block; background:#0a3a5a; color:#5af;
      padding:2px 10px; border-radius:3px; font-size:.8rem;
      margin-left:8px; vertical-align:middle;
    }}
    .status-line {{
      font-size:.75rem; color:#777; margin-top:6px;
    }}
  </style>
</head>
<body>
  <h1 style="font-size:1.1rem;margin-bottom:12px">
    Camera Server v5 &nbsp;|&nbsp; {cameras}
  </h1>
  <div class="grid">{cards}</div>

  <script>
  // ── helpers ───────────────────────────────────────────────
  function debounce(fn, ms) {{
    let t;
    return function(...a) {{ clearTimeout(t); t = setTimeout(() => fn(...a), ms); }};
  }}

  function sendControls(camId, gain, expUs) {{
    fetch('/controls', {{
      method:  'POST',
      headers: {{'Content-Type': 'application/json'}},
      body:    JSON.stringify({{ cam_id: camId, gain: gain, exposure_us: expUs }})
    }})
    .then(r => r.json())
    .then(d => {{ if (!d.ok) console.warn('controls error:', d.error); }})
    .catch(e => console.error('fetch /controls failed:', e));
  }}

  // ── per-camera binding ────────────────────────────────────
  function bindCam(id) {{
    const expSlider  = document.getElementById('exp-slider-'  + id);
    const expNum     = document.getElementById('exp-num-'     + id);
    const gainSlider = document.getElementById('gain-slider-' + id);
    const gainNum    = document.getElementById('gain-num-'    + id);
    const fpsEl      = document.getElementById('fps-'         + id);
    const statusEl   = document.getElementById('status-'      + id);

    // Debounce API calls: send 300 ms after user stops dragging
    const send = debounce((g, e) => sendControls(id, g, e), 300);

    function applyExp(v) {{
      v = Math.round(parseInt(v) / 100) * 100;   // snap to step=100
      expSlider.value = v;
      expNum.value    = v;
      send(parseFloat(gainSlider.value), v);
    }}
    function applyGain(v) {{
      v = parseFloat(parseFloat(v).toFixed(1));
      gainSlider.value = v;
      gainNum.value    = v;
      send(v, parseInt(expSlider.value));
    }}

    expSlider.addEventListener ('input',  e => applyExp (e.target.value));
    expNum.addEventListener    ('change', e => applyExp (e.target.value));
    gainSlider.addEventListener('input',  e => applyGain(e.target.value));
    gainNum.addEventListener   ('change', e => applyGain(e.target.value));

    // Poll /status every 2 s — update FPS badge + status line
    function pollStatus() {{
      fetch('/status')
        .then(r => r.json())
        .then(data => {{
          const c = data['cam' + id];
          if (!c) return;
          fpsEl.textContent    = c.fps + ' fps';
          statusEl.textContent =
            'gain ' + c.gain.toFixed(1) +
            '  |  exp ' + c.exposure_us + ' µs' +
            (c.fps < 25 ? '  ⚠ low fps' : '');
        }})
        .catch(() => {{ fpsEl.textContent = '-- fps'; }});
    }}
    pollStatus();
    setInterval(pollStatus, 2000);
  }}

  // ── init ──────────────────────────────────────────────────
  {bind_calls}
  </script>
</body>
</html>
"""

_CAM_CARD = """\
<div class="cam">
  <h2>
    Camera {cam_id}
    <span style="font-size:.8rem;color:#888">(CSI{cam_id})</span>
    <span class="fps-badge" id="fps-{cam_id}">-- fps</span>
  </h2>

  <img src="/cam{cam_id}" alt="cam{cam_id}">

  <div style="margin-top:8px">
    <a class="btn-save" href="/snap/cam{cam_id}" download>&#128247; Save TIFF 16-bit</a>
  </div>

  <!-- Live controls -->
  <div class="ctrl-panel">
    <div class="ctrl-row">
      <label>Exposure</label>
      <input type="range"  id="exp-slider-{cam_id}"
             min="11" max="999949" step="100" value="{init_exp}">
      <input type="number" id="exp-num-{cam_id}"
             min="11" max="999949" step="100" value="{init_exp}">
      <span class="unit">µs</span>
    </div>
    <div class="ctrl-row">
      <label>Gain</label>
      <input type="range"  id="gain-slider-{cam_id}"
             min="1.0" max="16.0" step="0.1" value="{init_gain}">
      <input type="number" id="gain-num-{cam_id}"
             min="1.0" max="16.0" step="0.1" value="{init_gain}">
      <span class="unit"></span>
    </div>
    <div class="status-line" id="status-{cam_id}">—</div>
  </div>

  <div class="info">
    STREAM → <code>http://{ip}:{http_port}/cam{cam_id}</code><br>
    SNAP   → <code>http://{ip}:{http_port}/snap/cam{cam_id}</code>  (TIFF 16-bit)<br>
    RTSP   → <code>rtsp://{ip}:{rtsp_port}/cam{cam_id}</code><br>
    TCP    → <code>{ip}:{tcp_port}</code>
  </div>
</div>
"""


class _MJPEGHandler(BaseHTTPRequestHandler):
    # Populated by run_http() before server starts
    buffers:      dict[int, FrameBuffer] = {}
    server_ip:    str   = "localhost"
    http_port:    int   = HTTP_PORT
    rtsp_port:    int   = RTSP_PORT
    tcp_ports:    dict  = {}
    init_gain:    float = DEFAULT_GAIN
    init_exposure: int  = DEFAULT_EXPOSURE
    init_exposures: dict[int, int] = {}

    def log_message(self, *_): pass

    # ── routing ───────────────────────────────────────────────────────────────

    def do_GET(self) -> None:
        path = self.path.split("?")[0]

        for cam_id in self.buffers:
            if path in (f"/snap/cam{cam_id}", f"/snap/camera/{cam_id}"):
                self._serve_tiff(cam_id)
                return
            if path in (f"/cam{cam_id}", f"/camera/{cam_id}"):
                self._stream_mjpeg(self.buffers[cam_id])
                return

        if path == "/status":
            self._serve_status()
            return
        if path in ("/", "/index.html"):
            self._serve_index()
            return

        self.send_error(404)

    def do_POST(self) -> None:
        if self.path.split("?")[0] == "/controls":
            self._handle_controls()
        else:
            self.send_error(404)

    # ── TIFF snapshot (16-bit) ────────────────────────────────────────────────

    def _serve_tiff(self, cam_id: int) -> None:
        try:
            data = snapshot_tiff(cam_id)
        except Exception as exc:
            log.error(f"TIFF snapshot cam{cam_id}: {exc}")
            self.send_error(503, str(exc))
            return

        filename = _send_tiff_response(self, cam_id, data)
        log.info(f"TIFF saved: {filename}  ({len(data)//1024} KB)")

    # ── POST /controls ────────────────────────────────────────────────────────

    def _handle_controls(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            req        = json.loads(body)
            cam_id     = int(req["cam_id"])
            current_controls = cam_controls.get(cam_id, {})
            new_gain = float(req.get(
                "gain", current_controls.get("gain", self.init_gain),
            ))
            new_exp_us = int(req.get(
                "exposure_us",
                current_controls.get(
                    "exposure_us",
                    self.init_exposures.get(cam_id, DEFAULT_EXPOSURE),
                ),
            ))

            cam = cams.get(cam_id)
            if cam is None:
                raise RuntimeError(f"cam{cam_id} not ready")

            cam.set_controls({
                "AnalogueGain": new_gain,
                "ExposureTime": new_exp_us,
            })
            cam_controls[cam_id] = {"gain": new_gain, "exposure_us": new_exp_us}
            log.info(f"cam{cam_id}: gain={new_gain:.1f}  exp={new_exp_us}µs")

            resp = json.dumps({
                "ok": True, "cam_id": cam_id,
                "gain": new_gain, "exposure_us": new_exp_us,
            }).encode()

        except Exception as exc:
            log.warning(f"/controls error: {exc}")
            resp = json.dumps({"ok": False, "error": str(exc)}).encode()

        self.send_response(200)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    # ── GET /status ───────────────────────────────────────────────────────────

    def _serve_status(self) -> None:
        data = {}
        for cam_id, buf in self.buffers.items():
            ctrl = cam_controls.get(cam_id, {})
            data[f"cam{cam_id}"] = {
                "fps":         buf.fps,
                "gain":        ctrl.get("gain",        self.init_gain),
                "exposure_us": ctrl.get(
                    "exposure_us",
                    self.init_exposures.get(cam_id, self.init_exposure),
                ),
            }
        resp = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.send_header("Cache-Control",  "no-cache")
        self.end_headers()
        self.wfile.write(resp)

    # ── MJPEG stream ──────────────────────────────────────────────────────────

    def _stream_mjpeg(self, buf: FrameBuffer) -> None:
        self.send_response(200)
        self.send_header("Content-Type",  "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection",    "close")
        self.end_headers()
        try:
            while True:
                frame = buf.get(timeout=3.0)
                if frame is None:
                    continue
                self.wfile.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n"
                    + frame + b"\r\n"
                )
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    # ── Index page ────────────────────────────────────────────────────────────

    def _serve_index(self) -> None:
        cards = ""
        for cam_id in sorted(self.buffers):
            ctrl = cam_controls.get(cam_id, {})
            cards += _CAM_CARD.format(
                cam_id   = cam_id,
                ip       = self.server_ip,
                http_port= self.http_port,
                rtsp_port= self.rtsp_port,
                tcp_port = self.tcp_ports.get(cam_id, TCP_BASE_PORT + cam_id),
                init_gain= ctrl.get("gain",        self.init_gain),
                init_exp = ctrl.get(
                    "exposure_us",
                    self.init_exposures.get(cam_id, self.init_exposure),
                ),
            )
        bind_calls = "\n  ".join(f"bindCam({c});" for c in sorted(self.buffers))
        body = _INDEX_TEMPLATE.format(
            cameras    = "  ".join(f"cam{c}" for c in sorted(self.buffers)),
            cards      = cards,
            bind_calls = bind_calls,
        ).encode()

        self.send_response(200)
        self.send_header("Content-Type",   "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()


def run_camera_api(
    manager: CameraManager | None,
    port: int,
    stop: threading.Event,
    gpio_commands: queue.Queue[tuple[int, threading.Event, list[str]]],
    gpio_state: dict[int, bool],
    gpio_state_lock: threading.Lock,
) -> None:
    class APIHandler(BaseHTTPRequestHandler):
        def log_message(self, *_): pass

        def _json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _snapshot(self, cam_id: int) -> None:
            if manager is None:
                self._json(503, {
                    "ok": False,
                    "error": "camera API unavailable in this protocol",
                })
                return
            if cam_id not in manager.cameras:
                self._json(404, {
                    "ok": False,
                    "error": f"cam{cam_id} is not configured",
                })
                return
            try:
                data = snapshot_tiff(cam_id)
            except Exception as exc:
                log.error(f"API TIFF snapshot cam{cam_id}: {exc}")
                self._json(503, {"ok": False, "error": str(exc)})
                return

            filename = _send_tiff_response(self, cam_id, data)
            log.info(f"API TIFF saved: {filename} ({len(data) // 1024} KB)")

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path == "/api/gpio/status":
                with gpio_state_lock:
                    switches = {
                        label: {
                            "input_gpio": input_pin,
                            "output_gpio": output_pin,
                            "active": gpio_state[output_pin],
                            "state": "HIGH" if gpio_state[output_pin] else "LOW",
                        }
                        for input_pin, (output_pin, label) in SW_TO_OUT.items()
                    }
                self._json(200, {"ok": True, "switches": switches})
                return
            if path == "/api/cameras/status":
                if manager is None:
                    self._json(503, {
                        "ok": False,
                        "error": "camera API unavailable in this protocol",
                    })
                else:
                    self._json(200, {"ok": True, "cameras": manager.status()})
                return
            if path.startswith("/api/cameras/") and path.endswith("/snapshot"):
                try:
                    cam_id = int(path.removeprefix("/api/cameras/").removesuffix(
                        "/snapshot"
                    ))
                except ValueError:
                    self._json(400, {"ok": False, "error": "invalid camera id"})
                    return
                self._snapshot(cam_id)
                return
            self._json(404, {"ok": False, "error": "endpoint not found"})

        def do_POST(self) -> None:
            path = self.path.split("?")[0]
            switch = next(
                (
                    (output_pin, label) for output_pin, label in SW_TO_OUT.values()
                    if path == f"/api/gpio/{label}/toggle"
                ),
                None,
            )
            if switch is not None:
                if stop.is_set():
                    self._json(503, {"ok": False, "error": "GPIO controller is stopping"})
                    return
                output_pin, label = switch
                completed = threading.Event()
                command_errors: list[str] = []
                gpio_commands.put((output_pin, completed, command_errors))
                if not completed.wait(timeout=2):
                    self._json(503, {"ok": False, "error": "GPIO controller did not respond"})
                    return
                if command_errors:
                    self._json(503, {
                        "ok": False,
                        "error": f"GPIO toggle failed: {command_errors[0]}",
                    })
                    return
                with gpio_state_lock:
                    active = gpio_state[output_pin]
                self._json(200, {
                    "ok": True,
                    "switch": label,
                    "output_gpio": output_pin,
                    "active": active,
                    "state": "HIGH" if active else "LOW",
                })
                return
            if path == "/api/cameras/open":
                if manager is None:
                    self._json(503, {
                        "ok": False,
                        "error": "camera API unavailable in this protocol",
                    })
                    return
                manager.open_all()
                self._json(200, {"ok": True, "cameras": manager.status()})
                return
            if path == "/api/cameras/close":
                if manager is None:
                    self._json(503, {
                        "ok": False,
                        "error": "camera API unavailable in this protocol",
                    })
                    return
                manager.close_all()
                self._json(200, {"ok": True, "cameras": manager.status()})
                return
            self._json(404, {"ok": False, "error": "endpoint not found"})

    srv = ThreadingHTTPServer(("0.0.0.0", port), APIHandler)
    srv.daemon_threads = True
    log.info(f"Camera/GPIO API → http://0.0.0.0:{port}/")
    server_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    server_thread.start()
    stop.wait()
    srv.shutdown()
    server_thread.join(timeout=5)
    srv.server_close()
    log.info("Camera API stopped")


def run_http(buffers: dict, port: int, ip: str, rtsp_port: int,
             tcp_ports: dict, stop: threading.Event,
             gain: float, exposures: dict[int, int]) -> None:

    class Handler(_MJPEGHandler):
        pass

    Handler.buffers       = buffers
    Handler.server_ip     = ip
    Handler.http_port     = port
    Handler.rtsp_port     = rtsp_port
    Handler.tcp_ports     = tcp_ports
    Handler.init_gain     = gain
    Handler.init_exposures = exposures

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    srv.daemon_threads = True

    # Dedicated per-camera stream servers: 1st camera → 8081, 2nd → 8082
    extra_servers = []
    for idx, cam_id in enumerate(sorted(buffers)):
        cam_port = STREAM_BASE_PORT + idx

        class CamHandler(Handler):
            def do_GET(self, _cam=cam_id) -> None:
                if self.path.split("?")[0] in ("/", "/stream", "/index.html"):
                    self._stream_mjpeg(self.buffers[_cam])
                else:
                    super().do_GET()

        s = ThreadingHTTPServer(("0.0.0.0", cam_port), CamHandler)
        s.daemon_threads = True
        extra_servers.append(s)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        log.info(f"Camera {cam_id} stream → http://{ip}:{cam_port}/")

    log.info(f"HTTP server  → http://{ip}:{port}/")
    for cam_id in sorted(buffers):
        log.info(f"               http://{ip}:{port}/cam{cam_id}")
        log.info(f"               http://{ip}:{port}/snap/cam{cam_id}  (TIFF 16-bit)")

    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    stop.wait()
    srv.shutdown()
    for s in extra_servers:
        s.shutdown()
    log.info("HTTP server stopped")


# ── TCP server (unchanged from v4) ────────────────────────────────────────────

def run_tcp(buf: FrameBuffer, cam_id: int, port: int,
            stop: threading.Event) -> None:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(8)
    srv.settimeout(1.0)
    log.info(f"TCP  cam{cam_id}  → :{port}")

    def _handle(conn, addr):
        log.info(f"TCP  cam{cam_id}: {addr[0]} connected")
        try:
            while not stop.is_set():
                frame = buf.get(timeout=3.0)
                if frame is None:
                    continue
                conn.sendall(len(frame).to_bytes(4, "big") + frame)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            conn.close()

    while not stop.is_set():
        try:
            conn, addr = srv.accept()
            threading.Thread(target=_handle, args=(conn, addr), daemon=True).start()
        except socket.timeout:
            continue
    srv.close()


# ── RTSP via mediamtx (unchanged from v4) ─────────────────────────────────────

def _rtsp_cmd(cam_id, width, height, fps, rtsp_port, exposure_us,
              source_http_port):
    if source_http_port is not None:
        return (
            f"ffmpeg -hide_banner -loglevel error "
            f"-f mjpeg -i http://127.0.0.1:{source_http_port}/cam{cam_id} "
            f"-an -c:v libx264 -preset ultrafast -tune zerolatency "
            f"-pix_fmt yuv420p -f rtsp "
            f"rtsp://127.0.0.1:{rtsp_port}/cam{cam_id}"
        )

    rpicam = (
        f"rpicam-vid --camera {cam_id} -n "
        f"--codec libav --libav-format h264 "
        f"--width {width} --height {height} --framerate {fps} "
        f"--shutter {exposure_us} "
        f"-t 0 -o - 2>/dev/null"
    )
    ffmpeg = (
        f"ffmpeg -re -i pipe:0 -c copy -f rtsp "
        f"rtsp://127.0.0.1:{rtsp_port}/cam{cam_id} 2>/dev/null"
    )
    return f"bash -c '{rpicam} | {ffmpeg}'"


def _write_mediamtx_yml(cameras, width, height, fps, rtsp_port, exposures,
                       source_http_port=None):
    lines = [
        "logLevel: warn", "rtsp: yes",
        f"rtspAddress: ':{rtsp_port}'",
        "rtmp: no", "hls: no", "webrtc: no", "srt: no", "api: no",
        "paths:",
    ]
    for cam_id in cameras:
        cmd     = _rtsp_cmd(
            cam_id, width, height, fps, rtsp_port,
            exposures.get(cam_id, DEFAULT_EXPOSURE), source_http_port,
        )
        escaped = cmd.replace("\\", "\\\\").replace('"', '\\"')
        lines  += [f"  cam{cam_id}:", f'    runOnInit: "{escaped}"',
                   "    runOnInitRestart: yes"]
    with open(MEDIAMTX_CONFIG, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_rtsp(cameras, width, height, fps, rtsp_port, ip, stop, exposures,
             source_http_port=None):
    _write_mediamtx_yml(
        cameras, width, height, fps, rtsp_port, exposures, source_http_port,
    )
    proc = subprocess.Popen(
        [MEDIAMTX_BIN, MEDIAMTX_CONFIG],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    log.info(f"RTSP server  → mediamtx PID {proc.pid}")
    for cam_id in cameras:
        log.info(f"               rtsp://{ip}:{rtsp_port}/cam{cam_id}")
    stop.wait()
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    log.info("RTSP server stopped")


def proxy_rtsp(rtsp_url, buf, cam_id, stop):
    import av
    log.info(f"Proxy cam{cam_id}: connecting → {rtsp_url}")
    while not stop.is_set():
        try:
            container = av.open(
                rtsp_url,
                options={"rtsp_transport": "tcp", "stimeout": "5000000"},
            )
            for frame in container.decode(video=0):
                if stop.is_set():
                    break
                img = frame.to_image()
                b   = io.BytesIO()
                img.save(b, format="JPEG", quality=80)
                buf.put(b.getvalue())
            container.close()
        except Exception as exc:
            if not stop.is_set():
                log.warning(f"Proxy cam{cam_id}: {exc} — retry in 3s")
                time.sleep(3)


# ── Helpers ───────────────────────────────────────────────────────────────────

def local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Camera Server v5 — Arducam Mira220 / CM5"
    )
    parser.add_argument("--protocol", choices=["http","rtsp","tcp","all"],
                        default="all")
    parser.add_argument("--width",    type=int,   default=DEFAULT_WIDTH)
    parser.add_argument("--height",   type=int,   default=DEFAULT_HEIGHT)
    parser.add_argument("--fps",      type=int,   default=DEFAULT_FPS)
    parser.add_argument("--gain",     type=float, default=DEFAULT_GAIN,
                        help="Initial analogue gain 1.0–16.0 (default 1.0)")
    parser.add_argument("--exposure", type=int,   default=DEFAULT_EXPOSURE,
                        metavar="US",
                        help="Initial exposure time in µs for all cameras (default: 2000)")
    parser.add_argument("--cameras",  type=int,   nargs="+",
                        default=DEFAULT_CAMERAS, metavar="N")
    parser.add_argument("--http-port", type=int,  default=HTTP_PORT)
    parser.add_argument("--api-port",  type=int,  default=API_PORT,
                        help="Camera and GPIO API port (default: 80)")
    parser.add_argument("--rtsp-port", type=int,  default=RTSP_PORT)
    args = parser.parse_args()
    initial_exposures = {cam_id: args.exposure for cam_id in args.cameras}

    want_http = args.protocol in ("http", "all")
    want_rtsp = args.protocol in ("rtsp", "all")
    want_tcp  = args.protocol in ("tcp",  "all")
    proxy_mode = want_rtsp and (want_http or want_tcp)

    if want_http:
        stream_ports = {
            STREAM_BASE_PORT + index for index, _ in enumerate(sorted(set(args.cameras)))
        }
        if args.api_port == args.http_port or args.api_port in stream_ports:
            parser.error(
                f"API port {args.api_port} conflicts with an HTTP or camera stream port"
            )

    ip        = local_ip()
    tcp_ports = {c: TCP_BASE_PORT + c for c in args.cameras}
    stop      = threading.Event()
    threads:  list[threading.Thread] = []
    buffers:  dict[int, FrameBuffer] = {}
    camera_manager: CameraManager | None = None
    worker_failures: list[tuple[str, Exception]] = []
    failure_lock = threading.Lock()

    def _shutdown(sig, frame) -> None:
        log.info(f"Received {signal.Signals(sig).name}; shutting down...")
        stop.set()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    def _thread(target, *a, **kw):
        def run():
            try:
                target(*a, **kw)
            except Exception as exc:
                with failure_lock:
                    worker_failures.append((target.__name__, exc))
                log.exception(f"Background service {target.__name__} failed")
                stop.set()

        t = threading.Thread(
            target=run, daemon=True, name=target.__name__,
        )
        threads.append(t)

    gpio_commands: queue.Queue[tuple[int, threading.Event, list[str]]] = queue.Queue()
    gpio_state = {OUT1_PIN: False, OUT2_PIN: False}
    gpio_state_lock = threading.Lock()
    _thread(run_gpio_toggle, stop, gpio_commands, gpio_state, gpio_state_lock)

    # ── RTSP only ─────────────────────────────────────────────────────────────
    if want_rtsp and not proxy_mode:
        _thread(run_rtsp, args.cameras, args.width, args.height,
                args.fps, args.rtsp_port, ip, stop, initial_exposures)

    # ── HTTP / TCP ────────────────────────────────────────────────────────────
    if want_http or want_tcp:
        for cam_id in args.cameras:
            buffers[cam_id] = FrameBuffer()

        if proxy_mode:
            for cam_id in args.cameras:
                _thread(
                    proxy_rtsp, f"rtsp://127.0.0.1:{args.rtsp_port}/cam{cam_id}",
                    buffers[cam_id], cam_id, stop,
                )

        else:
            camera_manager = CameraManager(
                args.cameras, buffers, args.width, args.height, args.fps,
                args.gain, initial_exposures,
            )
            camera_manager.open_all()

        if want_http:
            _thread(run_http, buffers, args.http_port,
                    ip, args.rtsp_port, tcp_ports, stop,
                    args.gain, initial_exposures)

        if want_tcp:
            for cam_id in args.cameras:
                _thread(run_tcp, buffers[cam_id], cam_id,
                        tcp_ports[cam_id], stop)

    # ── All protocols: HTTP/TCP proxy the RTSP feeds ───────────────────────────
    if proxy_mode:
        _thread(
            run_rtsp, args.cameras, args.width, args.height,
            args.fps, args.rtsp_port, ip, stop, initial_exposures,
        )
        log.info("HTTP/TCP streams will proxy the RTSP feeds")

    _thread(
        run_camera_api, camera_manager, args.api_port, stop,
        gpio_commands, gpio_state, gpio_state_lock,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("=" * 55)
    log.info(f"Camera Server v5  —  IP: {ip}")
    log.info(f"Cameras : {args.cameras}   {args.width}x{args.height}@{args.fps}fps")
    log.info(f"Init    : gain={args.gain:.1f}  exposures={initial_exposures}µs")
    log.info("-" * 55)

    if want_http:
        log.info(f"  HTTP  http://{ip}:{args.http_port}/")
        for c in args.cameras:
            log.info(f"        /cam{c}       MJPEG stream")
            log.info(f"        /snap/cam{c}  TIFF 16-bit snapshot")
            log.info(f"        /status      JSON fps/gain/exposure")
            log.info(f"        /controls    POST gain+exposure")

    if camera_manager is not None:
        log.info(f"  API   http://{ip}:{args.api_port}/api/cameras/status")

    log.info(f"  GPIO  http://{ip}:{args.api_port}/api/gpio/status")
    if want_rtsp:
        for c in args.cameras:
            log.info(f"  RTSP  rtsp://{ip}:{args.rtsp_port}/cam{c}")

    if want_tcp:
        for c in args.cameras:
            log.info(f"  TCP   {ip}:{tcp_ports[c]}  (cam{c})")

    log.info("-" * 55)
    log.info("Send SIGTERM or press Ctrl+C to stop")
    log.info("=" * 55)

    for t in threads:
        t.start()

    while not stop.wait(0.5):
        if camera_manager is not None:
            failure = camera_manager.failure()
            if failure is not None:
                cam_id, exc = failure
                log.error(
                    f"Camera capture cam{cam_id} failed; stopping for service restart"
                )
                stop.set()
                break

    if camera_manager is not None:
        camera_manager.close_all()

    log.info("Waiting for all server threads to stop...")
    for t in threads:
        t.join(timeout=5)

        if t.is_alive():
            log.warning(f"Thread {t.name} did not stop within 5 seconds")

    log.info("All services stopped.")
    if worker_failures:
        name, exc = worker_failures[0]
        raise RuntimeError(f"Background service {name} failed") from exc

    if camera_manager is not None:
        failure = camera_manager.failure()
        if failure is not None:
            cam_id, exc = failure
            raise RuntimeError(f"Camera capture cam{cam_id} failed") from exc

if __name__ == "__main__":
    main()
