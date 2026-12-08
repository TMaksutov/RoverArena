"""
Robot cameras rendered by three.js in a headless Chrome or Edge (camera_renderer auto / gpu / cpu).

The page (arena/web/render.html) builds the scene from scene3d.json with the same loader as
the web UI's 3D view, so the brain's picture and the person's view come from the same code.
Chrome draws on the GPU when there is one (ANGLE: D3D11 on Windows, Vulkan/GL on Linux) and
falls back to SwiftShader on the CPU otherwise. A batch of frames comes back base64-encoded
through the DevTools channel: RGB bytes and depth in millimetres (uint16).

Measured (320x240 RGB + depth): GTX 1080 Ti 2-3 ms per frame to
draw plus ~12 ms to hand it to Python; SwiftShader 9-60 ms.
Chrome passes data out at ~30-40 MB/s whatever the channel (DevTools, WebSocket, fetch).
"""
from __future__ import annotations

import base64
import http.server
import mimetypes
import os
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mimetypes.add_type("text/javascript", ".js")

_FLAGS = {
    "gpu": ["--use-angle=default", "--enable-gpu", "--ignore-gpu-blocklist"],
    "cpu": ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-gpu"],
}
_FLAGS["auto"] = _FLAGS["gpu"] + ["--enable-unsafe-swiftshader"]     # GPU, else SwiftShader


class _Handler(http.server.BaseHTTPRequestHandler):
    MAP = {"/vendor/three/": os.path.join(ROOT, "arena", "vendor", "three"),
           "/web/": os.path.join(ROOT, "arena", "web"), "/files/": ROOT}

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/scene.json":           # the run's scene3d.json, wherever the run folder is
            return self._send(open(self.server.scene_json, "rb").read(), "application/json")
        for pre, base in self.MAP.items():
            if path.startswith(pre):
                import urllib.parse
                base = os.path.realpath(base)
                f = os.path.realpath(os.path.join(base, urllib.parse.unquote(path[len(pre):])))
                if f.startswith(base + os.sep) and os.path.isfile(f):
                    return self._send(open(f, "rb").read(), mimetypes.guess_type(f)[0] or "application/octet-stream")
                break
        self.send_error(404)

    def _send(self, data: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class BrowserRenderer:
    def __init__(self, scene_json: str, width: int, height: int, fov_deg: float, near: float, far: float,
                 mode: str = "auto", channel: Optional[str] = None, soft: bool = True):
        """scene_json: path of a scene3d.json (its meshes under the project folder). mode: auto / gpu / cpu."""
        from playwright.sync_api import sync_playwright
        self.w, self.h, self.near, self.far = width, height, near, far
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.srv.scene_json = os.path.abspath(scene_json)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self._pw = sync_playwright().start()
        self.browser = None
        channels = [channel or os.environ.get("ARENA_CHROME_CHANNEL") or "chrome", "msedge", None]
        err = None
        for ch in dict.fromkeys(channels):          # installed Chrome, then Edge, then Playwright's own
            try:
                self.browser = self._pw.chromium.launch(channel=ch, headless=True, args=_FLAGS[mode])
                break
            except Exception as e:
                err = e
        if self.browser is None:
            self._pw.stop()
            self.srv.shutdown()
            raise RuntimeError(f"no Chrome/Edge for the three.js renderer: {err}")
        try:
            self.page = self.browser.new_page()
            self.page.goto(base + "/web/render.html")
            self.page.wait_for_function("window.arenaReady === true", timeout=30000)
            self.gl = self.page.evaluate("o => arenaRender.setup(o)",
                                         {"w": width, "h": height, "fov": fov_deg, "near": near, "far": far,
                                          "soft": soft})["gl"]
            self.page.evaluate("u => arenaRender.load(u)", "/scene.json")
            self.url = base
        except Exception:
            self.close()
            raise
        low = self.gl.lower()
        self.on_gpu = not any(k in low for k in ("swiftshader", "llvmpipe", "basic render", "software"))

    def render(self, poses: Dict[int, Sequence[float]], cams: Sequence[Sequence[Sequence[float]]],
               depth: bool = True) -> List[Tuple[np.ndarray, Optional[np.ndarray]]]:
        """poses: body id -> [x, y, z, qx, qy, qz, qw] of what moves. cams: (eye, target[, up]), z up.
        Returns per camera (rgb HxWx3 uint8, metric depth HxW float32 or None)."""
        if not cams:
            return []
        frames = self.page.evaluate("a => arenaRender.batch(a)", {
            "depth": depth,
            "poses": {str(k): [float(x) for x in v] for k, v in poses.items()},
            "cams": [{k: [float(x) for x in v] for k, v in zip(("eye", "target", "up"), c)} for c in cams]})
        w, h = self.w, self.h
        out = []
        for f in frames:          # rows come bottom-up (OpenGL)
            rgb = np.frombuffer(base64.b64decode(f["rgb"]), np.uint8).reshape(h, w, 3)[::-1].copy()
            d = None
            if f.get("depth"):
                d = (np.frombuffer(base64.b64decode(f["depth"]), np.uint16).reshape(h, w)[::-1]
                     .astype(np.float32) / 1000.0)
            out.append((rgb, d))
        return out

    def close(self) -> None:
        for fn in (lambda: self.browser and self.browser.close(), self._pw.stop, self.srv.shutdown):
            try:
                fn()
            except Exception:
                pass
