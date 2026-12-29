"""Shared printer + camera I/O for video capture on the U1 (Moonraker + paxx12 camera stack).
- gcode(), query(), toolhead(): Moonraker HTTP.
- MjpegRecorder: records the camera's MJPEG stream (multipart, boundary "frame", Content-Length per part, no
  timestamps) with PC receive times; writes JPEG bytes untouched; keeps the latest frame for live tracking.
- PositionPoller: polls Klipper's motion_report.live_position; maps Klipper eventtime to the PC clock, so
  pos_at(t) gives the toolhead/bed position at any PC time.
- Frame time -> motion: a frame received at t shows the scene at t - latency (measured by sync_calib.py, saved in
  data/stream_sync.json).
- CameraControl + exposure_override(): JSON-RPC on /webcam/control (list/get/set), or v4l2-ctl over SSH. The override saves the
  original values to data/camera_restore.json BEFORE changing anything and always restores them (print monitoring
  depends on the camera); restore_pending() repairs a crashed run.
All times are time.perf_counter() seconds. Host: env U1_HOST, else the app's settings.json (u1paths); tests use a mock."""
import os, sys, json, time, threading, queue, http.client, urllib.request, urllib.parse, urllib.error
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import u1paths
HOST = u1paths.printer_host()   # env U1_HOST, else settings.json (set up in the app); "" = not set up yet
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
SYNC_FILE = os.environ.get("U1_SYNC_FILE", os.path.join(DATA, "stream_sync.json"))
RESTORE_FILE = u1paths.RESTORE_FILE
STREAM_URLS = ["/webcam/stream.mjpg", ":8080/stream.mjpg"]
# unthrottled, the stream backs up over Wi-Fi (2.5 s delay, ~7 fps); throttled at the server it stays fresh (~0.45 s camera delay)
STREAM_FPS = float(os.environ.get("U1_STREAM_FPS", "4"))  # 4 fps: median delay ~0.6 s (pushes); 8 fps drifted to 5 s
# sweeps take Z from the images (delay irrelevant) and use 8 fps: twice the frames, 0.27 mm apart at 2 mm/s
now = time.perf_counter

# Bed bottom (2026-11-18): Z homes by stalling at the BOTTOM (position_endstop 275), but Z0 is the probed disc top,
# ~13 mm above the old bed surface, so the real bottom is at Z ~262 in these coordinates (a sweep to Z 270 hit the hard
# stop, skipped ~7.9 mm of steps and left the bed 7.9 mm higher than believed). Every absolute Z above Z_MAX is refused.
Z_MAX = float(os.environ.get("U1_Z_MAX", "255"))
_ZRE = None
def check_z(s):
    global _ZRE
    import re
    if _ZRE is None: _ZRE = re.compile(r"^\s*G[01]\b[^;]*?\bZ\s*(-?[0-9.]+)", re.I)
    if re.search(r"\bG91\b", s, re.I): return   # relative moves: not checked here (touch_step/gcode_layers only)
    for line in s.splitlines():
        m = _ZRE.match(line)
        if m and float(m.group(1)) > Z_MAX:
            raise SystemExit(f"refusing Z {float(m.group(1)):g}: above Z_MAX {Z_MAX:g} (the bed bottoms out at ~262 with the turntable)")

class _Conn(http.client.HTTPConnection):
    """poor Wi-Fi: tries again while the connection does not come up. Nothing has been sent by then, so a move can never
    run twice; an error after sending is not repeated."""
    def connect(self):
        t, self.timeout = self.timeout, 10
        try:
            for k in range(6):
                try: super().connect(); break
                except OSError:
                    if k == 5: raise
                    time.sleep(2)
        finally: self.timeout = t
        self.sock.settimeout(t)
class _Retry(urllib.request.HTTPHandler):
    def http_open(self, req): return self.do_open(_Conn, req)

def gcode(s, timeout=600):
    check_z(s)
    d = urllib.parse.urlencode({"script": s}).encode()
    r = urllib.request.build_opener(_Retry).open(HOST + "/printer/gcode/script", data=d, timeout=timeout).read()
    if b'"ok"' not in r: raise RuntimeError(r)

def query(objs, timeout=10):
    """objs: 'toolhead=position,homed_axes&motion_report=live_position' style query string."""
    for k in range(3 if timeout >= 10 else 1, 0, -1):   # only reads: may be repeated (the app's status polls stay short)
        try: return json.load(urllib.request.urlopen(HOST + "/printer/objects/query?" + objs, timeout=timeout))["result"]
        except OSError as e:
            if k == 1 or isinstance(e, urllib.error.HTTPError): raise
            time.sleep(2)

def toolhead():
    return query("toolhead=position,homed_axes")["status"]["toolhead"]

def print_state():
    return query("print_stats=state")["status"]["print_stats"]["state"]

def scan_ok(sd, min_points=1500, max_zoff=3.0):
    """did scan_sweep.py give a usable station scan in sd? (its report.json). clown_fast2 s0 (2026-11-15, stream
    ~2.5 s late at ~6 fps): two sweeps scanned to 16 and 250 points with Z offsets of 1699 and 25 mm, a third (same
    stream) to 5209 points / 1.1 mm. The sweep's Z-fit rms (0.5-0.9 mm on all of them) did not tell them apart."""
    import json as _j
    try: r = _j.load(open(os.path.join(sd, "report.json")))
    except Exception: return False
    return r.get("points", 0) >= min_points and abs(r.get("z_offset_mm", 99.0)) <= max_zoff

def require_idle():
    st = print_state()
    if st in ("printing", "paused"): raise SystemExit(f"printer is {st}: refusing to move it or touch the camera")

# ---------------------------------------------------------------- stream
class MjpegRecorder:
    def __init__(self, out_dir=None, url=None, keep_latest=True):
        self.out_dir = out_dir; self.url = url or find_stream_url(); self.frames = []  # (index, t_recv, file)
        self.latest = None; self.latest_i = -1; self.cv = threading.Condition(); self.stop_ev = threading.Event()
        self.err = None; self.wq = queue.Queue(maxsize=600); self.keep_latest = keep_latest
        import collections; self.recent = collections.deque(maxlen=400)  # (i, t, jpeg) for in-order reading (wait_next)
        if out_dir: os.makedirs(out_dir, exist_ok=True)
    def start(self):
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()
        self.wth = threading.Thread(target=self._writer, daemon=True); self.wth.start()
        t0 = now()
        while self.latest_i < 1 and now() - t0 < 15 and self.err is None: time.sleep(0.02)
        if self.latest_i < 1: raise RuntimeError(f"no frames from {self.url}: {self.err}")
        return self
    def _run(self):
        self.reconnects = 0
        while not self.stop_ev.is_set():
            try: self._read()
            except Exception as e:
                if self.stop_ev.is_set(): break
                self.reconnects += 1; print(f"stream dropped ({e}); reconnecting", flush=True)
                if self.reconnects > 5: self.err = e; break
                time.sleep(0.5)
        self.wq.put(None)
    def _read(self):
        if True:
            r = urllib.request.urlopen(self.url, timeout=10)
            while not self.stop_ev.is_set():
                line = r.readline()
                if not line: raise RuntimeError("stream ended")
                if not line.startswith(b"--"): continue
                hdr = {}
                while True:
                    h = r.readline()
                    if h in (b"\r\n", b"\n", b""): break
                    k, _, v = h.decode("latin1").partition(":"); hdr[k.strip().lower()] = v.strip()
                data = r.read(int(hdr["content-length"])); t = now()
                i = len(self.frames); f = f"f{i:06d}.jpg" if self.out_dir else None
                self.frames.append((i, t, f))
                if self.out_dir: self.wq.put((f, data))
                with self.cv: self.latest, self.latest_i = (i, t, data), i; self.recent.append((i, t, data)); self.cv.notify_all()
    def _writer(self):
        while True:
            it = self.wq.get()
            if it is None: break
            open(os.path.join(self.out_dir, it[0]), "wb").write(it[1])
    def wait_new(self, after_i, timeout=5.0):
        """block until a frame newer than after_i arrives; returns (i, t, jpeg bytes)."""
        with self.cv:
            ok = self.cv.wait_for(lambda: self.latest_i > after_i or self.err is not None, timeout)
        if self.err is not None: raise RuntimeError(f"stream error: {self.err}")
        if not ok: raise RuntimeError("stream stalled")
        return self.latest
    def wait_next(self, after_i, timeout=5.0):
        """the NEXT frame after after_i, in order (wait_new returns the latest and so skips the backlog that builds up
        while a caller blocks on M400: a 10 s approach became one 117 px jump that LK could not follow close to the camera)."""
        with self.cv:
            ok = self.cv.wait_for(lambda: self.latest_i > after_i or self.err is not None, timeout)
            if self.err is not None: raise RuntimeError(f"stream error: {self.err}")
            if not ok: raise RuntimeError("stream stalled")
            for fr in self.recent:
                if fr[0] > after_i: return fr
            return self.latest
    def stop(self):
        self.stop_ev.set(); self.th.join(timeout=5); self.wth.join(timeout=60)
        return self.frames

def find_stream_url(fps=None):
    fps = STREAM_FPS if fps is None else fps
    for p in STREAM_URLS:
        u = (HOST + p) if p.startswith("/") else (HOST.rsplit(":", 1)[0] if HOST.count(":") > 1 else HOST) + p
        try:
            r = urllib.request.urlopen(u, timeout=5); ct = r.headers.get("Content-Type", ""); r.close()
            if "multipart" in ct: return u + (f"?fps={fps:g}" if fps > 0 else "")
        except Exception: pass
    raise RuntimeError(f"no MJPEG stream found under {HOST} (tried {STREAM_URLS})")

def decode(jpeg):
    import cv2
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)

# ---------------------------------------------------------------- motion
class PositionPoller:
    def __init__(self, hz=25.0):
        self.hz = hz; self.log = []  # (t_mid_pc, eventtime, x, y, z, rtt)
        self.stop_ev = threading.Event(); self.err = None
    def start(self):
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()
        t0 = now()
        while len(self.log) < 3 and now() - t0 < 5: time.sleep(0.02)
        if len(self.log) < 3: raise RuntimeError(f"position polling failed: {self.err}")
        return self
    def _run(self):
        while not self.stop_ev.is_set():
            t1 = now()
            try:
                r = query("motion_report=live_position", timeout=5); t2 = now()
                p = r["status"]["motion_report"]["live_position"]
                self.log.append((0.5 * (t1 + t2), float(r["eventtime"]), p[0], p[1], p[2], t2 - t1))
            except Exception as e: self.err = e
            dt = 1.0 / self.hz - (now() - t1)
            if dt > 0: time.sleep(dt)
    def stop(self):
        self.stop_ev.set(); self.th.join(timeout=5); return self.table()
    def table(self):
        """(t_pc, x, y, z) with times from Klipper's eventtime mapped onto the PC clock (removes HTTP jitter)."""
        L = np.array(self.log)
        if len(L) == 0: return L.reshape(0, 4)
        good = L[:, 5] <= np.percentile(L[:, 5], 50) + 1e-3  # fastest half of the requests: smallest timing error
        off = np.median(L[good, 0] - L[good, 1])
        return np.c_[L[:, 1] + off, L[:, 2:5]]
    def pos_at(self, t):
        T = self.table(); t = np.atleast_1d(t)
        return np.stack([np.interp(t, T[:, 0], T[:, k]) for k in (1, 2, 3)], -1)

def delays():
    """{'D_z': s, 'D_xy': s}: G-code send -> motion visible in the stream (sync_calib.py), or None if not calibrated."""
    if not os.path.exists(SYNC_FILE): return None
    d = json.load(open(SYNC_FILE)); return d if "D_z" in d else None

# ---------------------------------------------------------------- SSH (printer-side recording, exposure control)
def ssh_connect(timeout=15):
    """a new SSH connection to the printer (env U1_SSH_USER / U1_SSH_PASS, default root / snapmaker)"""
    import paramiko
    c = paramiko.SSHClient(); c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST.split("//")[-1].split(":")[0], username=os.environ.get("U1_SSH_USER", "root"), password=os.environ.get("U1_SSH_PASS", "snapmaker"),
              timeout=timeout, allow_agent=False, look_for_keys=False, banner_timeout=timeout, auth_timeout=timeout)
    return c

_ssh = [None, None]; _ssh_lock = threading.Lock()   # [host, connection]
def ssh():
    """one SSH connection per process, reused while it is alive (a connect costs ~1 s over Wi-Fi); shared by the
    printer-side recording (printer_rec) and the exposure control"""
    with _ssh_lock:
        h, c = _ssh; t = c.get_transport() if c is not None else None
        if h == HOST and t is not None and t.is_active(): return c
        if c is not None: c.close()
        _ssh[:] = [HOST, ssh_connect()]; return _ssh[1]

# ---------------------------------------------------------------- camera controls
# 2026-12-26 (GitHub PR #7, martinhofigueiredo; ported by hand): two ways to the same sensor settings. The extended
# firmware's /webcam/control (JSON-RPC), or, where that is missing, v4l2-ctl on the sensor over SSH. Stock firmware with
# Bespok3d's Camera HW Accel plugin needs the second: the plugin serves the extended firmware's /webcam and capture socket
# but not /webcam/control (503; its control-v4l2.py only runs with a "camera-controls" plugin that is not published).
# v4l2-ctl comes with Snapmaker's firmware (seen by the PR's author on 2.2.0.262).
V4L2_DEV = "/dev/v4l-subdev2"   # the MIPI camera's sensor (the extended firmware's and Bespok3d's init scripts)
def _v4l2(args, times=1):
    """run v4l2-ctl on the sensor over SSH; times > 1: the same command that often, ~0.03 s apart"""
    _, o, e = ssh().exec_command(" && sleep 0.03 && ".join([f"v4l2-ctl -d {V4L2_DEV} {args}"] * times), timeout=10)
    out = o.read().decode(errors="replace"); err = e.read().decode(errors="replace")
    if o.channel.recv_exit_status() != 0: raise RuntimeError(f"v4l2-ctl {args}: {(err or out).strip()[:200]}")
    return out

def _v4l2_list():
    """{name: {name, value, min, max}} from v4l2-ctl --list-ctrls lines such as
    'analogue_gain 0x009e0903 (int) : min=64 max=8192 step=1 default=64 value=858'"""
    import re
    out = {}
    for l in _v4l2("--list-ctrls").splitlines():
        m = re.match(r"\s*(\w+) 0x[0-9a-f]+ \(\w+\)\s*:(.*)", l)
        if not m: continue
        kv = {k: int(v) for k, v in re.findall(r"\b(min|max|value)=(-?\d+)", m.group(2))}
        if "value" in kv: out[m.group(1)] = dict(name=m.group(1), **kv)
    return out

_via = [None, ""]   # [host, "http" | "ssh" | "" (no exposure control)]
def control_via(refresh=False):
    """how this printer's exposure is set: "http" (/webcam/control), "ssh" (v4l2-ctl) or "" (not at all)"""
    if _via[0] == HOST and not refresh: return _via[1]
    via = ""
    for k in range(3):   # a Wi-Fi hiccup must not cost a scan its brackets; an HTTP error is an answer (not there)
        try: via = "http" if _control_list() else ""; break
        except urllib.error.HTTPError: break
        except Exception: time.sleep(1)
    if not via:
        try: via = "ssh" if {"exposure", "analogue_gain"} <= set(_v4l2_list()) else ""
        except Exception: pass   # no SSH login, no v4l2-ctl, another sensor
    _via[:] = [HOST, via]; return via

class CameraControl:
    def __init__(self): self._id = 0
    def rpc(self, method, params=None):
        if control_via() == "ssh":
            if method == "set":
                _v4l2("--set-ctrl=" + ",".join(f"{k}={int(v)}" for k, v in params["controls"].items()), params.get("times", 1)); return {}
            C = _v4l2_list()
            return {"controls": list(C.values())} if method == "list" else {"values": {k: C[k]["value"] for k in params["controls"]}}
        self._id += 1; body = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None: body["params"] = params
        req = urllib.request.Request(HOST + "/webcam/control", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=10))
        if "error" in r: raise RuntimeError(f"camera control {method}: {r['error']}")
        return r["result"]
    def list(self): return {c["name"]: c for c in self.rpc("list")["controls"]}
    def get(self, names): return self.rpc("get", {"controls": list(names)})["values"]
    def set(self, values, times=1):
        """times: over SSH, send it that often within ~0.1 s (the auto exposure, still settling after a bracket, can
        overwrite a single one before any frame shows it)"""
        p = {"controls": {k: int(v) for k, v in values.items()}}
        if times > 1 and control_via() == "ssh": p["times"] = times
        return self.rpc("set", p)

def restore_pending():
    """a previous run crashed with the camera changed: put the saved values back."""
    if not os.path.exists(RESTORE_FILE): return None
    vals = json.load(open(RESTORE_FILE)); CameraControl().set(vals); os.remove(RESTORE_FILE)
    print(f"restored camera controls from a previous run: {vals}", flush=True); return vals

class exposure_override:
    """with exposure_override({'exposure': 500}) as cc: ...  -> original values are restored on exit, even on errors."""
    def __init__(self, values): self.values = values; self.cc = CameraControl()
    def __enter__(self):
        restore_pending(); self.orig = self.cc.get(self.values.keys())
        json.dump(self.orig, open(RESTORE_FILE, "w"))  # written before the change: a crash can always be repaired
        self.cc.set(self.values); return self.cc
    def apply(self, values, times=1): self.cc.set(values, times)  # further changes inside the same override (keys must be a subset)
    def __exit__(self, *exc):
        for k in range(5):
            try:
                self.cc.set(self.orig); back = self.cc.get(self.orig.keys())
                if all(int(back[n]) == int(v) for n, v in self.orig.items()): break
            except Exception as e: print("camera restore retry:", e, flush=True); time.sleep(1)
        else:
            print("WARNING: camera controls NOT restored; run: python u1io.py restore", flush=True); return False
        os.remove(RESTORE_FILE); return False

# ---------------------------------------------------------------- snapshots on either firmware
# 2026-11-23, user: "make it a fully fleshed out app that anyone with a u1 can use. could you make it work on base
# firmware too?". Two camera paths, measured on this printer (extended firmware's [camera] internal: snapmaker = the
# stock camera service):
#   extended (paxx12): GET /webcam/snapshot.jpg, a fresh 1920x1080 JPEG; live view /webcam/webrtc; exposure via
#     /webcam/control.
#   stock: Snapmaker's unisrv "LAN monitor". Moonraker websocket JSON-RPC camera.start_monitor {domain: lan,
#     interval: 0} (no token needed on the LAN: /access/info login_required false) makes unisrv rewrite
#     /tmp/.monitor.jpg, which Moonraker serves as /server/files/camera/monitor.jpg: 1920x1080, a new frame every
#     ~0.19 s (5 fps), the picture ~1.3 s behind (light switched on -> visible), one wake lasts ~6 min (362 s). A read can
#     catch the file half-written (truncated JPEG / IncompleteRead): checked (SOI + EOI) and retried. No live
#     stream, no exposure control (no brackets).
CAMERA_MODE = os.environ.get("U1_CAMERA_MODE", "")   # "extended" | "stock"; "" = detected on first use
STOCK_PATH = "/server/files/camera/monitor.jpg"
WAKE_EVERY = 120.0   # re-send start_monitor this often while frames are wanted (one wake lasts ~6 min)
_wake = [0.0]; _seen = [None, 0.0]   # last stock bytes digest, time it was first seen
SOI, EOI = bytes([0xFF, 0xD8]), bytes([0xFF, 0xD9])

def jpeg_ok(b):
    return b is not None and len(b) > 2000 and b[:2] == SOI and b.rstrip(bytes([0]))[-2:] == EOI

def _get(path, timeout=5):
    try: return urllib.request.urlopen(HOST + path + ("&" if "?" in path else "?") + f"t={time.time():.3f}", timeout=timeout).read()
    except Exception: return None

def stock_wake(force=False):
    """ask the stock camera service to (keep) writing monitor.jpg; cheap, repeated every WAKE_EVERY s"""
    if not force and time.time() - _wake[0] < WAKE_EVERY: return True
    import websocket   # websocket-client
    ws_url = HOST.replace("https://", "wss://").replace("http://", "ws://") + "/websocket"
    try:
        ws = websocket.create_connection(ws_url, timeout=8)
        ws.send(json.dumps(dict(jsonrpc="2.0", id=7301, method="camera.start_monitor", params={"domain": "lan", "interval": 0})))
        t0 = time.time(); ok = False
        while time.time() - t0 < 6:
            m = json.loads(ws.recv())
            if m.get("id") == 7301: ok = "result" in m and (m["result"] or {}).get("state", "success") == "success"; break
        ws.close()
    except Exception: return False
    if ok: _wake[0] = time.time()
    return ok

def control_ok(timeout=4):
    """the extended firmware's camera control (JSON-RPC /webcam/control, exposure brackets and the printer-side recording's
    gain lock) answers. 2026-12-23 (GitHub issue #5): stock firmware 2.0.0 serves /webcam/snapshot.jpg too (only while
    its camera service is awake) but answers /webcam/control with HTTP 503 "Control not available"; the snapshot alone
    classified it "extended" and every sweep died on the 503 (since 2026-12-26 the brackets ask has_control instead)."""
    try: return _control_list(timeout)
    except Exception: return False

def _control_list(timeout=4):
    """True if /webcam/control lists its controls (raises on HTTP and network errors)"""
    req = urllib.request.Request(HOST + "/webcam/control", data=json.dumps({"jsonrpc": "2.0", "id": 0, "method": "list"}).encode(),
                                 headers={"Content-Type": "application/json"})
    return "result" in json.load(urllib.request.urlopen(req, timeout=timeout))

def has_control():
    """exposure brackets are possible: the fast camera path AND a way to set the exposure (control_via). Not the same as
    camera_mode() == "extended": with Bespok3d's camera plugin on the stock firmware the exposure goes over SSH, and
    without an SSH login there are no brackets."""
    return camera_mode() == "extended" and bool(control_via(refresh=True))

def fast_ok(timeout=5):
    """the hardware-accelerated camera at /webcam (extended firmware, or Bespok3d's Camera HW Accel plugin on the stock
    firmware) gives a whole 1920x1080 picture (the camera model is for that size)"""
    b = _get("/webcam/snapshot.jpg", timeout)
    if not jpeg_ok(b): return False
    import cv2
    im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    return im is not None and im.shape[:2] == (135, 240)

def detect_camera():
    """the best camera path this printer offers now: 'extended' (fast: /webcam), 'stock' (Snapmaker's camera service) or
    None. 2026-12-26 (PR #7, user: "it should pick the best option available, and fall back to stock if fast doesnt work
    at some point, and go to fast when available"): fast no longer needs /webcam/control (Bespok3d has none; the exposure
    control is found separately, has_control), and snapshot() switches between the two by itself."""
    if fast_ok(): return "extended"
    if stock_wake(force=True):
        t0 = time.time()
        while time.time() - t0 < 4:
            if jpeg_ok(_get(STOCK_PATH)): return "stock"
            time.sleep(0.2)
    return None

def camera_mode():
    if not CAMERA_MODE: set_mode(detect_camera())
    return CAMERA_MODE

FAST_RETRY = 60.0   # on the stock path: look at /webcam again this often (fast back -> use it)
_fast_try = [0.0]
def set_mode(m, why=""):
    """switch the camera path for this process and the programs it starts (U1_CAMERA_MODE)"""
    global CAMERA_MODE
    if why and m != CAMERA_MODE: print(f"camera: {why}", flush=True)
    CAMERA_MODE = m or ""
    if m: os.environ["U1_CAMERA_MODE"] = m
    else: os.environ.pop("U1_CAMERA_MODE", None)
    if m == "stock": _fast_try[0] = time.time()

# 2026-11-23 user: "does the app know to control the printer inside leds? it should turn them on if they are off when
# needed": the sweeps switched the chamber light on, the app's own camera uses (live view, turntable / object checks)
# did not. Klipper reports no state for cavity_led (its status is {}), so it is switched on, not read: at most once a
# minute, in the background (a SET_LED queues behind a running move; the picture must not wait), never during a print.
AUTO_LIGHT = False   # set by the app (server.py); the capture scripts switch it on themselves at their start
_light = [0.0]
def light_on(force=False):
    if not HOST or (not force and time.time() - _light[0] < 60): return
    _light[0] = time.time()
    def go():
        try:
            if print_state() in ("printing", "paused"): return
            gcode("SET_LED LED=cavity_led WHITE=1", timeout=60)
        except Exception: _light[0] = 0.0   # try again with the next picture
    import threading; threading.Thread(target=go, daemon=True).start()

_last = [0.0]   # when the extended firmware's camera was last read

def snapshot(timeout=10.0, new=False):
    """one complete, current camera JPEG (bytes) on either firmware. new=True (stock): a frame different from the last
    one returned (consecutive stock reads within ~0.2 s can be the same file: "two snapshots agree" checks need new)"""
    if AUTO_LIGHT: light_on()
    mode = camera_mode(); t0 = time.time()
    # 2026-12-26: the best path that works now. Stock: every FAST_RETRY s a look whether /webcam answers (again). Fast
    # failing: wake the stock camera service (stock firmware 2.0.0 serves /webcam only while it is awake) and try once
    # more, then stock snapshots. Stock failing: fast once more before giving up.
    if mode == "stock" and time.time() - _fast_try[0] > FAST_RETRY:
        _fast_try[0] = time.time()
        if fast_ok(3): set_mode("extended", "the fast camera answers: using it"); mode = "extended"
    if mode == "extended":
        for k in range(2):
            try: return _fast_snapshot(timeout)
            except Exception as e: err = e
            if k == 0: stock_wake(force=True)
        set_mode("stock", f"the fast camera stopped answering ({type(err).__name__}): stock snapshots"); mode = "stock"
    if mode == "stock":
        try: return _stock_snapshot(timeout, new)
        except RuntimeError:
            if not fast_ok(3): raise
            set_mode("extended", "no stock picture, the fast camera answers: using it"); return _fast_snapshot(timeout)
    raise RuntimeError(f"no camera found on {HOST or '(no printer set up)'} (neither the extended firmware's /webcam nor the stock camera service)")

def _fast_snapshot(timeout):
    # after a pause the first picture is an old one: 1.2 s after a move it still showed the bed moving in 6 of 8 tries,
    # the second one never did (2026-12-23)
    for _ in range(2 if time.time() - _last[0] > 0.3 else 1):
        b = urllib.request.urlopen(HOST + "/webcam/snapshot.jpg", timeout=timeout).read()
    _last[0] = time.time()
    if not jpeg_ok(b): raise RuntimeError("camera returned no picture")
    return b

def _stock_snapshot(timeout, new):
    stock_wake(); t0 = time.time()
    import hashlib
    while time.time() - t0 < timeout:
        b = _get(STOCK_PATH)
        if jpeg_ok(b):
            h = hashlib.md5(b).digest()
            if h != _seen[0]: _seen[0], _seen[1] = h, time.time(); return b
            if not new and time.time() - _seen[1] < 2.0: return b   # the same frame, but recent (5 fps source)
            if time.time() - _seen[1] > 2.0: stock_wake(force=True)   # no new frame for 2 s: the monitor went to sleep
        time.sleep(0.05)
    raise RuntimeError("camera: no new picture from the printer (stock camera service asleep?)")

def picture_lag():
    """seconds the camera picture trails the printer (wait this long after M400 before trusting a frame)"""
    return 2.0 if camera_mode() == "stock" else 1.2

def frame_brightness(jpeg):
    import cv2
    g = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4); return float(np.mean(g))

if __name__ == "__main__":
    a = sys.argv
    if len(a) > 1 and a[1] == "restore": print(restore_pending() or "nothing to restore")
    elif len(a) > 1 and a[1] == "controls": print(json.dumps(CameraControl().list(), indent=1))
    elif len(a) > 1 and a[1] == "stream":  # quick stream check: fps and frame size
        rec = MjpegRecorder().start(); time.sleep(float(a[2]) if len(a) > 2 else 5); fr = rec.stop()
        t = np.array([f[1] for f in fr]); print(f"{rec.url}: {len(fr)} frames, {len(fr) / (t[-1] - t[0]):.1f} fps, "
                                                 f"max gap {np.diff(t).max() * 1000:.0f} ms")
    else: print(__doc__)
