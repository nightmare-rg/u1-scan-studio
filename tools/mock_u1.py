"""Mock Snapmaker U1 (Moonraker) for testing the app without a printer (2026-11-23). Extends mock_kit.py with:
identity (/server/info, /printer/info, /machine/system_info, /access/info) and BOTH camera paths:
  MOCK_FW=extended  /webcam/snapshot.jpg
  MOCK_FW=stock     /server/files/camera/monitor.jpg, 404 until a websocket camera.start_monitor; then served for
                    MOCK_WAKE_S seconds (default 360, like the real printer), each read re-encoded so frames differ
  MOCK_FW=bespok3d  stock firmware + Bespok3d's camera plugin: the stock path AND /webcam/snapshot.jpg, but
                    /webcam/control answers 503 (2026-12-26)
  <outdir>/fast_off (a file): /webcam answers 502 while it exists (tests: the fast camera stops / comes back)
  MOCK_FW=none      no camera
Frames: MOCK_FRAMES dir of z<Z>.jpg (nearest to the bed Z), else a grey test picture.
Env as mock_kit.py: MOCK_Z, MOCK_HOMED. usage: python mock_u1.py <port> <print_task_config.json> <outdir>"""
import sys, os, json, time, urllib.parse, re, base64, hashlib, struct
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import numpy as np, cv2
port, ptc, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]; os.makedirs(out, exist_ok=True)
PTC = json.load(open(ptc))["result"]["status"]["print_task_config"]
FW = os.environ.get("MOCK_FW", "extended"); WAKE_S = float(os.environ.get("MOCK_WAKE_S", "360"))
S = dict(pos=[100.0, 100.0, float(os.environ.get("MOCK_Z", "30")), 0.0], homed=os.environ.get("MOCK_HOMED", "xyz"), state="standby", file="", t0=0, head=2,
         temps=[30, 31, 120, 30], targets=[0, 0, 0, 0], woke=0.0)
LOG = open(os.path.join(out, "gcode.log"), "a")

def frame():
    d = os.environ.get("MOCK_FRAMES")
    if d:
        fs = [f for f in os.listdir(d) if f.startswith("z") and f.endswith(".jpg")]
        im = cv2.imread(os.path.join(d, min(fs, key=lambda f: abs(float(f[1:-4]) - S["pos"][2]))))
    else:
        im = np.full((1080, 1920, 3), 70, np.uint8); cv2.putText(im, f"mock U1 Z {S['pos'][2]:.1f}", (80, 540), cv2.FONT_HERSHEY_SIMPLEX, 3, (230, 230, 230), 6)
    im = im.copy(); im[0, 0] = (int(time.time() * 10) % 255, 0, 0)   # every frame different (a live camera's noise)
    return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def send(self, code, body, ctype="application/json"):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def js(self, o): self.send(200, json.dumps({"result": o}).encode())
    def nf(self): self.send(404, json.dumps({"error": {"code": 404, "message": "Not Found"}}).encode())
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path == "/websocket" and self.headers.get("Upgrade", "").lower() == "websocket": return self.websocket()
        if u.path == "/server/info": return self.js(dict(klippy_connected=True, klippy_state="ready", components=["jsonrpc", "file_manager"]))
        if u.path == "/printer/info": return self.js(dict(state="ready", hostname="lava", software_version="2.0.0-paxx12-24" if FW == "extended" else "v2.0.0-snapmaker"))
        if u.path == "/access/info": return self.js(dict(default_source="moonraker", login_required=False, trusted=True))
        if u.path == "/machine/system_info":
            return self.js(dict(system_info=dict(product_info=dict(machine_type="Snapmaker U1", device_name="U1", firmware_version="2.0.0", serial_number=os.environ.get("MOCK_SERIAL", "00000000000000009999")))))
        if u.path == "/webcam/snapshot.jpg":
            return self.send(200, frame(), "image/jpeg") if FW in ("extended", "bespok3d") and not os.path.exists(os.path.join(out, "fast_off")) else self.send(502, b"bad gateway", "text/html")
        if u.path == "/server/files/camera/monitor.jpg":
            if FW in ("stock", "bespok3d") and time.time() - S["woke"] < WAKE_S: return self.send(200, frame(), "image/jpeg")
            return self.nf()
        if u.path != "/printer/objects/query": return self.nf()
        S["temps"][2] = max(30, S["temps"][2] - 3)
        prog = min(1, (time.time() - S["t0"]) / 60) if S["state"] == "printing" else 0
        if S["state"] == "printing" and prog >= 1: S["state"] = "complete"
        st = dict(toolhead=dict(position=S["pos"], homed_axes=S["homed"], extruder="extruder" if S["head"] == 0 else f"extruder{S['head']}", max_accel=10000),
                  print_stats=dict(state=S["state"], filename=S["file"], print_duration=time.time() - S["t0"] if S["t0"] else 0),
                  virtual_sdcard=dict(progress=prog), idle_timeout=dict(state="Idle"), webhooks=dict(state="ready"), print_task_config=PTC,
                  motion_report=dict(live_position=S["pos"]))
        for i in range(4): st["extruder" if i == 0 else f"extruder{i}"] = dict(temperature=S["temps"][i], target=S["targets"][i])
        self.js(dict(eventtime=time.time(), status=st))
    def websocket(self):   # just enough RFC 6455: one text frame in (camera.start_monitor), one reply out
        key = self.headers["Sec-WebSocket-Key"]; acc = base64.b64encode(hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest()).decode()
        self.send_response(101); self.send_header("Upgrade", "websocket"); self.send_header("Connection", "Upgrade"); self.send_header("Sec-WebSocket-Accept", acc); self.end_headers()
        r = self.rfile
        try:
            b1, b2 = r.read(2); n = b2 & 127
            if n == 126: n = struct.unpack(">H", r.read(2))[0]
            elif n == 127: n = struct.unpack(">Q", r.read(8))[0]
            mask = r.read(4) if b2 & 128 else b"\0\0\0\0"; data = bytes(c ^ mask[i % 4] for i, c in enumerate(r.read(n)))
            msg = json.loads(data)
            if msg.get("method") == "camera.start_monitor" and FW in ("stock", "bespok3d"): S["woke"] = time.time(); res = {"state": "success", "url": "/files/camera/monitor.jpg"}
            else: res = None
            rep = json.dumps({"jsonrpc": "2.0", "id": msg.get("id"), **({"result": res} if res else {"error": {"code": -32601, "message": "Method not found"}})}).encode()
            hdr = bytes([0x81, len(rep)]) if len(rep) < 126 else bytes([0x81, 126]) + struct.pack(">H", len(rep))
            self.wfile.write(hdr + rep); self.wfile.flush(); r.read(2)   # wait for the close
        except Exception: pass
        self.close_connection = True
    def do_POST(self):
        u = urllib.parse.urlparse(self.path); n = int(self.headers.get("Content-Length") or 0); body = self.rfile.read(n) if n else b""
        if u.path == "/webcam/control":   # the extended firmware's camera control (list/get/set)
            if FW != "extended": return self.send(503 if FW == "bespok3d" else 502, b"Control not available", "text/html")
            rq = json.loads(body); m = rq.get("method"); C = S.setdefault("controls", dict(exposure=1000, analogue_gain=400))
            if m == "set": C.update(rq["params"]["controls"])
            return self.js(dict(controls=[dict(name=k, value=v) for k, v in C.items()]) if m == "list" else dict(values=dict(C)))
        if u.path == "/server/files/upload":
            m = re.search(rb'filename="([^"]+)"\r\nContent-Type: [^\r]+\r\n\r\n', body); name = m.group(1).decode()
            data = body[m.end():body.rindex(b"\r\n--")]; open(os.path.join(out, name), "wb").write(data)
            LOG.write(f"UPLOAD {name} {len(data)}\n"); LOG.flush(); return self.js(dict(item=dict(path=name)))
        if u.path == "/printer/emergency_stop": LOG.write("ESTOP\n"); LOG.flush(); return self.js("ok")
        if u.path == "/printer/gcode/script":
            q = urllib.parse.parse_qs(u.query)
            if body and not body.startswith(b"{"): q.update(urllib.parse.parse_qs(body.decode(errors="replace")))
            sc = q["script"][0] if "script" in q else json.loads(body or b"{}").get("script", ""); LOG.write("GCODE " + sc.replace("\n", " | ") + "\n"); LOG.flush()
            m = re.search(r"SDCARD_PRINT_FILE_WITH_PARAMETERS FILENAME=(\S+)", sc)
            if m: S.update(state="printing", file=m.group(1), t0=time.time())
            m = re.search(r"\bT(\d) A0", sc)
            if m: S["head"] = int(m.group(1))
            if re.search(r"^G28(\s|$)", sc): time.sleep(3); S["homed"] = "xyz"
            for ln in sc.split("\n"):
                if re.match(r"G[01] ", ln):
                    for ax, v in re.findall(r"([XYZ])(-?[0-9.]+)", ln): S["pos"]["XYZ".index(ax)] = float(v)
            return self.js("ok")
        self.nf()
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
