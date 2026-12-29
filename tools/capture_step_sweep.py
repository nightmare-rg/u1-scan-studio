"""Bed-Z sweep, stop-and-shoot (2026-11-15): the bed stops at every Z and a still snapshot is taken, so every frame's
Z is exact. Replaces the continuous video sweep (capture_video_sweep.py) whenever the stream is unreliable: on a weak
Wi-Fi evening (stream ~2.5 s late, ~5 fps delivered in bursts) the video sweep's per-frame Z came out 1-3 mm wrong
(scans with Z offsets of 1.1-2.8 mm and the object 6 mm too tall, wrong rest poses). /webcam/snapshot.jpg is fresh:
the image changes ~0.4 s after M400 and is settled by ~0.9 s; a snapshot takes ~0.1 s.
A frame is kept once two snapshots in a row agree (plate region, mean abs diff < --still, default 1.6; noise ~0.8).
Same command line and output layout as capture_video_sweep.py (<out>/frames/index.json with k, file, z, z_grid);
--speed / --flash are accepted and ignored.
usage: python capture_step_sweep.py <out> <z_start> <z_end> [--step 1.5] [--park X Y] [--zmin-safe Z] [--settle 0.85]
       [--brackets 0.35,0.14]
--brackets m1,m2 (2026-11-17): after each height's normal frame, one darker frame per factor: the analogue gain is set
to m x the current auto value and the first snapshot that really is darker is kept (the U1's auto exposure undoes a
manual change within ~0.6 s, but the frame right after the change has the new setting). Gain restored after each and
at the end (u1io.exposure_override, also on errors). Bracket frames go to <out>/frames/brackets.json {k, file, z,
exp_mult, ratio} - index.json keeps only the normal frames (silhouettes, carving)."""
import os, sys, json, time, urllib.request
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import u1io

def arg(a, k, d): return type(d)(a[a.index(k) + 1]) if k in a else d

def bright(im): return float(np.mean(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25)))

def exposure_for(cur, m):
    """camera settings for m x the current brightness, and the ones to put back. In bright light the auto exposure is already
    near the lowest gain (a scan with a bright object got no darker photo at all): the rest is taken from the exposure time."""
    g = cur["analogue_gain"] * m; new = {"analogue_gain": max(GAIN_MIN, int(round(g)))}
    if g < GAIN_MIN: new["exposure"] = max(1, int(round(cur["exposure"] * g / GAIN_MIN)))
    return new, {k: int(cur[k]) for k in new}

def bracket(fctx, cc, mults, base_b, fd, z, i, out):
    """dark frames at this height. The camera shows a gain change for ONE frame ~0.15 s later (then auto exposure
    takes over again), and a slow snapshot can miss it: short tries, the gain is set again if no dark frame came."""
    cur = cc.get(CONTROLS)   # once, before the first change: right after one the auto gain is up to twice too high
    for m in mults:
        new, old = exposure_for(cur, m); got = None
        for att in range(4):
            fctx.apply(new); t0 = time.time()
            while time.time() - t0 < 0.6:
                d, im = snap(); r = bright(im) / max(base_b, 1)
                if got is None or r < got[1]: got = (d, r)
            fctx.apply(old)
            if got[1] < 0.5 + 0.5 * m: break
            time.sleep(0.4)
        if got[1] >= 0.5 + 0.5 * m: print(f"  Z {z}: bracket x{m} not captured (darkest {got[1]:.2f})", flush=True); continue
        f = f"z{z:07.2f}_x{m:g}.jpg"; open(os.path.join(fd, f), "wb").write(got[0])
        out.append(dict(k=i, file=f, z=z, exp_mult=m, ratio=round(got[1], 3), gain=new["analogue_gain"], gain_auto=old["analogue_gain"], exposure=new.get("exposure"), tries=att + 1))
    t0 = time.time(); prev = None
    while time.time() - t0 < 2.0:   # auto exposure back (settles ~0.95 of before): two steady snapshots
        _, im = snap(); b = bright(im)
        if prev is not None and abs(b - prev) < 0.02 * prev and b > 0.85 * base_b: break
        prev = b

GAIN_MIN = 64; CONTROLS = ["analogue_gain", "exposure"]

def snap():
    for att in range(5):
        try:
            d = u1io.snapshot(new=True)   # either firmware; stock: a NEW frame (the two-in-a-row check below needs it)
            im = cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)
            if im is not None: return d, im
        except Exception as e: print("  snapshot retry:", e, flush=True)
        time.sleep(0.5)
    raise SystemExit("camera snapshot not answering")

def main():
    a = sys.argv; out, z0, z1 = a[1], float(a[2]), float(a[3]); st = arg(a, "--step", 1.5)
    park = (float(a[a.index("--park") + 1]), float(a[a.index("--park") + 2])) if "--park" in a else (135.0, 250.0)
    zsafe = arg(a, "--zmin-safe", 50.0); settle = arg(a, "--settle", 0.85); still = arg(a, "--still", 1.6)
    u1io.require_idle(); th = u1io.toolhead()
    if th["homed_axes"] != "xyz": sys.exit("not homed")
    if min(z0, z1) < zsafe: sys.exit(f"refusing: sweep goes below safe Z {zsafe}")
    if th["position"][2] < zsafe: sys.exit(f"refusing: current Z {th['position'][2]:.1f} below safe Z {zsafe}")
    fd = os.path.join(out, "frames"); os.makedirs(fd, exist_ok=True)
    u1io.gcode("SET_LED LED=cavity_led WHITE=1"); u1io.gcode(f"G90\nG0 X{park[0]} Y{park[1]} F6000"); u1io.gcode("M400")
    # whole-mm heights (the empty-plate references for carving are on a 1 mm grid, matched within 0.3 mm): a 1.5 mm
    # step alternates 1 and 2 mm. 1.5 mm vs 1 mm: ~2/3 of the time; 2 mm steps lost too many tracks (9295 -> 3708 points)
    sg = 1 if z1 > z0 else -1; m = int(abs(z1 - z0) / st + 1e-9)
    zl = list(dict.fromkeys([float(round(z0 + sg * i * st)) for i in range(m + 1)] + [float(round(z1))])); n = len(zl)
    idx = []; t0 = time.time(); extra = 0; brk = []
    mults = [float(x) for x in arg(a, "--brackets", "").split(",") if x]
    if mults and not u1io.has_control(): mults = []   # brackets need a way to set the exposure (u1io.control_via)
    fctx = cc = None
    if mults:
        fctx = u1io.exposure_override({k: int(v) for k, v in u1io.CameraControl().get(CONTROLS).items()}); cc = fctx.__enter__()
        import atexit; done = []
        def _restore():
            if not done: done.append(1); fctx.__exit__(None, None, None)
        atexit.register(_restore)   # the gain is put back on any exit (errors, SystemExit) as well
    roi = lambda im: cv2.cvtColor(cv2.resize(im, None, fx=0.25, fy=0.25), cv2.COLOR_BGR2GRAY)[150:270, 40:220].astype(np.float32)
    for i in range(n):
        # the stock picture trails ~1.3 s; asked at every height: the camera path can switch mid-sweep (u1io.snapshot)
        z = zl[i]; u1io.gcode(f"G0 Z{z:.3f} F900"); u1io.gcode("M400"); time.sleep(max(settle, 1.4) if u1io.camera_mode() == "stock" else settle)
        d, im = snap()
        for _ in range(8):  # until two snapshots in a row agree (the bed image has settled)
            d2, im2 = snap(); diff = float(np.abs(roi(im2) - roi(im)).mean()); d, im = d2, im2
            if diff < still: break
            extra += 1
        f = f"z{z:07.2f}.jpg"; open(os.path.join(fd, f), "wb").write(d)
        idx.append(dict(k=i, file=f, z=z, z_grid=z))
        if mults:
            try: bracket(fctx, cc, mults, bright(im), fd, z, i, brk)
            except Exception as e: print(f"  Z {z}: brackets failed: {e}", flush=True)
        if i % 20 == 0 or i == n - 1: print(f"step {i + 1}/{n} Z={z}", flush=True)
    if fctx: _restore()
    json.dump(idx, open(os.path.join(fd, "index.json"), "w"), indent=1)
    if mults: json.dump(brk, open(os.path.join(fd, "brackets.json"), "w"), indent=1); print(f"{len(brk)} bracket frames", flush=True)
    rep = dict(mode="step", frames=n, step=st, seconds=round(time.time() - t0, 1), extra_snapshots=extra, z=[z0, z1])
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1); print(json.dumps(rep), flush=True)

if __name__ == "__main__":
    main()
