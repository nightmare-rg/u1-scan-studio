"""Bed-Z sweep, stop-and-shoot, with the frames taken from a recording ON THE PRINTER (2026-11-17). Same command line
and output as capture_step_sweep.py (<out>/frames/index.json {k, file, z, z_grid}, brackets.json, report.json).
Measured on the 30 fps recording (empty disc, 2.5 mm steps at F900): the move shows in frames from ~0.17 s before M400
returns; frames 0.2 s after M400 are ~95% as sharp as a still, 0.45 s after fully (the continuous ramp,
capture_ramp_sweep.py, is soft: 45-60% sharpness even at 1.5 mm/s, the moving Z axis shakes the image). So each
height's frame is the first one >= --settle s (default 0.45) after M400, instead of polling snapshots over Wi-Fi
(0.85 s + two agreeing snapshots).
2026-11-18: Z moves at --zspeed (default 30 mm/s = max_z_velocity; empty-disc test: after a 10/20 mm step at 30 mm/s
the frames are 0.93-0.95 sharp at +0.3 s, 0.98-0.99 at +0.45, 1.00 at +0.55 -- the same as at 15 mm/s). A move costs
~0.33 s more than planned (Klipper's start delay from idle): 10 mm 0.73 s at 30 mm/s vs 1.03 s at 15.
--brackets-gap 0 chains the brackets (x0.35, 0.15 s later x0.14, no restore + 0.3 s gap): tried 2026-11-18 and NOT the
default: in a real sweep only 13/21 x0.35 passed (ratios 0.62-0.67) and the x0.14 ones came out 0.35-0.52 (gap
scheme: ~0.56 / ~0.29).
Brackets (default, 2026-11-17): right after that frame the gain is set to m1 x auto for 0.12 s, restored,
0.3 s later (the restore overshoots bright ~0.15 s) m2 x auto; the darkest frame (smallest JPEG) in each window is kept if it really is darker
(ratio < 0.5 + 0.5 m). Measured 2026-12-23: x0.35 shows 0.07..0.24 s after the command (5 frames), x0.14 in ONE frame at
0.06..0.14 s. The auto exposure, still settling after the first bracket, can overwrite the second before any frame
shows it: over SSH (v4l2-ctl, stock firmware with Bespok3d) the second is sent 3 times (GitHub PR #7, 2026-12-26: x0.14
kept 6 of 10 sent once, 10 of 10 sent 3 times; /webcam/control still sends it once). The 0.5 s move to the next height
lets auto exposure recover before its frame.
Frames are fetched at the end over SSH (full 1080p, ~280 KB each, ~1.3 MB/s Wi-Fi).
usage: python capture_local_step.py <out> <z_start> <z_end> [--step 1.5] [--park X Y] [--zmin-safe Z]
       [--settle 0.45] [--zspeed 30] [--brackets-gap 0.3] [--brackets 0.35,0.14] [--no-park-move] [--keep-rec]"""
import os, sys, json, time
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import u1io, printer_rec
from capture_step_sweep import exposure_for, CONTROLS

def arg(a, k, d): return type(d)(a[a.index(k) + 1]) if k in a else d
def bright(im): return float(np.mean(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=0.25, fy=0.25)))
HOLD, GAP = 0.15, 0.3   # a gain change darkens frames +0.07..+0.21 s only (auto exposure takes over)

def main():
    a = sys.argv; out, z0, z1 = a[1], float(a[2]), float(a[3]); st = arg(a, "--step", 1.5)
    park = (float(a[a.index("--park") + 1]), float(a[a.index("--park") + 2])) if "--park" in a else (135.0, 250.0)
    zsafe = arg(a, "--zmin-safe", 50.0); settle = arg(a, "--settle", 0.45)
    mults = [float(x) for x in arg(a, "--brackets", "").split(",") if x]
    if mults and not u1io.has_control(): mults = []   # brackets need a way to set the exposure
    fz = 60.0 * min(30.0, max(1.0, arg(a, "--zspeed", 30.0))); gap = arg(a, "--brackets-gap", GAP)
    u1io.require_idle(); th = u1io.toolhead()
    if th["homed_axes"] != "xyz": sys.exit("not homed")
    if min(z0, z1) < zsafe: sys.exit(f"refusing: sweep goes below safe Z {zsafe}")
    if th["position"][2] < zsafe: sys.exit(f"refusing: current Z {th['position'][2]:.1f} below safe Z {zsafe}")
    fd = os.path.join(out, "frames"); os.makedirs(fd, exist_ok=True)
    u1io.gcode("SET_LED LED=cavity_led WHITE=1")
    if "--no-park-move" not in a: u1io.gcode(f"G90\nG0 X{park[0]} Y{park[1]} F6000"); u1io.gcode("M400")
    sg = 1 if z1 > z0 else -1; m = int(abs(z1 - z0) / st + 1e-9)   # whole-mm heights, as capture_step_sweep.py
    zl = list(dict.fromkeys([float(round(z0 + sg * i * st)) for i in range(m + 1)] + [float(round(z1))])); n = len(zl)
    t_all = time.time()
    rec = printer_rec.PrinterRec("lstep_" + os.path.basename(os.path.normpath(out)), max_s=900).start()
    fctx = cc = None; shots = []   # (z, t_m400, [(m, t_sent, t_answered, g0, gm)])
    if mults:
        fctx = u1io.exposure_override({k: int(v) for k, v in u1io.CameraControl().get(CONTROLS).items()}); cc = fctx.__enter__()
    try:
        for i, z in enumerate(zl):
            u1io.gcode(f"G0 Z{z:.3f} F{fz:.0f}\nM400"); te = u1io.now(); fl = []
            if mults:
                while u1io.now() < te + settle + 0.05: time.sleep(0.003)   # the normal frame comes first
                cur = cc.get(CONTROLS)   # only now: for ~0.4 s after a bracket the auto gain is up to twice too high
                for q, mm in enumerate(mults):
                    if q and gap > 0: fctx.apply(old); time.sleep(gap)   # old scheme: restore, wait out the overshoot
                    new, old = exposure_for(cur, mm); tf = u1io.now(); fctx.apply(new, 3 if q else 1); fl.append((mm, tf, u1io.now(), old["analogue_gain"], new["analogue_gain"]))
                    time.sleep(HOLD)
                fctx.apply(old)
            else:
                while u1io.now() < te + settle + 0.05: time.sleep(0.003)
            shots.append((z, te, fl))
            if i % 20 == 0 or i == n - 1: print(f"step {i + 1}/{n} Z={z}", flush=True)
        time.sleep(0.3)
    finally:
        if fctx: fctx.__exit__(None, None, None)
        A = rec.stop()
    t_move = time.time() - t_all
    t = A[:, 3]; sz = A[:, 2]; want = {}; brk_c = []
    for k, (z, te, fl) in enumerate(shots):
        c = np.flatnonzero(t >= te + settle)
        if not len(c): print(f"  Z {z}: no frame after settle", flush=True); continue
        j = int(c[0])
        if fl and t[j] > fl[0][1] - 0.01: print(f"  Z {z}: normal frame overlaps the flash ({t[j] - te:.2f} s)", flush=True)
        want[k] = j
        for q, (mm, tf, ta, g0, gm) in enumerate(fl):   # the camera got the change between sent and answered: far apart on poor Wi-Fi
            t_end = min(ta + 0.24, fl[q + 1][1] + 0.03) if q + 1 < len(fl) else ta + 0.24   # chained: stop before the next gain shows
            w = np.flatnonzero((t > tf + 0.04) & (t < t_end))
            if len(w): brk_c.append((k, int(w[np.argmin(sz[w])]), mm, g0, gm))
    ids = sorted(set(list(want.values()) + [b[1] for b in brk_c]))
    t1 = time.time(); paths = dict(zip(ids, rec.fetch(ids, os.path.join(out, "_rec"), prefix="r"))); t_fetch = time.time() - t1
    idx = []; base = {}
    for k, j in sorted(want.items()):
        z = shots[k][0]; f = f"z{z:07.2f}.jpg"; os.replace(paths[j], os.path.join(fd, f))
        idx.append(dict(k=k, file=f, z=z, z_grid=z, t_after_m400=round(float(t[j] - shots[k][1]), 3)))
        base[k] = bright(cv2.imread(os.path.join(fd, f)))
    brk = []
    for k, j, mm, g0, gm in brk_c:
        if k not in base: continue
        z = shots[k][0]; r = bright(cv2.imread(paths[j])) / max(base[k], 1)
        if r >= 0.5 + 0.5 * mm: print(f"  Z {z}: bracket x{mm} not dark enough ({r:.2f})", flush=True); continue
        f = f"z{z:07.2f}_x{mm:g}.jpg"; os.replace(paths[j], os.path.join(fd, f))
        brk.append(dict(k=k, file=f, z=z, exp_mult=mm, ratio=round(r, 3), gain=gm, gain_auto=g0))
    import shutil; shutil.rmtree(os.path.join(out, "_rec"), ignore_errors=True)
    if "--keep-rec" not in a: rec.delete()
    json.dump(idx, open(os.path.join(fd, "index.json"), "w"), indent=1)
    if mults: json.dump(brk, open(os.path.join(fd, "brackets.json"), "w"), indent=1); print(f"{len(brk)} bracket frames", flush=True)
    rep = dict(mode="local_step", frames=len(idx), step=st, settle=settle, zspeed=fz / 60, brackets_gap=gap, brackets=len(brk), seconds=round(time.time() - t_all, 1),
               seconds_moving=round(t_move, 1), seconds_fetch=round(t_fetch, 1), fps=round(len(A) / max(t[-1] - t[0], 1e-3), 1), z=[z0, z1])
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1); print(json.dumps(rep), flush=True)

if __name__ == "__main__":
    main()
