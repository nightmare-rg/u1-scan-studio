"""Turntable scan driver (2026-11-17): stations at fixed table angles, each a stop-and-shoot bed-Z sweep
(tools/capture_step_sweep.py), the table turned between stations by the toolhead (pocket drive, see turn_test.py).
Each station's table pose (axis, angle) comes from the markers in its sweep frames -> <dir>/pose.json.
  scan pass:       python tt_scan.py <root> [--detail quick|standard|fine] [--stations 12] [--per 2] [--obj-h 45] [--drive front]
                   [--brackets 0.35,0.14 | --brackets none] [--local-rec]
                   --detail (2026-11-18): stations / height step / exposure brackets preset (CAPTURE below); single flags override
                   --local-rec: sweeps with capture_local_step.py (frames from the printer-side 30 fps recording, 59 vs 77 s)
  reference set:   python tt_scan.py <dir> --library --drive front      (bed EMPTY: all 24 pocket angles)
  reference pass:  python tt_scan.py <root> --reference     (bed EMPTY: same angles -> <root>/ref/r<k>)
Safety: every XY travel at Z >= obj_h + 10 (default 55); the nozzle goes low only at the rim drive point (r 125),
whose toolhead footprint stays outside the object zone; a stroke needs a pocket within 2 deg of the drive point and is
checked afterwards (15 +- 1 deg); Z0 = the disc top (homing probed it)."""
import os, sys, json, time, glob, subprocess, urllib.request
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # 2026-12-24 (issue #4): NumPy 2.2.6's OpenBLAS 0.3.29 crashes (access violation) or hangs when several of our threads multiply at once (cam.project in the 8 clearance threads: here 2 crashes + 1 hang in 3 runs at the warp grid size); one BLAS thread per call avoids it. Before numpy; the jobs inherit it
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); TOOLS = os.path.join(HERE, "..", "..", "tools")
sys.path.insert(0, HERE); sys.path.insert(0, TOOLS)
import u1io, track
from track import cam
from turn_test import CX, CY, DRIVE_B, R_P, Z_IN, ACCEL, F_ARC, nearest_pocket
# the disc axis the strokes push around (2026-11-22, user: "the turntable is designed to be placed in place of the plate,
# but placing it on top of the plate works as well. and make sure it does work that way too"): the probed axis CX, CY
# holds with the base on the bed's two pins. On top of the PEI sheet the base can sit a few mm off, so the axis the
# camera tracks (median of the last 5 looks with >= 25 markers) is used once it is more than AXIS_TOL from the probed
# one (on the pins the two agree to ~0.3 mm: the probed one stays). More than AXIS_MAX off: stop (not centred on the bed).
# Heights need nothing: homing on the disc puts Z 0 on the disc top either way.
# TESTED 2026-11-22 on the real printer: on top of the sheet the base SLIDES (pushes turned 10.1 of 12.6 deg and 8.4 of
# 10.8 deg, the base moved 6.6 mm along the push both times; the pins barely catch over the sheet). The app says: PEI
# sheet off. The axis following stays as a guard for a base slightly off its pins.
AXIS = [CX, CY]; AXIS_OBS = []; AXIS_TOL, AXIS_MAX = 1.0, 12.0
# 2026-11-30 (GitHub issue #1): a camera model that does not fit this printer's camera also puts the axis far off; it
# shows in the marker fit (~1 px with a fitting model, 3.9 px in the report): then the message points at the calibration
RMS_BAD = 2.0; AXIS_RMS = []
def axis_update(s):
    if s.get("used", 0) < 25 or "cx" not in s: return
    AXIS_OBS.append((s["cx"], s["cy"])); del AXIS_OBS[:-5]; AXIS_RMS.append(float(s.get("rms_px", 0))); del AXIS_RMS[:-5]
    mx, my = np.median(np.array(AXIS_OBS), axis=0); off = float(np.hypot(mx - CX, my - CY))
    if off > AXIS_MAX:
        rms = float(np.median(AXIS_RMS))
        if rms > RMS_BAD: raise SystemExit(f"the camera model does not match this printer's camera (the disc markers fit at {rms:.1f} px, "
                                           f"about 1 px when it matches; the disc axis reads {off:.1f} mm off): run Setup > Camera to calibrate it")
        raise SystemExit(f"the disc axis is {off:.1f} mm from its usual place ({mx:.1f}, {my:.1f}): centre the turntable on the bed")
    new = (float(mx), float(my)) if off > AXIS_TOL else (CX, CY)
    if np.hypot(new[0] - AXIS[0], new[1] - AXIS[1]) > 0.3:
        print(f"  disc axis {'from the camera' if off > AXIS_TOL else 'probed'}: ({new[0]:.2f}, {new[1]:.2f}), {off:.1f} mm from the probed one", flush=True)
    AXIS[:] = new
def xy(b, r=R_P): return AXIS[0] + r * np.cos(np.radians(b)), AXIS[1] + r * np.sin(np.radians(b))
# a shorter own-background recording (2026-11-22, user: "why is the background reference recording 50 minutes? thats much
# more than a scan" -> "go ahead with changes 1 and 2"):
# 1. stations on every OTHER pocket position (lattice index (theta - DRIVE_B) / 15 odd, like front_full r0 316.25 and
#    the scans so far): a 12-angle library (30 deg apart) covers every scan with per = 2 (at most one extra short stroke
#    for station 0)
# 2. scan heights on a 10 mm grid from Z 55 (Z_TOP = 55 + 10 k): a library at 10 mm (21 heights, 255 -> 55) covers Fine
#    (10), Standard (20) and Quick (40)
# 24 x 41 photos (50 min) -> 12 x 21. The bundled front_full (24 angles, 5 mm) covers both patterns as before.
LIB_PARITY = 1
def lattice_k(L): return int(round(((L - DRIVE_B) % 360) / 15.0)) % 24
def on_parity(base):   # the lattice angle base, or the next one clockwise if it has the other parity
    return base if lattice_k(base) % 2 == LIB_PARITY else base - 15.0

import u1paths
track.PAR = cam.load(u1paths.cam_file_argv())   # 2026-11-30: this printer's calibration (or the scan's own copy)
PARK = (135.0, 250.0); Z_TOP, Z_END, Z_STEP = 125.0, 55.0, 5.0; STEP = 15.0
# capture detail presets (2026-11-18, user: "make a quick scan version"); benchmarks: TURNTABLE.md "Detail levels".
# No --detail: the pre-2026-11-18 behaviour (= fine).
# 2026-11-19 heights (cup benchmark, TURNTABLE.md "Sweep heights"): 11 heights (20 mm) = 41 heights (5 mm) within the
# run-to-run spread (0.43 mm apart); 6 heights (40 mm) complete but softer (0.61 mm from 41, lumpier lid)
CAPTURE = {"quick":    dict(stations=12, per=2, z_step=40.0, brackets=""),   # 12 views: owl 6 views lumpy (2.9 mm), 12 clean (1.6)
           "standard": dict(stations=12, per=2, z_step=20.0, brackets="0.35,0.14"),
           "fine":     dict(stations=12, per=2, z_step=10.0, brackets="0.35,0.14")}
SLACK = [1.1]   # commanded minus turned (nozzle/pocket play), learned from the strokes (scan 2026-11-17: ~1.12 deg).
# 2026-12-23 (GitHub issue #2): a disc that turns freely has no play and can even run on (theirs: commanded ~14.9, turned
# 15.22, wanted 13.80): the slack may go negative, and a stroke is judged against the range it can honestly land in.
MAX_SHORT = 2   # strokes in a row that turned too little and are continued (turn_to)
MAX_OFF = 5.0   # the nozzle enters at the pocket's tracked bearing; the drive-point offset only matters for reach
# front drive: the nearest pocket is always within 7.5 deg (15 deg pitch); entering anywhere in +-7.5 keeps the toolhead
# box >= 100.5 mm from the axis and the stroke path >= 98.0 (as at 0), so any table angle works (2026-11-18: the owl was
# placed with the table turned by hand -> pocket 6.85 deg off, the scan stopped). Other drives keep 5 (frontleft 91.8).

def opt(n, d): a = sys.argv; return type(d)(a[a.index(n) + 1]) if n in a else d
def g(s): u1io.gcode(s)

def snap(tries=4):
    # 2026-11-18: one snapshot timed out (10 s) mid-scan with the app's live stream running; a stall is transient
    for i in range(tries):
        try:
            return cv2.imdecode(np.frombuffer(u1io.snapshot(), np.uint8), cv2.IMREAD_COLOR)   # either firmware (u1io)
        except (OSError, TimeoutError, RuntimeError) as e:
            if i == tries - 1: raise
            print(f"  snapshot failed ({type(e).__name__}), retry {i + 1}", flush=True); time.sleep(2.0)

import turn_test
# --drive back (2026-11-17, user): drive the pocket at the BACK of the table (bearing 91.32, same pocket lattice as the
# front drive 241.32): the toolhead and the X gantry stay behind the object, and no travel across the plate
def _plan_drive():
    try: return json.load(open(os.path.join(os.path.abspath(sys.argv[1]), "plan.json"))).get("drive")
    except Exception: return None
# 2026-11-18: a reference pass / resume takes the scan's drive from plan.json (the app's Reference button passed no
# --drive, so the cup reference ran with frontleft: toolhead parked at the back in the reference frames)
DRIVE = sys.argv[sys.argv.index("--drive") + 1] if "--drive" in sys.argv else (_plan_drive() or "frontleft")
# --drive front (2026-11-17, user): the holder sticks out toward the front, so the back drive still limits the object
# height; the front pocket (bearing 271.32) keeps the toolhead and gantry in front of the object instead.
# The back drive nudges the docked toolheads slightly (user: fine).
if DRIVE == "back": DRIVE_B = turn_test.DRIVE_B = DRIVE_B - 150.0
elif DRIVE == "front": DRIVE_B = turn_test.DRIVE_B = DRIVE_B + 30.0
BACK = DRIVE in ("back", "front")   # photo where the stroke ended, no travel to the park spot
if DRIVE == "front": PARK = (104.0, 31.0)   # sweeps from the front drive spot (where a stroke ends): no travel at all

ZF = 1800   # 2026-11-18: Z travel at 30 mm/s (max_z_velocity); settling after a stop is the same as at 15 mm/s
def look(zt):
    g(f"G90\nG0 Z{zt:.1f} F900\nM400")   # 15 mm/s: the look photo follows and the snapshot lags
    if not BACK: g(f"G0 X{PARK[0]} Y{PARK[1]} F6000\nM400")   # back drive: photo from where the stroke ended
    for i in range(3):   # one unreadable photo (a flicker of the light, a blurred picture) does not end the scan
        time.sleep(u1io.picture_lag())   # NOT shorter: the snapshot lags 1-2+ s (2026-11-18: after a 30 mm/s move it showed the bed still moving 1-2 s after M400); stock camera ~1.3 s behind: 2 s
        img = snap(); s = track.solve(img, zt)
        if "theta" in s: break
        print(f"  table not tracked in this photo ({s.get('n', 0)} markers), try {i + 1} of 3", flush=True)
    if "theta" not in s: raise SystemExit(f"table not tracked: {s}")
    axis_update(s)
    LAST.update(img=img, z=zt, s=s); return s

def _evs(d, pose=None):
    """clearance evidence of one station sweep: (mask, z) per frame, read in parallel; pose: the station's disc pose
    (the mask then ignores the disc's own near-black pattern, clearance.DARK_V)"""
    from concurrent.futures import ThreadPoolExecutor
    idx = json.load(open(os.path.join(d, "frames", "index.json")))
    with ThreadPoolExecutor(8) as ex: return list(ex.map(lambda e: (_ev(os.path.join(d, "frames", e["file"]), pose, e["z"]), e["z"]), idx))

def _ev(path, pose=None, z=None):
    import clearance; return clearance.evidence_frame(cv2.imread(path), None if pose is None else (pose, float(z)))

EVID = []        # clearance evidence: [(frames [(img, Z)], pose, toolhead_xy)] (front drive, object on the table)
LAST = {}
CHECK = False    # set in main: front drive scan pass with an object
ACCEPT_FIRST = 0 # unverified points allowed for the FIRST stroke only (after a reviewed check)
STRICT = "--strict-clearance" in sys.argv   # default: clearance problems are logged, never stop the scan (user)
TRUST_R = float(sys.argv[sys.argv.index("--trust-r") + 1]) if "--trust-r" in sys.argv else 0.0   # see clear_for_stroke
ROOT = None
H_TOP = [None]   # clearance: the object's top (measured, +2 mm); the path above it needs no look (set in main)

def check_stop(where):
    """the app (or a user) asks for a stop by creating <root>/STOP: honoured only between strokes and sweeps, never
    mid-stroke (the nozzle sits in a pocket during one)."""
    if ROOT and os.path.exists(os.path.join(ROOT, "STOP")):
        os.remove(os.path.join(ROOT, "STOP")); raise SystemExit(f"stopped on request ({where}); resume with the same command")

def clear_for_stroke(s, bk, k_stroke):
    """front drive: verify the space the toolhead box will pass through (travel to the stroke start + descent) is seen
    empty in the photos so far (clearance.py); stop otherwise"""
    global ACCEPT_FIRST
    import clearance
    pos = u1io.toolhead()["position"]; cur = (pos[0], pos[1])
    pose = {k: float(s[k]) for k in ("cx", "cy", "theta", "h")}
    ev = EVID + [([(LAST["img"], LAST["z"])], pose, cur)]
    sv = os.path.join(ROOT, f"clearance_{k_stroke:03d}.jpg")
    tc = time.time(); n, N, B = clearance.check_multi(ev, pose, xy(bk), cur, save=sv, h_top=H_TOP[0])
    print(f"  clearance check: {N - n} of {N} points verified empty ({time.time() - tc:.1f} s)", flush=True)
    if not STRICT:   # 2026-11-18, user: "it should just not stop me. thats pointless" -> warn and go on
        if n: print(f"  WARNING: {n} points of the toolhead path not verified empty (see {os.path.basename(sv)}); stroke anyway", flush=True)
        return
    if n > ACCEPT_FIRST:   # more views at this angle (bed Z only, toolhead parked: lowering the bed is always safe)
        fr = []
        for z in np.arange(LAST["z"] + 10.0, LAST["z"] + 81.0, 10.0):
            g(f"G0 Z{z:.1f} F900\nM400"); time.sleep(1.2); fr.append((snap(), float(z)))
        g(f"G0 Z{LAST['z']:.1f} F900\nM400")
        EVID.append((fr, pose, cur)); ev = EVID + [([(LAST["img"], LAST["z"])], pose, cur)]
        n, N, B = clearance.check_multi(ev, pose, xy(bk), cur, save=sv, h_top=H_TOP[0])
        print(f"  clearance re-check with {len(fr)} more views: {N - n} of {N} points verified empty", flush=True)
    if n > ACCEPT_FIRST and TRUST_R > 0:   # user confirmed the object stays inside TRUST_R of the axis (2026-11-17 plush)
        rr = np.hypot(B[:, 0] - pose["cx"], B[:, 1] - pose["cy"]); n = int((rr <= TRUST_R).sum())
        print(f"  {len(B) - n} unverified points lie beyond r {TRUST_R:g} (user: object inside it); {n} closer", flush=True)
    if n > ACCEPT_FIRST: raise SystemExit(f"clearance not verified ({n} points, see {sv}): stop before the stroke")
    ACCEPT_FIRST = 0

def stroke(b0, zt, turn, dry=False):
    old = u1io.query("toolhead=max_accel")["status"]["toolhead"]["max_accel"]
    g(f"G90\nG0 Z{zt:.1f} F{ZF}\nM400"); x, y = xy(b0); g(f"G0 X{x:.3f} Y{y:.3f} F6000\nM400")  # travel high
    g(f"G0 Z15 F{ZF}\nG0 Z8 F900\nM400"); g(f"G1 Z{5.0 if dry else Z_IN:.2f} F300\nM400"); g(f"SET_VELOCITY_LIMIT ACCEL={ACCEL}")
    n = 16; path = "\n".join("G1 X%.3f Y%.3f F%d" % (*xy(b0 - turn * i / n), F_ARC) for i in range(1, n + 1))
    try: g(path + "\nM400")
    finally: g(f"SET_VELOCITY_LIMIT ACCEL={old}"); g(f"G0 Z{zt:.1f} F600\nM400")   # lift straight up at the rim; slow on purpose: look() follows and the snapshot lags (a fast lift blurs it)

def turn_to(target, zt, log):
    """turn clockwise in pocket strokes until the table angle is within 2 deg of target (mod 360). Each stroke is sized
    so the NEXT pocket lands on the drive point (no build-up of the per-stroke shortfall), plus the learned slack."""
    s = look(zt); short = 0
    for _ in range(30):
        rem = (s["theta"] - target) % 360.0
        if rem < 2.0 or rem > 358.0: return s
        k, bk, off = nearest_pocket(s["theta"])
        if abs(off) > (7.6 if DRIVE == "front" else MAX_OFF): raise SystemExit(f"pocket {k} is {off:+.2f} deg from the drive point: stop")
        want = (bk + STEP - DRIVE_B + 180) % 360 - 180   # sized so the NEXT pocket lands on the drive point (7.5..22.5)
        if rem < want - 0.5: want = rem                    # ...but never past the target (plans made off the pocket lattice)
        cmd = want + float(np.mean(SLACK[-4:]))
        check_stop("before a stroke")
        if CHECK: clear_for_stroke(s, bk, len(log))
        t0 = time.time(); stroke(bk, zt, cmd); s2 = look(zt); d = (s["theta"] - s2["theta"] + 180) % 360 - 180
        log.append(dict(theta0=s["theta"], theta1=s2["theta"], want=round(want, 3), cmd=round(cmd, 3), turned=round(d, 3), s=round(time.time() - t0, 1)))
        print(f"  stroke: {s['theta']:.2f} -> {s2['theta']:.2f} ({d:+.2f} deg, wanted {want:.2f}, {time.time() - t0:.0f} s)", flush=True)
        if 1.0 < d < want - 1.0 and short < MAX_SHORT:
            # turned, but not far enough: the next round measures from here and pushes the rest. Not when the disc did not
            # move (blocked, or the nozzle missed the pocket) or its axis did (the base slides on the bed)
            moved = float(np.hypot(s2["cx"] - s["cx"], s2["cy"] - s["cy"]))
            if moved > 1.5: raise SystemExit(f"stroke turned {d:.2f} deg (wanted {want:.2f}) and the turntable's base moved {moved:.1f} mm: fix the base to the bed, then resume")
            short += 1; print(f"  turned too little: pushing the rest (try {short} of {MAX_SHORT})", flush=True); s = s2; continue
        # between "all the commanded travel" and "travel minus the play", 1 deg either way: more is a missed pocket or a
        # slipping disc (stop); within it the next stroke is planned from the measured angle anyway
        if not want - 1.0 <= d <= max(want, cmd) + 1.0: raise SystemExit(f"stroke turned {d:.2f} deg (wanted {want:.2f}, pushed {cmd:.2f}): stop")
        short = 0; SLACK.append(float(np.clip(cmd - d, -1.0, 2.0)))
        s = s2
    raise SystemExit("too many strokes")

def station_pose(d):
    idx = json.load(open(os.path.join(d, "frames", "index.json")))
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex: S = list(ex.map(lambda e: track.solve(cv2.imread(os.path.join(d, "frames", e["file"])), e["z"]), idx))
    for few in (25, 10):   # big objects hide most markers; under 25 the pose is less exact, but the build corrects it
        P = [(e["z"], s["cx"], s["cy"], s["theta"], s["h"], s["n"]) for e, s in zip(idx, S) if "theta" in s and s.get("used", 0) >= few]
        if P: break
    if not P: raise SystemExit("the camera sees too few of the disc's markers in this sweep: the object hides them, or the light changed")
    if few < 25: print(f"  only {few}-24 markers readable: this view's position is less exact", flush=True)
    P = np.array(P); th = P[:, 3]; th = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(th)))))
    pose = dict(cx=float(np.median(P[:, 1])), cy=float(np.median(P[:, 2])), theta=float(th % 360), h=float(np.median(P[:, 4])),
                frames=len(P), markers_median=int(np.median(P[:, 5])), theta_sd=float(np.std(((P[:, 3] - th + 180) % 360) - 180)))
    json.dump(pose, open(os.path.join(d, "pose.json"), "w"), indent=1); return pose

MEASURED = {}
def measure_object_height(z_end):
    """bed down to Z_MAX (away from the toolhead: always safe), toolhead to the park spot at the nozzle plane (an object
    up to 240 mm stays >= 15 mm below it), then the bed rises in 10-mm steps (only down to z_end, the scan's own lowest
    Z) until the object's top crosses the camera's horizon line (measure_height.py), and 2-mm steps for the last 10.
    Returns the height to use: the upper bound + 3 mm."""
    import measure_height as MH
    zmax = float(u1io.Z_MAX)
    g(f"G90\nG0 Z{zmax:.1f} F900\nM400"); g(f"G0 X{PARK[0]} Y{PARK[1]} F6000\nM400")
    cx, cy = AXIS   # probed axis, or the tracked one (axis_update) (the columns only need it roughly; a tall object can hide the markers at Z_MAX)
    def shoot(z):
        g(f"G0 Z{z:.1f} F900\nM400"); time.sleep(1.2); return snap()
    t0 = time.time(); print("measuring the object height (camera horizon, bed only):", flush=True)
    coarse = [zmax] + [float(z) for z in np.arange(zmax - 10.0, z_end - 1e-6, -10.0)]
    if coarse[-1] > z_end: coarse.append(float(z_end))
    lo, hi = MH.measure(shoot, coarse, cx, cy, PARK, log=lambda m: print(m, flush=True))
    if lo is None:
        h = hi; print(f"  no crossing down to Z {z_end:g}: the object is at most {hi:.1f} mm tall", flush=True)
    else:
        zc = lo - MH.CZ; zp = hi - MH.CZ
        if zp >= zmax - 1e-6: raise SystemExit(f"object taller than {lo:.0f} mm already at the lowest bed position: too tall for the turntable")
        fine = [zp] + [float(z) for z in np.arange(zp - 2.0, zc + 1e-6, -2.0)]
        lo2, hi2 = MH.measure(shoot, fine, cx, cy, PARK, log=lambda m: print(m, flush=True), step_check=False)
        if lo2 is not None: lo, hi = lo2, hi2
        h = hi; print(f"  object top between {lo:.1f} and {hi:.1f} mm", flush=True)
    MEASURED.update(lo=lo, hi=round(hi, 1), s=round(time.time() - t0))
    h = float(np.ceil(h + 3.0)); print(f"object height {h:g} mm (measured in {time.time() - t0:.0f} s)", flush=True)
    if h > 240: raise SystemExit(f"object {h:g} mm: taller than the overhead clearance (~250 mm)")
    return h

# scan head (2026-11-20, user: "for subsequent scans we should probably always use the same toolhead, so the background
# toolhead rack looks the same always" + "its just something the app does in the background itself when we start a
# scan"): the empty-disc backgrounds (front_full, 2026-11-18) show head 4 (extruder3) picked (klippy log). Every pass
# picks it first: bed down to Z_MAX (away from the toolhead: always safe; objects up to 240 mm stay >= 15 mm below the
# nozzle plane while the head goes to the rack), then T<n> A0 (physical head, no print mapping). Only when homed (a tool
# change on an unhomed U1 homes, and homing probes the disc centre). Then the picked nozzle must be cold: it pushes the
# PLA disc.
COLD_C = 45.0
def scan_head():
    if os.environ.get("U1_SCAN_HEAD"): return int(os.environ["U1_SCAN_HEAD"])
    try: return int(json.load(open(os.environ.get("U1_SETUP") or os.path.join(HERE, "..", "..", "data", "setup.json"))).get("scan_head", 3))
    except Exception: return 3

def ensure_scan_head():
    want = scan_head(); sec = "extruder" if want == 0 else f"extruder{want}"
    cur = u1io.query("toolhead=extruder")["status"]["toolhead"]["extruder"]
    if cur != sec:
        n = 1 + (int(cur[8:]) if cur[8:].isdigit() else 0)
        print(f"picking head {want + 1} (the backgrounds were taken with it; head {n} was picked): bed down first", flush=True)
        g(f"G90\nG0 Z{float(u1io.Z_MAX):.1f} F900\nM400"); g(f"T{want} A0\nM400")
        cur = u1io.query("toolhead=extruder")["status"]["toolhead"]["extruder"]
        if cur != sec: raise SystemExit(f"head {want + 1} not picked (toolhead reports {cur})")
    e = u1io.query(f"{sec}=temperature,target")["status"][sec]
    if e["temperature"] >= COLD_C or e["target"] > 0:
        raise SystemExit(f"head {want + 1} nozzle {e['temperature']:.0f} C (target {e['target']:.0f}): it pushes the PLA disc, wait until it is below {COLD_C:.0f} C")
    print(f"head {want + 1} picked, nozzle {e['temperature']:.0f} C", flush=True)

LOCAL_OFF = [False]   # the printer-side recording failed once in this run: snapshot sweeps from then on
def main():
    root = os.path.abspath(sys.argv[1]); ref = "--reference" in sys.argv
    # 2026-11-30: the camera this scan / library is captured with stays with it (u1paths.cam_file): processing and a
    # later reference pass keep using it, even after the printer is calibrated again
    os.makedirs(root, exist_ok=True)
    if not os.path.exists(os.path.join(root, "camera.json")): cam.save(track.PAR, os.path.join(root, "camera.json"))
    detail = opt("--detail", "fine")
    if detail not in CAPTURE: raise SystemExit(f"--detail: one of {', '.join(CAPTURE)}")
    CAP = CAPTURE[detail]; n_st = opt("--stations", CAP["stations"]); per = opt("--per", CAP["per"])
    br = opt("--brackets", CAP["brackets"]); br = "" if br in ("none", "0", "off") else br
    if br and not u1io.has_control():   # exposure brackets need a way to set the exposure (u1io.control_via)
        print("no exposure control on this camera: no exposure brackets", flush=True); br = ""
    global Z_TOP, Z_END, Z_STEP
    plan = os.path.join(root, "plan.json")
    P0 = json.load(open(plan)) if os.path.exists(plan) else {}
    lib = "--library" in sys.argv
    if P0 and not (ref or lib): print(f"RESUMING the existing plan ({os.path.basename(root)}/plan.json): heights {P0.get('z')}, object height {P0.get('obj_h')}, drive {P0.get('drive')}", flush=True)
    if "z" in P0: Z_TOP, Z_END, Z_STEP = P0["z"]   # resume/reference: same heights
    else: Z_TOP, Z_END, Z_STEP = opt("--z-top", 0.0) or None, opt("--z-end", Z_END), opt("--z-step", CAP["z_step"])
    if "brackets" in P0 and not (ref or lib): br = P0["brackets"]   # resume: same capture
    u1io.require_idle()
    if u1io.toolhead()["homed_axes"] != "xyz": raise SystemExit("not homed")
    ensure_scan_head()
    g("SET_IDLE_TIMEOUT TIMEOUT=3600"); g("SET_LED LED=cavity_led WHITE=1")
    # object height (2026-11-18, user: "it shouldnt be a user input"): measured by the camera (measure_height.py)
    # unless given (--obj-h, CLI only) or already in the plan (resume)
    if ref or lib: obj_h = 0.0
    elif "--obj-h" in sys.argv: obj_h = opt("--obj-h", 45.0)
    elif P0.get("obj_h"): obj_h = float(P0["obj_h"])
    else: obj_h = measure_object_height(Z_END)
    mh = MEASURED or P0.get("obj_h_measured") or {}
    if not (ref or lib): H_TOP[0] = mh["hi"] + 2.0 if mh.get("hi") else obj_h if "--obj-h" in sys.argv else None
    if Z_TOP is None: Z_TOP = 125.0 if (ref or lib) else min(u1io.Z_MAX, max(125.0, 55.0 + 10.0 * np.ceil((obj_h + 70.0 - 55.0) / 10.0)))   # view the top from ~75 mm above; on the 10 mm grid from Z 55 (libraries at 10 mm)
    if max(Z_TOP, Z_END) > u1io.Z_MAX: raise SystemExit(f"Z {max(Z_TOP, Z_END):g} is above the bed bottom limit Z_MAX {u1io.Z_MAX:g} (u1io.py)")
    zt = max(Z_END, obj_h + 10.0)
    if DRIVE == "front":
        # front drive (2026-11-17): every XY move is at the front rim (stroke start/end), the toolhead box (user-measured,
        # data/toolhead_box_user.json) stays >= 98 mm from the axis and the gantry is in front of the nozzle, so it is
        # never above an object inside r 93: travel only needs to clear the disc rim, not the object height.
        # Overhead clearance ~250 mm above the nozzle (user): objects up to ~240 mm tall.
        if obj_h > 240: raise SystemExit("object taller than the overhead clearance (~250 mm)")
        # 2026-11-22: travel never below Z 55 (toolhead underside >= 58 mm above the disc); a lower End Z (Custom) only
        # lowers the sweep, with the toolhead parked. The owl test at End Z 25 travelled at Z 25: clearance warnings at
        # h 25-58 in front of the object.
        zt = max(Z_END, 55.0)
    print(f"heights Z {Z_TOP:g} -> {Z_END:g} step {Z_STEP:g}; travel at Z {zt:g}; drive {DRIVE}", flush=True)
    t_all = time.time(); log = []
    global CHECK, ACCEPT_FIRST, ROOT
    ROOT = root; CHECK = DRIVE == "front" and not ref and "--library" not in sys.argv; ACCEPT_FIRST = opt("--accept-first", 0)
    if "--dry-stroke" in sys.argv:   # one stroke 5 mm above the disc at the drive pocket, then stop (watch it)
        s = look(zt); k, bk, off = nearest_pocket(s["theta"]); print(f"dry stroke: pocket {k} at {bk:.2f} ({off:+.2f} from the drive point)")
        stroke(bk, zt, STEP + 1.0, dry=True); s2 = look(zt); print(f"table moved {(s['theta'] - s2['theta'] + 180) % 360 - 180:+.3f} deg (expect 0)"); return
    if "--library" in sys.argv:   # reusable empty-table reference set: every pocket angle (24 x 15 deg), this park/Z list
        lp = os.path.join(root, "library.json")
        if os.path.exists(lp): targets = json.load(open(lp))["thetas"]
        else:
            # on the pocket lattice like a scan's stations (tt_build.py matches the nearest library angle): one short
            # stroke first unless within 2 deg; turns are clockwise only (2026-11-22, the app's own-background recording)
            s = look(zt); off = nearest_pocket(s["theta"])[2] if DRIVE == "front" else 0.0; L = s["theta"] - off
            if DRIVE != "front" or abs(off) < 2.0: first, base = s["theta"], L
            else: base = L if off > 0 else L - STEP; first = base
            n_lib = opt("--lib-angles", 12)   # 12: every other pocket (the scans' parity); 24: every pocket (front_full)
            if DRIVE == "front" and n_lib == 12 and on_parity(base) != base: base = on_parity(base); first = base
            targets = [first % 360] + [(base - 360.0 / n_lib * k) % 360 for k in range(1, n_lib)]
            json.dump(dict(thetas=targets, park=PARK, drive=DRIVE, z=[Z_TOP, Z_END, Z_STEP], note="empty turntable, Z0 = disc top"), open(lp, "w"), indent=1)
        out = [os.path.join(root, f"r{k}") for k in range(len(targets))]; ref = True
    elif ref:
        targets = json.load(open(plan))["thetas"]; out = [os.path.join(root, "ref", f"r{k}") for k in range(len(targets))]
    else:
        if os.path.exists(plan): targets = json.load(open(plan))["thetas"]   # resume: never re-plan (2026-11-17 bug)
        else:
            # stations 1.. on the pocket lattice (a pocket exactly at the drive point): whole 15-deg strokes; the first
            # stroke also realigns a table turned by hand (off up to 7.5 deg)
            # 2026-11-18: station 0 on the lattice as well (one short stroke first, unless within 2 deg), so every station
            # matches an angle of the empty-table library (data/turntable_refs) and the scan needs no reference pass
            s = look(zt); off = nearest_pocket(s["theta"])[2] if DRIVE == "front" else 0.0
            L = s["theta"] - off   # the lattice angle nearest the table (pocket exactly at the drive point)
            if DRIVE != "front" or abs(off) < 2.0: t0_, base = s["theta"], L
            else: base = L if off > 0 else L - STEP; t0_ = base   # turns are clockwise only (angle decreasing)
            if DRIVE == "front" and per % 2 == 0 and on_parity(base) != base: base = on_parity(base); t0_ = base   # 12-angle libraries (above)
            targets = [t0_ % 360] + [(base - per * STEP * k) % 360 for k in range(1, n_st)]
            json.dump(dict(thetas=targets, per=per, z=[Z_TOP, Z_END, Z_STEP], obj_h=obj_h, drive=DRIVE, obj_h_measured=MEASURED or None,
                           detail=detail, brackets=br), open(plan, "w"), indent=1)
        out = [os.path.join(root, f"s{k}") for k in range(n_st)]
    todo = [(k, tg, d) for k, (tg, d) in enumerate(zip(targets, out)) if not os.path.exists(os.path.join(d, "pose.json"))]
    if CHECK:   # evidence from stations already done (resume)
        # 2026-12-23 (GitHub issue #2): the path check compares with the empty-disc recording filmed through this camera
        # when there is one (clearance.set_library), so a camera's colour tint cannot make the whole photo "object"
        import clearance
        try:
            # only the user's OWN recording (u1paths.REFS_USER): the bundled ones show the developer's printer and disc colours
            import process_scan; ld = process_scan.pick_library(json.load(open(plan)), u1paths.cam_file(root))
            own = ld and os.path.abspath(ld).startswith(os.path.abspath(u1paths.REFS_USER) + os.sep)
            clearance.set_library(ld if own else None)
        except Exception as e: clearance.set_library(None); print(f"  empty-disc recording not used ({type(e).__name__}: {e})", flush=True)
        print("toolhead path check: " + (f"compared with the empty-disc recording ({os.path.basename(ld)})" if clearance.BG else
                                         "colour test (no own empty-disc recording for this scan: Setup > Background)"), flush=True)
        for d in out:
            if os.path.exists(os.path.join(d, "pose.json")):
                pd = json.load(open(os.path.join(d, "pose.json"))); EVID.append((_evs(d, pd), pd, PARK))
        print(f"clearance evidence: {len(EVID)} earlier sweeps", flush=True)
    th = look(zt)["theta"]; todo.sort(key=lambda t: (th - t[1] + 2.0) % 360.0)   # clockwise order from here
    if "--only" in sys.argv: todo = todo[:opt("--only", 1)]   # e.g. station 0 alone (no stroke) to check clearance first
    lf = os.path.join(root, "strokes_ref.json" if ref else "strokes.json")
    if os.path.exists(lf): log = json.load(open(lf))
    for k, tg, d in todo:
        print(f"\n== station {k}: target angle {tg:.2f}", flush=True); t0 = time.time()
        turn_to(tg, zt, log); t_turn = time.time() - t0
        check_stop("before a sweep")
        g(f"G0 Z{zt:.1f} F{ZF}\nM400"); t1 = time.time()
        def sweep(local):
            return subprocess.run([sys.executable, os.path.join(TOOLS, "capture_local_step.py" if local else "capture_step_sweep.py"), d, str(Z_TOP), str(Z_END), "--step", str(Z_STEP),
                                   "--park", str(PARK[0]), str(PARK[1]), "--zmin-safe", str((Z_END if DRIVE == "front" else zt) - 1)]
                                  + ([] if (ref or not br) else ["--brackets", br]), capture_output=True, text=True)
        # 2026-12-26 (user: fall back to stock if fast stops working, go to fast when available): the printer-side recording
        # needs the fast camera; when it fails (or the camera is on the stock path now) the sweep is taken with snapshots,
        # which switch between fast and stock by themselves (u1io.snapshot)
        local = "--local-rec" in sys.argv and not LOCAL_OFF[0] and u1io.camera_mode() == "extended"
        r = sweep(local)
        if r.returncode != 0 and local:
            print(r.stdout[-1500:], r.stderr[-1500:]); print("  printer-side recording failed: this and the next sweeps with snapshots", flush=True)
            LOCAL_OFF[0] = True; import shutil; shutil.rmtree(os.path.join(d, "frames"), ignore_errors=True)   # the failed sweep's frames
            g(f"G0 Z{zt:.1f} F{ZF}\nM400"); r = sweep(False)
        if r.returncode != 0:   # 2026-12-27 (issue #4: only "Sweep failed" was shown): its last error line goes with it
            print(r.stdout[-2000:], r.stderr[-2000:])
            why = next((l.strip() for t in (r.stderr, r.stdout) for l in reversed(t.splitlines()) if l.strip() and not l.lstrip().startswith("{")), "")
            raise SystemExit("sweep failed" + (f": {why[:200]}" if why else f" (exit {r.returncode})"))
        for ln in r.stdout.splitlines():
            if "bracket" in ln and not ln.startswith("{"): print(ln, flush=True)   # missing exposures were silent
        json.dump(log, open(lf, "w"), indent=1); t_sw = time.time() - t1; t2 = time.time()
        p = station_pose(d)
        if CHECK: EVID.append((_evs(d, p), p, PARK))
        print(f"  times: turn {t_turn:.0f} s, sweep {t_sw:.0f} s, pose+evidence {time.time() - t2:.0f} s", flush=True)
        print(f"  sweep {time.time() - t0:.0f} s: axis ({p['cx']:.2f}, {p['cy']:.2f}) angle {p['theta']:.2f} "
                                    f"(sd {p['theta_sd']:.3f}), markers {p['markers_median']}", flush=True)
    json.dump(log, open(os.path.join(root, "strokes_ref.json" if ref else "strokes.json"), "w"), indent=1)
    g(f"G0 Z{zt:.1f} F{ZF}\nM400"); g(f"G0 X{PARK[0]} Y{PARK[1]} F6000\nM400")
    # bed down at the end (2026-11-22, user: "after a scan it should probably lower bed too for ease of use"): away from
    # the parked toolhead, always safe; the object comes off easily
    g(f"G0 Z{float(u1io.Z_MAX):.1f} F900\nM400"); g("G0 X10.0 Y10.0 F6000\nM400")   # toolhead to the front (app VIEW_XY), out of the camera's picture
    print(f"\n{'reference' if ref else 'scan'} pass done in {(time.time() - t_all) / 60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
