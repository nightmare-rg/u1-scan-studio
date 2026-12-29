"""Toolhead clearance check for front-drive strokes (2026-11-17, plush scan).

The toolhead box (user-measured, data/toolhead_box_user.json: x -34..+24, y -65..+23 from the nozzle, 3.5..130 mm
above the tip) must not meet the object while the toolhead travels from the stroke end to the stroke start at the
travel height and then the bed rises to the stroke height. Region checked = union of the box footprints over that
travel x disc-relative heights 1.3 .. 185 (descent: bed from the travel Z up to the stroke Z; conservative).

A point of the region is EMPTY only if the camera sees background through it in the given frame: its pixel is not
object-coloured (saturation mask, dilated, so the object can only grow) and not static colour (labels etc., from the
empty-turntable library frame) - the U1 chassis/disc are black/white/grey. Points inside the toolhead's own current
box are empty (the toolhead is there). Anything else (object pixel, outside the image, static colour) = blocked.
usage (test): python clearance.py frame.jpg Z  -> prints blocked points, writes clearance_check.jpg"""
import os, sys, json
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
from track import cam
import u1paths; PAR = cam.load(u1paths.cam_file_argv())   # 2026-11-30: the scan's own camera / this printer's
TB = json.load(open(os.path.join(HERE, "..", "..", "data", "toolhead_box_user.json")))
BX, BY, BZ = TB["x"], TB["y"], TB["z_above_tip"]
Z_IN = -2.2   # nozzle tip relative to the disc top during a stroke

# 2026-11-24 (laptop scan, acrylic stand; user: "i still get some random toolhead path not clear errors, even though
# theres no issue"): the disc's own charcoal pattern reads as "coloured" in places. Near-black pixels with a faint tint,
# e.g. BGR (42, 38, 33), have S ~55 because S is a ratio (chroma 9 of V 42); dense marker rows and the drive-ring
# sectors at the front then merge into object blobs, and the toolhead path over them is "not verified empty". A pixel
# that is near-black (V < DARK_V, chroma < DARK_C) exactly where the tracked disc should show its charcoal pattern is
# the disc, not colour. Only there: a global rule would also drop dark object edges (the acrylic stand's left edge,
# 2026-11-24 test), and that is the side the toolhead passes.
DARK_V, DARK_C = 80, 16
_PAT = []
def _pattern_dark(s=5.0):
    """disc-frame points (mm, +y up) of the charcoal pattern (pattern_top.png, 24 px/mm) at s px/mm"""
    if not _PAT:
        g = cv2.imread(os.path.join(HERE, "pattern_top.png"), cv2.IMREAD_GRAYSCALE); n = int(round(g.shape[0] / 24.0 * s))
        d = cv2.resize(g, (n, n), interpolation=cv2.INTER_AREA) < 200; ys, xs = np.nonzero(d); c = n / 2
        _PAT.append(np.c_[(xs + 0.5 - c) / s, (c - ys - 0.5) / s])
    return _PAT[0]

def disc_dark(shape, pose, Z):
    """image pixels where the tracked disc top (pose cx, cy, theta, h; bed at Z) shows its charcoal pattern, grown 2 px"""
    q = _pattern_dark(); P = (Rz2(pose["theta"]) @ q.T).T + [pose["cx"], pose["cy"]]
    uv, dep = cam.project(PAR, np.c_[P, np.full(len(P), pose["h"] - Z)])
    H, W = shape[:2]; u = np.round(uv[:, 0]).astype(int); v = np.round(uv[:, 1]).astype(int)
    ok = (dep > 0) & (u >= 0) & (v >= 0) & (u < W) & (v < H); m = np.zeros((H, W), np.uint8); m[v[ok], u[ok]] = 1
    return cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0

def object_mask(img, static=None, disc=None):
    """object = saturated pixels (U1 chassis, disc, base: S < 10; light the plush bounces onto the white disc: S ~36;
    the plush: S >= 51), outline holes filled (dark visor, shaded patches must not read as empty space), dilated
    15 px: the mask can only grow. disc = (pose, bed Z) of the photo: near-black pixels on the disc's own charcoal
    pattern do not count (see DARK_V)"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); m = (hsv[..., 1] > 45) & (hsv[..., 2] > 40)
    if disc is not None and all(k in disc[0] for k in ("cx", "cy", "theta", "h")):
        i = img.astype(np.int16); m &= ~((hsv[..., 2] < DARK_V) & (i.max(2) - i.min(2) < DARK_C) & disc_dark(img.shape, disc[0], disc[1]))
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(m, cs, -1, 1, -1)
    return cv2.dilate(m, np.ones((31, 31), np.uint8))

# 2026-12-23 (GitHub issue #2: a camera with a colour tint made the printer's grey parts read as "coloured", the whole
# photo became object, every turn warned "toolhead path not clear"; user: "color correction is not the way"): with an
# empty-disc library filmed through THIS camera (process_scan.pick_library: the user's own recording, or the bundled one
# on the printer it was recorded on), object = what differs from the empty disc at the same angle and bed Z. The library
# photo is shifted by the static scene and its disc warped to the photo's disc pose (tt_build, as for the model's
# backgrounds); a pixel counts only if its colour (chromaticity) lies outside the library's local min..max (3 px) by
# more than BG_T, see bg_mask. The tint is in both photos and cancels.
# No such library: the colour test above (object_mask). Only ever used for the warning; never stops a scan by default.
BG = {}            # set_library(): dir, [(r_k dir, pose, {Z: file})] per angle
BG_T, BG_ENV, BG_MAX_DEG = 0.035, 7, 8.0
def set_library(ld):
    """use the empty-disc library ld (tt_scan.py --library) for the object masks; None: the colour test"""
    BG.clear()
    if not ld: return
    lj = json.load(open(os.path.join(ld, "library.json"))); ext = [os.path.join(os.path.dirname(ld), x) for x in lj.get("parts", [])]
    ang = []
    for k in range(len(lj.get("thetas") or [])):
        passes = []
        for d in [os.path.join(ld, f"r{k}")] + [os.path.join(x, f"r{k}") for x in ext]:
            if not os.path.exists(os.path.join(d, "pose.json")): continue
            ix = {round(float(e["z"]), 2): os.path.join(d, "frames", e["file"]) for e in json.load(open(os.path.join(d, "frames", "index.json")))}
            passes.append((json.load(open(os.path.join(d, "pose.json"))), ix))
        if passes: ang.append(passes)
    if ang: BG.update(dir=ld, angles=ang)

def background(pose, Z):
    """the library photo for a photo taken with the disc at pose and the bed at Z, aligned to it; None if there is none
    (no library, no angle within BG_MAX_DEG, or Z not recorded)"""
    if not BG: return None, None
    best = None
    for passes in BG["angles"]:
        for pr, ix in passes:
            f = ix.get(round(float(Z), 2)); d = abs((pr["theta"] - pose["theta"] + 180) % 360 - 180)
            if f and d <= BG_MAX_DEG and (best is None or d < best[0]): best = (d, pr, f)
    if best is None: return None, None
    ref = cv2.imread(best[2]); return (ref, best[1]) if ref is not None else (None, None)

# 2026-12-26 (issue #2 again, 1.2.1: "toolhead path not clear" on most turns of a centred gnome and a pill box, a few
# to ~1100 points): the camera's auto white balance follows the object in view, so the scan photo's colours are scaled
# per channel against the empty-disc recording. Chromaticity cancels exposure, not a change of colour balance: every
# mid-bright grey part of the printer read as changed (clipped white and dark parts did not, as in the user's
# pictures), and path points seen only against such parts were never verified empty. The library photo is now scaled
# by the per-channel gain of the pixels that still match it (as carve_multi.match_gain). U1_BG_NO_GAIN=1: off (tests).
BG_NO_GAIN = os.environ.get("U1_BG_NO_GAIN") == "1"
def match_gain(img, ref, diff_thr=28.0):
    """per-channel gain ref -> img from the pixels where both agree (not dark, not clipped; the object and other changes
    drop out over 3 rounds)"""
    s1, s0 = img[::4, ::4].reshape(-1, 3).astype(np.float32), ref[::4, ::4].reshape(-1, 3).astype(np.float32)
    ok = lit = (s0.min(1) > 25) & (s0.max(1) < 250) & (s1.max(1) < 250); g = np.ones(3, np.float32)
    for _ in range(3):
        if ok.sum() < 500: break
        g = np.array([np.median(s1[ok, c] / s0[ok, c]) for c in range(3)], np.float32)
        ok = lit & (np.abs(s1 - s0 * g).max(1) < 0.6 * diff_thr + 0.04 * s0.max(1))
    return np.clip(g, 0.5, 2.0)

def bg_mask(img, pose, Z):
    """object mask from the difference to the aligned empty-disc photo (same morphology as object_mask); None: no library photo"""
    ref, pr = background(pose, Z)
    if ref is None: return None
    import tt_build
    dx, dy = tt_build.chassis_shift(img, ref)
    if np.hypot(dx, dy) > 12.0: dx = dy = 0.0   # an object in the chassis window (tt_build.chassis_shift_robust): no shift
    ref = tt_build.warp_disc(tt_build.shift_img(ref, dx, dy), Z, pr, pose, centred=True)
    if not BG_NO_GAIN: ref = np.clip(ref.astype(np.float32) * match_gain(img, ref), 0, 255).astype(np.uint8)
    # COLOUR difference, not brightness: the auto exposure changes with an object in view and the light differs between
    # the empty-disc recording and the scan, locally too (cup scan: the disc front clipped white, grey in the recording),
    # so brightness differences flag the disc where the toolhead passes. The chromaticity b, g, r / (b + g + r) of the
    # photo against the library's local range (BG_ENV px): a camera tint is in both photos and cancels, exposure and
    # light intensity cancel. Like the colour test, a grey object on a grey background is not seen (V > 40 as there).
    def chroma(x):
        f = cv2.GaussianBlur(x, (0, 0), 1.5).astype(np.float32); return f / (f.sum(2, keepdims=True) + 30.0)   # +30: dark pixels stay near 0
    ca, cb = chroma(img), chroma(ref); k = np.ones((BG_ENV, BG_ENV), np.uint8)
    lo, hi = cv2.erode(cb, k), cv2.dilate(cb, k)
    # (cup scan 2026-11-30, own library: the whole cup incl. its white lid, which the colour test misses; the disc clean.
    # A colour-test term where the empty photo is not coloured added nothing on the object and ~11% of noise with a
    # simulated green tint, so it is not used.)
    m = (((ca < lo - BG_T) | (ca > hi + BG_T)).any(2) & (cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2] > 40)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(m, cs, -1, 1, -1)
    return cv2.dilate(m, np.ones((31, 31), np.uint8))

def scene_mask(img, disc=None):
    """object mask for the clearance check: the library difference when there is a library photo for it, else the colour test"""
    if disc is not None and BG and all(k in disc[0] for k in ("cx", "cy", "theta", "h")):
        try: m = bg_mask(img, disc[0], disc[1])
        except Exception as e: m = None; print(f"  empty-disc comparison failed ({type(e).__name__}: {e}): colour test", flush=True)
        if m is not None: return m
    return object_mask(img, disc=disc)

def evidence_frame(img, disc=None):
    """object mask at half resolution (max over 2x2: it can only grow), for check_multi evidence lists"""
    m = scene_mask(img, disc=disc); H, W = m.shape; return m[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2).max((1, 3))

def static_mask(ref):
    """coloured pixels of the empty scene (labels, the camera's view of coloured parts): never proof of empty space"""
    hsv = cv2.cvtColor(ref, cv2.COLOR_BGR2HSV); m = ((hsv[..., 1] > 30) & (hsv[..., 2] > 40)).astype(np.uint8)
    return cv2.dilate(m, np.ones((15, 15), np.uint8))

def region(start_xy, end_xy, step=3.0):
    """points (printer x, y, disc-relative h) the toolhead box can occupy: travel end->start + descent at start"""
    pts = []
    for t in np.linspace(0, 1, 6):
        nx, ny = (1 - t) * np.array(end_xy) + t * np.array(start_xy)
        xs = np.arange(nx + BX[0], nx + BX[1] + 1e-6, step); ys = np.arange(ny + BY[0], ny + BY[1] + 1e-6, step)
        hs = np.arange(Z_IN + BZ[0], 185.0 + 1e-6, step)
        X, Y, H = np.meshgrid(xs, ys, hs, indexing="ij"); pts.append(np.c_[X.ravel(), Y.ravel(), H.ravel()])
    P = np.unique(np.round(np.concatenate(pts), 1), axis=0); return P

def check(frames, h_disc, start_xy, end_xy, cur_xy, axis=None, r_skip=None, save=None):
    """frames: [(img, bed Z)] taken with the toolhead at cur_xy and the table at its current angle (e.g. the latest
    sweep). A point is empty if ANY frame sees background through it. Returns (n_blocked, n_points)."""
    P = region(start_xy, end_xy)
    if axis is not None and r_skip is not None: P = P[np.hypot(P[:, 0] - axis[0], P[:, 1] - axis[1]) <= r_skip]
    empty = np.zeros(len(P), bool); seen = np.zeros(len(P), bool); last = None
    for img, Z in frames:
        m = object_mask(img)
        W = np.c_[P[:, 0], P[:, 1], P[:, 2] + h_disc - Z]; uv, dep = cam.project(PAR, W)
        u = np.round(uv[:, 0]).astype(int); v = np.round(uv[:, 1]).astype(int)
        inimg = (dep > 0) & (u >= 0) & (v >= 0) & (u < img.shape[1]) & (v < img.shape[0]); seen |= inimg
        e = np.zeros(len(P), bool); e[inimg] = m[v[inimg], u[inimg]] == 0
        # the toolhead's own current box (tip at bed Z above the disc top) is occupied by the toolhead itself
        tip_h = Z - h_disc   # nozzle tip height above the disc top
        e |= (P[:, 0] >= cur_xy[0] + BX[0]) & (P[:, 0] <= cur_xy[0] + BX[1]) & (P[:, 1] >= cur_xy[1] + BY[0]) & (P[:, 1] <= cur_xy[1] + BY[1]) &              (P[:, 2] >= tip_h + BZ[0]) & (P[:, 2] <= tip_h + BZ[1])
        empty |= e
        if last is None or Z == min(z for _, z in frames): last = (img, m, u, v, inimg)
    blocked = ~empty
    if save is not None:
        img, m, u, v, inimg = last; vis = img.copy(); vis[m > 0] = (0.6 * vis[m > 0] + [0, 0, 100]).astype(np.uint8)
        for uu, vv, b, ii in zip(u, v, blocked, inimg):
            if ii: cv2.circle(vis, (int(uu), int(vv)), 2, (0, 0, 255) if b else (0, 255, 0), -1)
        cv2.imwrite(save, cv2.resize(vis, (960, 540)))
    if blocked.any():
        B = P[blocked]; print(f"  clearance: {blocked.sum()} of {len(P)} points not verified empty; x {B[:, 0].min():.0f}..{B[:, 0].max():.0f} "
                              f"y {B[:, 1].min():.0f}..{B[:, 1].max():.0f} h {B[:, 2].min():.0f}..{B[:, 2].max():.0f} (never in view: {(~seen & blocked).sum()})", flush=True)
    return int(blocked.sum()), len(P), P[blocked]

def Rz2(deg):
    a = np.radians(deg); return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

def draw(vis, u, v, blocked, inimg, n_out):
    """the path points on the photo: empty green, then the unverified ones on top (red, ringed) so they are findable;
    points out of the photo are counted in the corner"""
    for uu, vv, ii in zip(u, v, inimg & ~blocked): cv2.circle(vis, (int(uu), int(vv)), 2, (0, 255, 0), -1)
    for uu, vv in zip(u[inimg & blocked], v[inimg & blocked]):
        cv2.circle(vis, (int(uu), int(vv)), 9, (255, 255, 255), 2); cv2.circle(vis, (int(uu), int(vv)), 5, (0, 0, 255), -1)
    vis = cv2.resize(vis, (960, 540))
    if blocked.any():
        t = f"not seen empty: {int((inimg & blocked).sum())} here (red)" + (f", {n_out} outside the photo" if n_out else "")
        cv2.putText(vis, t, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, t, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 80, 255), 2, cv2.LINE_AA)
    return vis

def check_multi(evidence, pose, start_xy, end_xy, r_skip=132.0, save=None, h_top=None):
    """evidence: [(frames [(img, Z)], pose {cx, cy, theta, h}, toolhead_xy)] from any earlier table angle (sweeps,
    tracking photos). The toolhead region (printer coords, table now at `pose`) is mapped into each evidence frame through
    the disc: q = R(-theta_now)(p - c_now) -> R(theta_e) q + c_e. A point is empty if ANY frame of ANY evidence sees
    background through it, or the toolhead itself occupied it then. Returns (n_blocked, n_points, blocked points)."""
    P = region(start_xy, end_xy); c0 = np.array([pose["cx"], pose["cy"]])
    P = P[np.hypot(P[:, 0] - c0[0], P[:, 1] - c0[1]) <= r_skip]
    # 2026-11-23 (globe figure, top 113.5-115.5 mm): the first check, before any sweep, has one photo that cannot see
    # the path above ~118 mm -> 10189 points "not verified", a false alarm. The height measurement (measure_height.py)
    # watched the object's whole width for anything above its top: no part of the object is above h_top.
    if h_top is not None: P = P[P[:, 2] <= h_top]
    q = (Rz2(-pose["theta"]) @ (P[:, :2] - c0).T).T; hr = P[:, 2]   # disc frame, height above the disc top
    empty = np.zeros(len(P), bool); seen = np.zeros(len(P), bool); vis_data = None
    # 2026-11-18: newest evidence first, and mask frames only test the points not yet shown empty (the result is the
    # same OR over all frames; ~73k points x ~250 frames by station 11 took 5-20 s a check)
    for frames, pe, cur in reversed(evidence):
        Pe_all = (Rz2(pe["theta"]) @ q.T).T + [pe["cx"], pe["cy"]]
        for img, Z in frames:
            photo = img.ndim != 2
            sel = slice(None) if photo else np.flatnonzero(~empty)   # photos: all points (the saved picture shows them)
            if not photo and not len(sel): continue
            Pe = Pe_all[sel]; hr_ = hr[sel]
            # img: a photo, or (2026-11-18) its object mask precomputed at half resolution (evidence_frame): every check
            # re-masked every earlier sweep frame (~450 by station 11, the station time grew 177 -> 214 s) and the
            # photos held ~2.7 GB
            if img.ndim == 2: m, sc, Hh, Ww = img, 2, 2 * img.shape[0], 2 * img.shape[1]
            else: m, sc, Hh, Ww = scene_mask(img, disc=(pe, Z)), 1, img.shape[0], img.shape[1]
            W = np.c_[Pe, hr_ + pe["h"] - Z]; uv, dep = cam.project(PAR, W)
            u = np.round(uv[:, 0]).astype(int); v = np.round(uv[:, 1]).astype(int)
            inimg = (dep > 0) & (u >= 0) & (v >= 0) & (u < Ww) & (v < Hh); seen[sel] |= inimg
            e = np.zeros(len(Pe), bool); e[inimg] = m[v[inimg] // sc, u[inimg] // sc] == 0
            tip_h = Z - pe["h"]   # nozzle tip height above the disc top at bed Z
            e |= (Pe[:, 0] >= cur[0] + BX[0]) & (Pe[:, 0] <= cur[0] + BX[1]) & (Pe[:, 1] >= cur[1] + BY[0]) & (Pe[:, 1] <= cur[1] + BY[1]) &                  (hr_ >= tip_h + BZ[0]) & (hr_ <= tip_h + BZ[1])
            empty[sel] |= e
            if sc == 1 and vis_data is None: vis_data = (img, m, u, v, inimg)   # the newest photo
    blocked = ~empty
    if save is not None and vis_data is not None:   # last evidence frame (the newest photo)
        img, m, u, v, inimg = vis_data; vis = img.copy(); vis[m > 0] = (0.6 * vis[m > 0] + [0, 0, 100]).astype(np.uint8)
        cv2.imwrite(save, draw(vis, u, v, blocked, inimg, int((blocked & ~inimg).sum())))
    if blocked.any():
        B = P[blocked]; print(f"  clearance: {blocked.sum()} of {len(P)} points not verified empty; x {B[:, 0].min():.0f}..{B[:, 0].max():.0f} "
                              f"y {B[:, 1].min():.0f}..{B[:, 1].max():.0f} h {B[:, 2].min():.0f}..{B[:, 2].max():.0f} (never in view: {(~seen & blocked).sum()})", flush=True)
    return int(blocked.sum()), len(P), P[blocked]

if __name__ == "__main__":
    import track, glob
    sd = sys.argv[1]; pose = json.load(open(os.path.join(sd, "pose.json"))); idx = json.load(open(os.path.join(sd, "frames", "index.json")))
    frames = [(cv2.imread(os.path.join(sd, "frames", e["file"])), e["z"]) for e in idx]
    CX, CY = 135.64, 151.68
    def xy(b): return CX + 125 * np.cos(np.radians(b)), CY + 125 * np.sin(np.radians(b))
    n, N, B = check(frames, pose["h"], xy(271.32), xy(255.2), xy(255.2), axis=(pose["cx"], pose["cy"]), r_skip=132.0, save=os.path.join(sd, "clearance_check.jpg"))
    print(f"blocked {n} of {N}")
