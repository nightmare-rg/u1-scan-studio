"""Turntable scan -> mesh, one command (2026-11-17; the app runs this as its "process" job):
  1. carve the hull (carve_multi.py, GPU)
  2. reconstruct (surface_recon.py: prep + train + eval; station poses free from iteration 200: U1_POSE_FROM=200)
  3. object movement check: the per-station pose corrections (pose_bake.py). A station whose correction moves a point
     80 mm above the object centre by more than --moved-mm (default 1.5; clown with no movement: <= ~1 mm) or turns
     more than --moved-deg (1.0) counts as moved -> bake the corrections into the station transforms, re-carve,
     reconstruct again (pass 2). Tested on the clown with injected movement (2 deg + 3 mm, + 1.5 deg tilt + 2 mm):
     pose error 3.2-3.6 mm -> 0.9-1.6 mm after pass 1 -> 0.4-1.3 mm after pass 2.
     2026-11-20: the presets now run ONE pass (--passes 2 brings the bake back). Purple plush (moved 1-2 deg): bake +
     re-carve + pass 2 grew flaps and strands (euler -158 cold / production warm p2 just as bad); one pass with the
     corrections learned from the station build: euler 2, held-out PSNR 21.74 (best), smooth. The movement check
     still runs and is reported.
  4. mesh of the LAST pass only (extract + photo texture + views; pass 1 no longer meshes when a pass 2 follows)
  5. trim the disc (trim_base.py --zlow 0 --z -1) -> mesh_clean.ply, views_clean.png
  6. repair where no photo could see (repair_mesh.py) -> <out>_fix<N>, the current model; the one before is kept
Detail presets (2026-11-18, user: "this is just too long ... make a quick scan version"): --detail quick|standard|fine
sets the carve voxel, the pixel budget, the training length, the mesh resolution and the pass count; single flags
(--voxel --budget --iters --res --passes) override the preset. Benchmarks: TURNTABLE.md "Detail levels".
Progress lines start with "## " (the app shows them as the step); process.json gets the timing of every step.
--build-only (2026-11-23): only the station build (CPU: layout + backgrounds into the scan folder), e.g. before
exporting a scan to build it on a PC with an NVIDIA GPU (the other PC then needs no background library).
usage: python process_scan.py <root> [--detail standard] [--passes N] [--skip-carve] [--moved-mm 1.5] [--moved-deg 1.0] [--build-only] [--resume] [--dark auto|on|off] [--no-repair]
--dark: a black object in front of the black chassis loses parts without this; auto looks at the rough shape (is_dark)
--no-repair (or U1_NO_REPAIR=1): step 6 is skipped (benchmarks against builds before the repair step)"""
import os, sys, json, subprocess, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # 2026-12-24 (issue #4): NumPy 2.2.6's OpenBLAS 0.3.29 crashes (access violation) or hangs when several of our threads multiply at once (cam.project in the 8 clearance threads: here 2 crashes + 1 hang in 3 runs at the warp grid size); one BLAS thread per call avoids it. Before numpy; the jobs inherit it
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PY = os.path.join(HERE, "..", ".venv_recon", *(("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")))
if not os.path.exists(PY): PY = sys.executable

# voxel: carve grid (mm); budget: training pixels kept (<= 60e6 stay on the GPU); iters: training iterations;
# res: mesh grid (mm); passes: max reconstruction passes (2nd only when the movement check finds a moved station);
# warm2: the 2nd pass starts from the 1st pass's surface with this share of the iterations (0: from scratch).
# Owl benchmarks 2026-11-18 (TURNTABLE.md "Detail levels"): run-to-run spread ~1.7 mm (soft wings); fine 31.8 min,
# standard 22 min (1.6-1.7 mm from fine, within that spread), quick 12 views 7.3 min (2.3 mm; 6 views lumpy, 2.9);
# warm pass 2: 159 s training instead of 434, same surface.
DETAIL = {
    "quick":    dict(voxel=1.0, budget=20e6, iters=2500, res=0.5, passes=1, warm2=0.4),
    "standard": dict(voxel=0.8, budget=40e6, iters=5000, res=0.35, passes=1, warm2=0.4),
    "fine":     dict(voxel=0.6, budget=150e6, iters=6000, res=0.25, passes=1, warm2=0.0),
}

# "own": recorded once on the user's printer from the app (Setup step 4, 2026-11-22, user: "the background could for sure
# change for other people setups. bundling my own scan for it is probably fine. but it should be an option to do the
# reference pass just once"): preferred over the bundled ones (recorded on the developer's printer)
import u1paths   # 2026-11-23: the own library lives with the user's data, the bundled ones with the program
LIBS = [os.path.join(u1paths.REFS_USER, "own")] + [os.path.join(u1paths.REFS_BUNDLED, n) for n in ("front_full", "front")]
def library_complete(l, lj):   # every angle recorded (a stopped recording is resumed, never used half done), in every part
    return len(lj.get("thetas", [])) > 0 and all(os.path.exists(os.path.join(d, f"r{k}", "pose.json")) for k in range(len(lj["thetas"]))
                                                for d in [l] + [os.path.join(os.path.dirname(l), x) for x in lj.get("parts", [])])
def library_heights(l, lj):
    """every height the library holds: its own Z list + its parts' (2026-11-22: extension passes, e.g. Z 45-25 added to a
    Z 255-55 recording; each part has its own library.json "z")"""
    zz = []
    for d, z in [(l, lj["z"])] + [(os.path.join(os.path.dirname(l), x), json.load(open(os.path.join(os.path.dirname(l), x, "library.json")))["z"]) for x in lj.get("parts", [])]:
        zt, ze, zs = z; zz += list(np.arange(min(zt, ze), max(zt, ze) + 1e-6, abs(zs)))
    return np.array(sorted(set(round(float(v), 2) for v in zz)))
LIB_CAM_PX = 5.0   # 2026-11-30: a library whose camera differs from the scan's by more (median px over the scan volume) shows another view
def lib_camera_ok(lib, camera):
    """the library's backgrounds were filmed through (nearly) the same camera view as the scan (u1paths.cam_file: the
    library's own copy, else the bundled camera). On another printer the bundled library shows another view."""
    try:
        import cam, calib_camera
        a, b = cam.load(camera or u1paths.cam_file()), cam.load(u1paths.cam_file(lib))
        return calib_camera.compare(a, b)["median"] <= LIB_CAM_PX
    except Exception as e:
        print(f"library camera check failed ({e}): library used", flush=True); return True

def pick_library(plan, camera=None):
    """empty-table library (tt_scan.py --library) whose heights cover the scan's: every scan height on the library's 5 mm
    grid and inside its range. front_full (Z 255 -> 55) covers every scan; None: the scan needs its own reference pass.
    (also used by the app to tell the user before / after a scan)"""
    # 2026-11-20: a disc printed in other colours (app setup, data/setup.json recommended=false) does not match the
    # black/white libraries: only a library recorded with the same disc colours (library.json disc_colours) is used
    try: setup = json.load(open(u1paths.SETUP))
    except Exception: setup = {}
    other = setup.get("recommended") is False
    for l in LIBS:
        if not os.path.exists(os.path.join(l, "library.json")): continue
        lj = json.load(open(os.path.join(l, "library.json")))
        if not library_complete(l, lj): continue
        # every station near a library angle (2026-11-22: 12-angle libraries hold every other pocket position; a scan on
        # the other positions needs one with 24). 8 deg: a 24-angle library always passes (old scans' station 0 sat up
        # to 7.5 deg off the lattice; tt_build takes the nearest angle and refine_disc corrects it)
        pth = (plan or {}).get("thetas"); lt = np.array(lj.get("thetas") or [])
        if pth and len(lt) and max(float(np.min(np.abs((lt - t + 180) % 360 - 180))) for t in pth) > 8.0: continue
        if other and lj.get("disc_colours") != setup.get("disc_colours"): continue
        if not lib_camera_ok(l, camera): continue   # filmed through another camera view (another printer, or the camera moved)
        if not other and lj.get("disc_recommended") is False: continue   # recorded with other colours, the disc is black/white now
        if not (plan or {}).get("z"): return l
        pt, pe, ps = plan["z"]; have = library_heights(l, lj)
        # the heights the sweep films (capture_step_sweep.py): from the top in steps, whole mm, plus the end height
        sg = 1 if pe > pt else -1; m = int(abs(pe - pt) / abs(ps) + 1e-9)
        zz = [float(round(pt + sg * i * abs(ps))) for i in range(m + 1)] + [float(round(pe))]
        if all(np.min(np.abs(have - z)) < 0.01 for z in zz): return l   # every scan height recorded
    return None

def arg(a, k, d): return type(d)(a[a.index(k) + 1]) if k in a else d

def restore_unbaked(root):
    """re-processing a scan starts from the station build, not from the last run's baked pose corrections: 2026-11-19
    plush_tt2 re-run baked a second correction on top of the first (stations 0.2-0.8 deg / 1-3.5 mm off a clean run,
    holes back). The baked chain is kept as a numbered backup (pose_bake.save_chain)."""
    import glob, pose_bake
    n = 0
    for sd in sorted(glob.glob(os.path.join(root, "s[0-9]*"))):
        cur, b0 = os.path.join(sd, "to_s0_chain.json"), os.path.join(sd, "to_s0_chain.bak0.json")
        if os.path.exists(cur) and os.path.exists(b0) and "baked from" in (json.load(open(cur)).get("note") or ""):
            c0 = json.load(open(b0)); pose_bake.save_chain(sd, np.array(c0["R"]), np.array(c0["t"]), "restored the station build (re-processing)"); n += 1
    if n: print(f"## restored the station build's poses in {n} stations (the last run's corrections are kept as backups)", flush=True)

def run(cmd, env, steps=True):
    print("## run: " + " ".join(os.path.basename(c) if i == 1 else c for i, c in enumerate(cmd)), flush=True)
    p = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout: print(line.rstrip() if steps else line.rstrip().removeprefix("## step: "), flush=True)
    if p.wait() != 0: raise SystemExit(f"step failed: {os.path.basename(next(c for c in cmd if c.endswith('.py')))} (exit {p.returncode})")

def movement(root, od, mm_lim, deg_lim):
    try:
        import torch; import pose_bake as P; cor, ctr = P.corrections(root, od)
    except ImportError:   # 2026-12-25 AMD on Windows: torch only in the build environment (.venv_recon, Python 3.12)
        r = subprocess.run([PY, "pose_bake.py", root, "--corrections", od], cwd=HERE, capture_output=True, text=True)
        line = next((l for l in r.stdout.splitlines() if l.startswith("CORRECTIONS ")), None)
        err = [l for l in (r.stdout + r.stderr).splitlines() if "Error" in l] or (r.stdout + r.stderr).strip().splitlines() or ["?"]
        if line is None: raise SystemExit("reading the pose corrections failed: " + err[-1][:200])
        j = json.loads(line[12:]); cor = {int(k): (np.array(v[0]), np.array(v[1])) for k, v in j["cor"].items()}; ctr = np.array(j["ctr"])
    rows = []
    for k in sorted(cor):
        Rp, tp = cor[k]; ang = float(np.degrees(np.arccos(np.clip((np.trace(Rp) - 1) / 2, -1, 1))))
        p = np.r_[ctr[:2], 80.0]; dmm = float(np.linalg.norm(Rp @ (p - ctr) + ctr + tp - p))
        rows.append(dict(station=k, deg=round(ang, 2), mm=round(dmm, 2), moved=bool(ang > deg_lim or dmm > mm_lim)))
    return rows

# At 60 the rough shape of a glossy black battery ended at 35 of 85 mm and a black socket adapter's at 28 of 60; at 90 both have
# their full height. The surface stays poor where nothing tells the object from the chassis: a matte, light coating is the real fix.
DARK_T = "90"

def is_dark(root):
    """why the object counts as dark, or None: the rough shape is black, or it ends far below the measured height"""
    import trimesh
    m = trimesh.load(os.path.join(root, "carve", "hull.ply"), process=False); z = m.vertices[:, 2]; c = np.asarray(m.visual.vertex_colors)[:, :3].max(1)
    plan = os.path.join(root, "plan.json"); lo = ((json.load(open(plan)) if os.path.exists(plan) else {}).get("obj_h_measured") or {}).get("lo")
    side = c[z > 5] if (z > 5).any() else c   # not the rim at the disc, coloured by its pattern
    if np.median(side) < 100: return f"its surface is black (brightness {np.median(side):.0f} of 255)"
    if lo and z.max() < 0.8 * lo: return f"the rough shape ends at {z.max():.0f} mm, the object is {lo:.0f} mm tall"

def main():
    a = sys.argv; root = os.path.abspath(a[1]); detail = arg(a, "--detail", "standard")
    if detail not in DETAIL: raise SystemExit(f"--detail: one of {', '.join(DETAIL)}")
    cfg = dict(DETAIL[detail]); cfg.update({k: arg(a, "--" + k, cfg[k]) for k in cfg if "--" + k in a})
    passes = int(cfg["passes"]); mm_lim, deg_lim = arg(a, "--moved-mm", 1.5), arg(a, "--moved-deg", 1.0)
    env = dict(os.environ); env["U1_CAMERA"] = u1paths.cam_file(root)   # 2026-11-30: the camera the scan was captured with
    env.setdefault("U1_TT_LIGHT", "1"); env["U1_POSE_FROM"] = "200"; env["PYTHONUNBUFFERED"] = "1"
    # 2026-11-20 plush flaps (TURNTABLE.md "Plush flaps"): dark-on-dark pixels (both photos max channel < 60) are unknown,
    # not background, in the carve and the NeuS labels (owl wing tips in front of the black chassis); neutral shadow on
    # the untextured back wall is not "object" for NeuS (purple flaps). Cup 0.86 mm (0.84 before, within spread).
    dark = arg(a, "--dark", "auto")
    if dark not in ("auto", "on", "off"): raise SystemExit("--dark: auto, on or off")
    env.setdefault("U1_DARK_T", DARK_T if dark == "on" else "60"); env.setdefault("U1_SHADE_UNSURE", "1")
    t0 = time.time(); times = {}; summary = dict(root=root, detail=detail, config=cfg, passes=[], times_s=times)
    def timed(name, cmd):
        t = time.time(); run(cmd, env); times[name] = round(time.time() - t, 1)
    print(f"## detail {detail}: " + json.dumps(cfg), flush=True)
    if not os.path.exists(os.path.join(root, "merged.npz")):   # station layout + backgrounds (tt_build.py), once per scan
        plan = json.load(open(os.path.join(root, "plan.json"))) if os.path.exists(os.path.join(root, "plan.json")) else {}
        h_obj = arg(a, "--h-obj", float(plan.get("obj_h", 0)) or 0.0)
        if h_obj <= 0: raise SystemExit("object height unknown: pass --h-obj (mm) for the station build")
        bld = [PY, "-u", os.path.join(HERE, "..", "hardware", "turntable", "tt_build.py"), root, "--r-obj", str(arg(a, "--r-obj", 75.0)), "--h-obj", str(h_obj)]
        if not os.path.isdir(os.path.join(root, "ref")):
            lib = pick_library(plan, u1paths.cam_file(root))
            if lib is None:
                raise SystemExit(f"no reference pass, and no library covers the scan heights {plan.get('z')}: run a reference pass with the disc EMPTY")
            ok = [lib]
            bld += ["--refs", ok[0]]; print(f"## backgrounds from the library {os.path.basename(ok[0])} (no reference pass)", flush=True)
        print("## step: build stations", flush=True); timed("build", bld)
    else: restore_unbaked(root)
    if "--build-only" in a: print("## station build done", flush=True); return
    carve = [PY, "-u", "carve_multi.py", root, "--stride", "1", "--voxel", str(cfg["voxel"])]
    if not ("--skip-carve" in a and os.path.exists(os.path.join(root, "carve", "hull_voxels.npz"))):
        print("## step: carve", flush=True); timed("carve", carve)
    why = is_dark(root) if dark == "auto" and env["U1_DARK_T"] == "60" else None
    if why:
        env["U1_DARK_T"] = DARK_T; print(f"## dark object: {why}", flush=True)
        if "--skip-carve" not in a: print("## step: carve again for a dark object", flush=True); timed("carve_dark", carve)
    summary["dark"] = why or dark
    od = None; recon = lambda od_, steps, extra=(), iters=None: [PY, "-u", "surface_recon.py", root, "--fast", "--out", od_, "--steps", steps,
                                                    "--budget", str(cfg["budget"]), "--iters", str(int(iters or cfg["iters"])), "--res", str(cfg["res"]), *extra]
    for p in range(1, passes + 1):
        od = f"neus_p{p}"; print(f"## step: reconstruct pass {p}", flush=True)
        warm = p > 1 and cfg.get("warm2", 0) > 0
        rp = os.path.join(root, od, "report.json")
        if "--resume" in a and passes == 1 and os.path.exists(rp) and "heldout_psnr" in json.load(open(rp)): print("## already trained", flush=True)   # cloud_build.py
        else: timed(f"recon_p{p}", recon(od, "prep,train,eval", (["--reprep"] if p > 1 else []) + (["--init-from", f"neus_p{p - 1}"] if warm else []),
                                   iters=int(cfg["iters"] * cfg["warm2"]) if warm else None))
        rep = json.load(open(os.path.join(root, od, "report.json"))); rows = movement(root, od, mm_lim, deg_lim)
        moved = [r["station"] for r in rows if r["moved"]]
        summary["passes"].append(dict(out=od, heldout_psnr=rep.get("heldout_psnr"), stations=rows, moved=moved))
        print(f"## movement pass {p}: " + json.dumps(rows), flush=True)
        print(f"## result pass {p}: held-out PSNR {rep.get('heldout_psnr')}, moved stations {moved or 'none'}", flush=True)
        if not moved or p == passes: break
        print("## step: bake station corrections, re-carve", flush=True)
        t = time.time(); run([PY, "pose_bake.py", root, "--bake", od], env); run(carve, env); times[f"bake_recarve_p{p}"] = round(time.time() - t, 1)   # PY: pose_bake reads model.pt (torch; AMD on Windows: only in .venv_recon)
    print("## step: mesh", flush=True); timed("mesh", recon(od, "extract,texture,render"))
    print("## step: trim the disc", flush=True)
    timed("trim", [PY, "-u", "trim_base.py", root, "--zlow", "0", "--z", "-1", "--out", od])
    pj = os.path.join(root, "process.json"); mins = lambda: round((time.time() - t0) / 60, 1)
    summary.update(final=od, minutes=mins()); json.dump(summary, open(pj, "w"), indent=1)
    if "--no-repair" in a or os.environ.get("U1_NO_REPAIR") == "1": print(f"## done: {od} in {summary['minutes']} min ({detail}, not repaired)", flush=True); return
    print("## step: repair", flush=True); t = time.time()
    try: run([PY, "-u", "repair_mesh.py", root, "--src", od], env, steps=False)   # makes the repaired model "final"; PY: it renders with surface_recon (torch; AMD on Windows: only in .venv_recon)
    except SystemExit as e: print(f"## not repaired, the model stays as it is: {e}", flush=True)
    summary["final"] = json.load(open(pj))["final"]; times["repair"] = round(time.time() - t, 1); summary["minutes"] = mins()
    json.dump(summary, open(pj, "w"), indent=1)
    print(f"## done: {summary['final']} in {summary['minutes']} min ({detail})", flush=True)

if __name__ == "__main__":
    main()
