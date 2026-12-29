"""Object movement between stations of a turn scan (2026-11-17, plush: the toolhead rubbed the feet): detect it from the
reconstruction's per-station pose corrections and BAKE them into the station transforms, so the next carve +
reconstruction start from consistent poses (the trainer only frees its pose corrections after 2000 iterations; a
surface built on wrong poses first stays rough, and stations on wrong poses carve real parts out of the hull).

Trainer model (surface_recon.py): x_norm = R_pw ((x_s0 - ctr) / SC) + pt per pose group, so the corrected station
transform is  R' = R_pw R,  t' = R_pw (t - ctr) + ctr + SC pt   (x_s0 = R x_sk + t, to_s0_chain.json).
  bake:   python pose_bake.py <root> --bake neus_fast        (writes to_s0_chain.json, keeps a numbered backup)
  inject: python pose_bake.py <root> --inject "5:2,0,0,4,0,0;8:0,1.5,0,0,0,0"   test: perturb stations (yaw, tilt_x,
          tilt_y [deg] about the object centre at the base, dx, dy, dz [mm]); writes inject.json with the truth
  check:  python pose_bake.py <root> --check neus_fast      compare corrections with inject.json (residual)
Detection: a station whose correction exceeds the noise level (clown, no movement: <= 0.5 deg / 0.6 mm) moved."""
import os, sys, json, glob
import numpy as np
SC = 50.0

def Rz(a): a = np.radians(a); return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
def Rx(a): a = np.radians(a); return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
def Ry(a): a = np.radians(a); return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
def skew_exp(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3)
    k = w / th; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

def chain(sd): c = json.load(open(os.path.join(sd, "to_s0_chain.json"))); return np.array(c["R"]), np.array(c["t"])
def save_chain(sd, R, t, note):
    p = os.path.join(sd, "to_s0_chain.json"); i = 0
    while os.path.exists(os.path.join(sd, f"to_s0_chain.bak{i}.json")): i += 1
    os.replace(p, os.path.join(sd, f"to_s0_chain.bak{i}.json"))
    json.dump(dict(R=R.tolist(), t=t.tolist(), note=note), open(p, "w"), indent=1)

def corrections(root, od):
    import torch
    ck = torch.load(os.path.join(root, od, "model.pt"), map_location="cpu", weights_only=False)
    data = torch.load(os.path.join(root, od, "data.pt"), map_location="cpu", weights_only=False)
    ctr = np.asarray(data["ctr"], float); out = {}
    for i, kd in enumerate(data["pose_kind"]):
        if kd[0] == "station": out[int(kd[1])] = (skew_exp(ck["pw"][i].numpy().astype(float)), ck["pt"][i].numpy().astype(float) * SC)
    return out, ctr

def main():
    a = sys.argv; root = os.path.abspath(a[1])
    if "--corrections" in a:   # 2026-12-25: for process_scan.movement when its own Python has no torch (AMD on Windows:
        # torch only in .venv_recon). One JSON line: station -> [R, t], and ctr
        cor, ctr = corrections(root, a[a.index("--corrections") + 1])
        print("CORRECTIONS " + json.dumps(dict(cor={k: [R.tolist(), t.tolist()] for k, (R, t) in cor.items()}, ctr=ctr.tolist()))); return
    sds = {int(os.path.basename(d)[1:]): d for d in glob.glob(os.path.join(root, "s[0-9]*")) if os.path.exists(os.path.join(d, "to_s0_chain.json"))}
    if "--inject" in a:
        spec = a[a.index("--inject") + 1]; hv = np.load(os.path.join(root, "carve", "hull_voxels.npz")) if os.path.exists(os.path.join(root, "carve", "hull_voxels.npz")) else None
        piv = np.array(json.load(open(os.path.join(root, "inject_pivot.json")))) if os.path.exists(os.path.join(root, "inject_pivot.json")) else np.zeros(3)
        truth = {}
        for part in spec.split(";"):
            k, vals = part.split(":"); v = [float(x) for x in vals.split(",")]; k = int(k)
            Rm = Rz(v[0]) @ Rx(v[1]) @ Ry(v[2]); tm = piv - Rm @ piv + np.array(v[3:6])
            R, t = chain(sds[k]); save_chain(sds[k], Rm @ R, Rm @ t + tm, f"INJECTED {v}")   # station k now maps through the movement
            truth[k] = dict(v=v, R=Rm.tolist(), t=tm.tolist())
        json.dump(dict(pivot=piv.tolist(), truth=truth), open(os.path.join(root, "inject.json"), "w"), indent=1); print("injected", truth.keys())
        return
    if "--truth" in a:   # test: effective station maps (chain + latest corrections in <od>) vs the true chains of <truth root>
        troot = os.path.abspath(a[a.index("--truth") + 1]); od = a[a.index("--truth") + 2]
        cor, ctr = corrections(root, od) if od != "-" else ({}, None)
        for k in sorted(sds):
            R, t = chain(sds[k]); Rt, tt = chain(os.path.join(troot, f"s{k}"))
            if k in cor: Rp, tp = cor[k]; R, t = Rp @ R, Rp @ (t - ctr) + ctr + tp
            c = np.r_[json.load(open(os.path.join(troot, "s0", "pose.json")))["cx"], json.load(open(os.path.join(troot, "s0", "pose.json")))["cy"], 20.0]
            P = c + np.array([[dx, dy, dz] for dx in (-30, 30) for dy in (-30, 30) for dz in (-15, 20)], float)   # object-sized box in s0
            xk = (P - tt) @ Rt   # true station coords
            err = np.linalg.norm(xk @ R.T + t - P, axis=1)
            print(f"s{k}: error vs truth mean {err.mean():.2f} mm, max {err.max():.2f} mm over an object-sized box")
        return
    od = a[a.index("--bake") + 1] if "--bake" in a else a[a.index("--check") + 1]
    cor, ctr = corrections(root, od)
    print(f"{'station':8s} {'rot deg':>8s} {'shift mm':>9s}")
    for k in sorted(cor):
        Rp, tp = cor[k]; ang = np.degrees(np.arccos(np.clip((np.trace(Rp) - 1) / 2, -1, 1)))
        # displacement of a point 40 mm above the object centre (what the station's view sees moving)
        p = np.r_[ctr[:2], 40.0]; dp = np.linalg.norm(Rp @ (p - ctr) + ctr + tp - p)
        flag = "  MOVED" if ang > 0.5 or dp > 1.0 else ""
        print(f"s{k:<7d} {ang:8.2f} {dp:9.2f}{flag}")
    if "--check" in a:
        inj = json.load(open(os.path.join(root, "inject.json")))["truth"]
        for k, tr in inj.items():
            Rm, tm = np.array(tr["R"]), np.array(tr["t"]); Rp, tp = cor[int(k)]
            # corrected map: x -> Rp (Rm x + tm - ctr) + ctr + tp  should be identity
            Rc = Rp @ Rm; tc = Rp @ (tm - ctr) + ctr + tp; ang = np.degrees(np.arccos(np.clip((np.trace(Rc) - 1) / 2, -1, 1)))
            p = np.r_[ctr[:2], 40.0]; err = np.linalg.norm(Rc @ p + tc - p)
            print(f"s{k}: injected {tr['v']} -> residual {ang:.2f} deg, {err:.2f} mm at 40 mm above the centre")
    if "--bake" in a:
        for k, (Rp, tp) in cor.items():
            R, t = chain(sds[k]); save_chain(sds[k], Rp @ R, Rp @ (t - ctr) + ctr + tp, f"baked from {od}")
        print(f"baked {len(cor)} stations from {od}")

if __name__ == "__main__":
    main()
