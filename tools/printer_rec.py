"""Record the camera ON THE PRINTER and fetch frames afterwards (2026-11-16, user: "make the printer itself do a
recording locally, and then fetch that later"). The printer's capture socket gives 1080p MJPEG at ~30 fps (207 KB a
frame); over Wi-Fi the HTTP stream gave ~7 fps with a 0.5-5 s, varying lag and drops. printer_rec_remote.py runs on the
printer (SSH, root) and writes /userdata/scanrec/<name>.mjpg + .idx with Klipper-clock timestamps; this side starts and
stops it, maps PC time <-> printer clock (Moonraker eventtime) and fetches only the frames needed (by time window and
stride), so a 40 s push costs a few MB over Wi-Fi, not 250.
Credentials: env U1_SSH_USER / U1_SSH_PASS (default root / snapmaker, the paxx12 firmware's default).
usage: python printer_rec.py test [secs]     (record secs, fetch every 10th frame, print rates)
       python printer_rec.py clean           (delete all recordings on the printer)"""
import os, sys, time, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import u1io
RDIR = "/userdata/scanrec"

def _ssh(): return u1io.ssh()   # one connection per process, shared with the exposure control (2026-12-26)

def run(c, cmd, timeout=30):
    i, o, e = c.exec_command(cmd, timeout=timeout); out = o.read().decode(errors="replace"); err = e.read().decode(errors="replace")
    if o.channel.recv_exit_status() != 0: raise RuntimeError(f"printer: {cmd}: {err or out}")
    return out

def clock_offset(n=7):
    """printer clock (Klipper eventtime) - PC perf_counter, from the fastest of n Moonraker queries."""
    best = None
    for _ in range(n):
        t1 = u1io.now(); r = u1io.query("toolhead=position", timeout=5); t2 = u1io.now()
        if best is None or t2 - t1 < best[0]: best = (t2 - t1, float(r["eventtime"]) - 0.5 * (t1 + t2))
    return best[1]

class PrinterRec:
    """with PrinterRec('stroke04') as rec: ... ; rec.frames() -> (i, t_pc) ; rec.fetch(ids, out_dir)"""
    def __init__(self, name, max_s=1200.0):
        self.name = name; self.pre = f"{RDIR}/{name}"; self.max_s = max_s; self.c = None
    def start(self):
        self.c = _ssh(); run(self.c, f"mkdir -p {RDIR}; rm -f {self.pre}.*")
        sf = self.c.open_sftp(); sf.put(os.path.join(HERE, "printer_rec_remote.py"), f"{RDIR}/rec.py"); sf.close()
        run(self.c, f"nohup python3 {RDIR}/rec.py {self.pre} --max-s {self.max_s:.0f} > {self.pre}.log 2>&1 & echo $! > {self.pre}.pid")
        self.off = clock_offset()
        t0 = time.time()
        while time.time() - t0 < 10:  # wait for the first frames
            if int(run(self.c, f"wc -l < {self.pre}.idx 2>/dev/null || echo 0").strip() or 0) > 3: return self
            time.sleep(0.3)
        raise RuntimeError("printer recorder did not start: " + run(self.c, f"cat {self.pre}.log"))
    def stop(self):
        run(self.c, f"touch {self.pre}.stop; kill $(cat {self.pre}.pid) 2>/dev/null; true")
        t0 = time.time()
        while time.time() - t0 < 8 and "# end" not in run(self.c, f"tail -n 1 {self.pre}.idx"): time.sleep(0.3)
        self.off = 0.5 * (self.off + clock_offset())  # the two clocks drift by ppm: average of start and end
        return self.frames()
    def frames(self):
        """(n, 4) array: index, offset, size, t (PC perf_counter seconds)."""
        txt = run(self.c, f"grep -v '^#' {self.pre}.idx")
        A = np.array([[float(v) for v in l.split()] for l in txt.splitlines() if l.strip()]).reshape(-1, 4)
        A[:, 3] -= self.off; self.idx = A; return A
    def fetch(self, ids, out_dir, prefix="r"):
        """copy frames ids (rows of frames()) to out_dir/<prefix>NNNNNN.jpg; returns the file paths. Contiguous runs
        are read in one request each."""
        os.makedirs(out_dir, exist_ok=True); sf = self.c.open_sftp(); f = sf.open(f"{self.pre}.mjpg", "rb"); f.prefetch() if False else None
        out = []; ids = sorted(int(i) for i in ids); k = 0
        while k < len(ids):
            j = k
            while j + 1 < len(ids) and ids[j + 1] == ids[j] + 1 and ids[j + 1] - ids[k] < 40: j += 1
            o0 = int(self.idx[ids[k], 1]); o1 = int(self.idx[ids[j], 1] + self.idx[ids[j], 2])
            f.seek(o0); data = f.read(o1 - o0)
            for i in ids[k:j + 1]:
                a = int(self.idx[i, 1]) - o0; p = os.path.join(out_dir, f"{prefix}{i:06d}.jpg")
                open(p, "wb").write(data[a:a + int(self.idx[i, 2])]); out.append(p)
            k = j + 1
        f.close(); sf.close(); return out
    def fetch_crop(self, ids, crop, q=4):
        """frames ids cropped ON THE PRINTER (ffmpeg, crop = (x, y, w, h) in full-frame px, JPEG quality q): ~71 KB a
        frame instead of 207 (the Wi-Fi link gives ~1.3 MB/s). Returns full-size BGR images (black outside the crop) in
        the order of ids."""
        import cv2
        ids = [int(i) for i in ids]
        if not ids: return []
        x, y, w, h = (int(v) // 2 * 2 for v in crop)
        lst = "\n".join(f"{int(self.idx[i, 1])} {int(self.idx[i, 2])}" for i in ids)
        sf = self.c.open_sftp(); f = sf.open(f"{self.pre}.sel", "w"); f.write(lst); f.close(); sf.close()
        py = ("import sys;f=open(sys.argv[1],'rb');o=sys.stdout.buffer\n"
              "for l in open(sys.argv[2]):\n a,b=map(int,l.split());f.seek(a);o.write(f.read(b))")
        cmd = (f"python3 -c \"{py}\" {self.pre}.mjpg {self.pre}.sel | ffmpeg -hide_banner -loglevel error -f mjpeg -i - "
               f"-vf crop={w}:{h}:{x}:{y} -vsync 0 -q:v {q} -f mjpeg -")
        ch = self.c.get_transport().open_session(); ch.exec_command(cmd); buf = bytearray()
        while True:
            d = ch.recv(1 << 20)
            if not d: break
            buf += d
        out = []; p = 0; b = bytes(buf)
        while True:
            a = b.find(b"\xff\xd8", p)
            if a < 0: break
            e = b.find(b"\xff\xd9", a + 2)
            if e < 0: break
            im = cv2.imdecode(np.frombuffer(b[a:e + 2], np.uint8), cv2.IMREAD_COLOR); p = e + 2
            full = np.zeros((1080, 1920, 3), np.uint8); full[y:y + im.shape[0], x:x + im.shape[1]] = im; out.append(full)
        if len(out) != len(ids): raise RuntimeError(f"fetch_crop: {len(out)} frames for {len(ids)} ids")
        return out
    def window(self, t_from, t_to, stride=1):
        """frame ids with PC time in [t_from, t_to], every stride-th."""
        sel = np.flatnonzero((self.idx[:, 3] >= t_from) & (self.idx[:, 3] <= t_to)); return sel[::stride]
    def delete(self): run(self.c, f"rm -f {self.pre}.*")
    def close(self): self.c = None  # the shared connection stays open
    def __enter__(self): return self.start()
    def __exit__(self, *e):
        try: self.stop()
        except Exception as ex: print("printer recorder stop failed:", ex, flush=True)
        return False

def main():
    a = sys.argv
    if len(a) > 1 and a[1] == "clean":
        c = _ssh(); print(run(c, f"rm -rf {RDIR}/*; df -h /userdata | tail -1")); return
    if len(a) > 1 and a[1] == "test":
        secs = float(a[2]) if len(a) > 2 else 5.0
        rec = PrinterRec("test").start(); time.sleep(secs); A = rec.stop()
        dt = np.diff(A[:, 3]); print(f"{len(A)} frames in {A[-1, 3] - A[0, 3]:.1f} s = {len(A) / (A[-1, 3] - A[0, 3]):.1f} fps, "
                                     f"gap median {np.median(dt) * 1000:.0f} ms, max {dt.max() * 1000:.0f} ms, {A[:, 2].mean() / 1e3:.0f} KB/frame")
        print(f"first frame {A[0, 3] - u1io.now():+.2f} s, last {A[-1, 3] - u1io.now():+.2f} s relative to now (PC clock)")
        t = time.time(); out = rec.fetch(rec.window(-1e9, 1e9, 10), os.path.join(HERE, "..", "data", "rec_test")); dt = time.time() - t
        mb = sum(os.path.getsize(p) for p in out) / 1e6; print(f"fetched {len(out)} frames, {mb:.1f} MB in {dt:.1f} s = {mb / dt:.1f} MB/s")
        rec.delete(); rec.close(); return
    print(__doc__)

if __name__ == "__main__":
    main()
