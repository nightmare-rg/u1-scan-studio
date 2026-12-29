"""U1 Scan Studio desktop window: starts the backend (server.py) on 127.0.0.1 and opens it in a native window
(pywebview: Edge WebView2 on Windows, Qt WebEngine on Linux). --browser opens the default browser instead.
usage: python app/desktop.py [--port 8765] [--browser]   (no --port: 8765, or the next free port)"""
import os, sys, threading, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools")); import u1paths   # 2026-11-23: logs with the user's data
if sys.stdout is None or sys.stderr is None:   # started with pythonw (the launcher): no console
    os.makedirs(u1paths.LOGS, exist_ok=True)
    sys.stdout = sys.stderr = open(os.path.join(u1paths.LOGS, "desktop.log"), "a", buffering=1, encoding="utf-8")

ICON = os.path.join(HERE, "icon.ico" if os.name == "nt" else "icon.png")   # tools/make_icon.py

def our_server(port, timeout=2):
    """a U1 Scan Studio server on this port (any version from 1.0: /api/printer reports data_dir), and its data folder"""
    import json
    try: d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/printer", timeout=timeout))
    except Exception: return None
    return d.get("data_dir") if isinstance(d, dict) and "data_dir" in d else None

def pick_port(port, n=50):
    """(port, already running): the first port from `port` that is free, or that a U1 Scan Studio with the same data
    folder already serves (a second start opens its window on that one, never a second server on the same printer and
    scans). 2026-12-23 (user's PC: a Docker container held 127.0.0.1:8765; the server could not bind, and the window
    showed that container's {"detail": "Not Found"} page; the same port fix is in GitHub PR #3)."""
    import socket
    for p in range(port, port + n):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # no SO_REUSEADDR: on Windows it would let us bind over a listening socket. Docker Desktop publishes on
            # 127.0.0.1, so binding there is the test that matters.
            s.bind(("127.0.0.1", p)); return p, False
        except OSError: pass
        finally: s.close()
        d = our_server(p)
        if d is not None and os.path.normcase(os.path.abspath(d)) == os.path.normcase(os.path.abspath(u1paths.DATA)): return p, True
        print(f"port {p} is used by another program: trying {p + 1}", flush=True)
    raise SystemExit(f"no free port in {port}-{port + n - 1}")

def main():
    if sys.platform == "win32":   # own taskbar entry with the app icon, not grouped under python
        try: import ctypes; ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("U1ScanStudio.App")
        except Exception: pass
    a = sys.argv; port, running = (int(a[a.index("--port") + 1]), False) if "--port" in a else pick_port(8765)
    url = f"http://127.0.0.1:{port}/"
    if running:   # this U1 Scan Studio is already running: a window on it (as before), no second server
        print(f"U1 Scan Studio is already running at {url}: opening a window on it", flush=True)
        srv = th = None
    else:
        import uvicorn, server   # only here: the server module starts its printer and GPU checks when imported
        cfg = uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="warning")
        srv = uvicorn.Server(cfg); th = threading.Thread(target=srv.run, daemon=True); th.start()
        t0 = time.time()
        while not srv.started and th.is_alive() and time.time() - t0 < 30: time.sleep(0.05)
        if not srv.started:   # never open the window on whatever else answers there
            msg = f"U1 Scan Studio could not start its server on port {port} (another program may have taken it). See desktop.log."
            print(msg, flush=True)
            if "--browser" not in a:
                try: import ctypes; ctypes.windll.user32.MessageBoxW(None, msg, "U1 Scan Studio", 0x10)
                except Exception: pass
            raise SystemExit(1)
        if port != 8765: print(f"port 8765 is taken by another program: U1 Scan Studio runs at {url}", flush=True)
    if "--browser" in a:
        import webbrowser; webbrowser.open(url); print("U1 Scan Studio at", url, "(Ctrl+C to quit)")
        try:
            while th is not None and th.is_alive(): time.sleep(0.5)
        except KeyboardInterrupt: pass
    else:
        if sys.platform.startswith("linux") and not os.environ.get("QT_QPA_PLATFORM") and os.environ.get("DISPLAY"):
            # 2026-11-24 (user's Fedora 44 test): on Wayland + the NVIDIA driver, Qt WebEngine's window stays black
            # ("Compositor returned null texture"); through XWayland it draws. QT_QPA_PLATFORM=wayland to override.
            os.environ["QT_QPA_PLATFORM"] = "xcb"
        import webview
        # 2026-11-22 user: "those download buttons dont do much ... it doesnt open a save as page at all": pywebview
        # cancels downloads unless ALLOW_DOWNLOADS (then WebView2 asks where to save with a Save As dialog)
        webview.settings["ALLOW_DOWNLOADS"] = True
        # 2026-12-27 (GitHub issue #4: "it don't seem possible to mark and copy from [the logs]"): pywebview turns text
        # selection off unless text_select
        win = webview.create_window("U1 Scan Studio", url, width=1600, height=960, min_size=(1100, 700), background_color="#13110f", text_select=True)
        def closing():
            if srv is None: return True   # a window on another running instance: its jobs are not ours
            running = [j for j in server.JOBS.values() if j.running()]
            if not running: return True
            return win.create_confirmation_dialog("Jobs still running",
                f"{len(running)} job(s) still running ({', '.join(j.kind for j in running)}). They keep running without the "
                "window (logs go to the scan folder). Close the window?")
        win.events.closing += closing
        # Linux: Qt (pip-installed PyQt6 + WebEngine, packaging/requirements.txt); GTK would need system Python bindings
        webview.start(icon=ICON if os.path.isfile(ICON) else None, **({"gui": "qt"} if sys.platform.startswith("linux") else {}))
    if srv is None: return
    running = [j for j in server.JOBS.values() if j.running()]
    if running: print("note: jobs still running in the background:", [j.id for j in running])
    srv.should_exit = True

if __name__ == "__main__":
    main()
