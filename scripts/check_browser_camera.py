"""Check which cameras a browser (Chrome/Edge) can see - i.e. what WhatsApp Web sees.

WhatsApp Web and Google Meet use the browser's own camera list. This script
serves a small page on ``http://127.0.0.1`` (a secure context, exactly like a
real site), lists every camera the browser reports and previews the one you
pick. If **OBS Virtual Camera** shows up here, WhatsApp Web will list it too.

    python scripts/check_browser_camera.py
    python scripts/check_browser_camera.py --port 9000 --no-open
"""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SnapVanish - browser camera check</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root {
    --bg: #0d0b14;
    --panel: #171423;
    --line: #2b2440;
    --gold: #ffc83d;
    --text: #ece9f5;
    --muted: #9c96b3;
    --good: #4ade80;
    --warn: #fbbf24;
    --bad: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    min-height: 100vh;
    background: radial-gradient(1100px 620px at 12% -10%, #241b3d 0%, var(--bg) 62%);
    color: var(--text);
    font: 15px/1.55 "Segoe UI", system-ui, sans-serif;
    padding: 28px 22px 48px;
  }
  .wrap { max-width: 900px; margin: 0 auto; }
  h1 { font-size: 26px; margin: 0 0 4px; letter-spacing: .2px; }
  h1 span { color: var(--gold); }
  .sub { color: var(--muted); margin: 0 0 22px; font-size: 14px; }
  .grid { display: grid; grid-template-columns: minmax(0, 1.08fr) minmax(0, 1fr); gap: 18px; }
  @media (max-width: 1000px) { .grid { grid-template-columns: 1fr; } }
  .card {
    min-width: 0;
    background: linear-gradient(180deg, rgba(255,255,255,.045), rgba(255,255,255,.015));
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 16px 18px;
  }
  .card h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .12em; color: var(--muted); margin: 0 0 12px; font-weight: 600; }
  .verdict { border-radius: 14px; padding: 14px 16px; margin-bottom: 18px; border: 1px solid var(--line); background: var(--panel); }
  .verdict strong { display: block; font-size: 15px; margin-bottom: 3px; }
  .verdict small { color: var(--muted); }
  .verdict.good { border-color: rgba(74,222,128,.45); background: rgba(74,222,128,.09); }
  .verdict.good strong { color: var(--good); }
  .verdict.warn { border-color: rgba(251,191,36,.45); background: rgba(251,191,36,.09); }
  .verdict.warn strong { color: var(--warn); }
  .verdict.bad { border-color: rgba(248,113,113,.45); background: rgba(248,113,113,.09); }
  .verdict.bad strong { color: var(--bad); }
  button {
    font: inherit; font-weight: 600; color: #1a1408;
    background: linear-gradient(180deg, #ffd25e, var(--gold));
    border: 0; border-radius: 9px; padding: 9px 15px; cursor: pointer;
  }
  button:hover { filter: brightness(1.06); }
  button.ghost { background: transparent; color: var(--text); border: 1px solid var(--line); font-weight: 500; }
  button:disabled { opacity: .5; cursor: default; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  ol { margin: 12px 0 0; padding-left: 22px; }
  li { margin: 7px 0; }
  code { background: rgba(255,255,255,.07); padding: 1px 6px; border-radius: 5px; font-size: 13px; }
  #devices { list-style: none; margin: 12px 0 0; padding: 0; }
  #devices li {
    display: flex; gap: 10px; align-items: baseline;
    padding: 9px 11px; border: 1px solid var(--line); border-radius: 9px; margin-bottom: 8px;
    background: rgba(255,255,255,.02); cursor: pointer;
  }
  #devices li:hover { border-color: #4a3f6b; }
  #devices li.sel { border-color: var(--gold); background: rgba(255,200,61,.08); }
  #devices .idx { color: var(--muted); font-variant-numeric: tabular-nums; min-width: 22px; }
  #devices .name { flex: 1; overflow-wrap: anywhere; }
  #devices .tag { font-size: 11px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: var(--good); }
  .empty { color: var(--muted); font-size: 14px; }
  video { display: block; width: 100%; max-width: 100%; border-radius: 11px; background: #05040a; aspect-ratio: 16 / 9; object-fit: cover; border: 1px solid var(--line); }
  .hint { color: var(--muted); font-size: 13px; margin-top: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Snap<span>Vanish</span> &middot; browser camera check</h1>
  <p class="sub">Shows every camera this browser can see &mdash; the same list WhatsApp Web and Google Meet use.</p>

  <div id="verdict" class="verdict"><strong>Not checked yet</strong><small>Click the button below and allow camera access.</small></div>

  <div class="grid">
    <div class="card">
      <h2>Cameras the browser reports</h2>
      <div class="row">
        <button id="scan">Scan cameras</button>
        <button id="stop" class="ghost" disabled>Stop preview</button>
      </div>
      <ul id="devices"><li class="empty">No scan yet.</li></ul>
      <p class="hint">Click a camera in the list to preview it.</p>
    </div>

    <div class="card">
      <h2>Preview</h2>
      <video id="preview" autoplay playsinline muted></video>
      <p class="hint" id="previewNote">Nothing playing.</p>
    </div>
  </div>

  <div class="card" style="margin-top:18px">
    <h2>If OBS Virtual Camera is in the list</h2>
    <ol>
      <li>Keep SnapVanish running (it must own the real webcam).</li>
      <li>In WhatsApp Web: gear icon in a call, or <code>Settings &rarr; Calls</code> &rarr; camera &rarr; <b>OBS Virtual Camera</b>.</li>
      <li>Snap your fingers &mdash; everyone sees you dissolve into the empty room.</li>
    </ol>
    <p class="hint">If it is <em>not</em> in the list: install OBS Studio once, then fully close and reopen the browser
      (a newly installed camera is not picked up by a running tab). Chrome and Edge are the safest choices for WhatsApp Web.</p>
  </div>
</div>

<script>
const verdict = document.getElementById("verdict");
const listEl = document.getElementById("devices");
const video = document.getElementById("preview");
const note = document.getElementById("previewNote");
const stopBtn = document.getElementById("stop");
let stream = null;

function setVerdict(kind, title, text) {
  verdict.className = "verdict " + kind;
  verdict.innerHTML = "<strong></strong><small></small>";
  verdict.querySelector("strong").textContent = title;
  verdict.querySelector("small").textContent = text;
}

// Only real virtual-camera drivers. Phone webcams often report names like
// "Pixel 9 (Windows Virtual Camera)" which are physical cameras in disguise.
function isVirtual(label) {
  return /obs\\s*virtual|snap\\s*vanish|unity\\s*capture|unitycapture/i.test(label || "");
}

async function stopPreview() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  video.srcObject = null;
  note.textContent = "Nothing playing.";
  stopBtn.disabled = true;
}

async function preview(deviceId, label) {
  await stopPreview();
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { deviceId: { exact: deviceId } }, audio: false
    });
    video.srcObject = stream;
    note.textContent = "Previewing: " + (label || deviceId);
    stopBtn.disabled = false;
  } catch (err) {
    note.textContent = "Could not open that camera: " + err.message;
  }
}

function render(devices) {
  listEl.innerHTML = "";
  const cams = devices.filter(d => d.kind === "videoinput");
  if (!cams.length) {
    listEl.innerHTML = '<li class="empty">No cameras reported. Allow camera access and scan again.</li>';
    return;
  }
  cams.forEach((cam, i) => {
    const li = document.createElement("li");
    const label = cam.label || ("Camera " + i + " (name hidden - allow access to see it)");
    li.innerHTML = '<span class="idx"></span><span class="name"></span><span class="tag"></span>';
    li.querySelector(".idx").textContent = i;
    li.querySelector(".name").textContent = label;
    if (isVirtual(cam.label)) li.querySelector(".tag").textContent = "virtual";
    li.addEventListener("click", () => {
      [...listEl.children].forEach(c => c.classList.remove("sel"));
      li.classList.add("sel");
      preview(cam.deviceId, label);
    });
    listEl.appendChild(li);
  });
}

async function scan() {
  const btn = document.getElementById("scan");
  btn.disabled = true;
  btn.textContent = "Scanning...";
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setVerdict("bad", "This browser cannot use cameras", "Open this page in Chrome or Edge over http://127.0.0.1.");
      return;
    }
    // A quick grab unlocks device labels; the stream is released immediately.
    try {
      const probe = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      probe.getTracks().forEach(t => t.stop());
    } catch (err) {
      if (err.name === "NotAllowedError") {
        setVerdict("bad", "Camera access blocked", "Allow the camera for this page (icon in the address bar), then scan again.");
        return;
      }
      // NotFoundError / NotReadableError: still list what we can.
    }
    const devices = await navigator.mediaDevices.enumerateDevices();
    render(devices);
    const cams = devices.filter(d => d.kind === "videoinput");
    const virtual = cams.filter(d => isVirtual(d.label));
    const preferred = virtual.find(d => /obs/i.test(d.label)) || virtual[0];
    if (preferred) {
      setVerdict("good", "Virtual camera visible: " + preferred.label,
        "This browser will offer it in WhatsApp Web and Google Meet. Previewing it on the right.");
      [...listEl.children].forEach((li, i) => {
        if (cams[i] === preferred) li.classList.add("sel");
      });
      preview(preferred.deviceId, preferred.label);
    } else if (cams.length) {
      setVerdict("warn", "Only " + cams.length + " physical camera(s) found",
        "No OBS Virtual Camera yet. Install OBS Studio once, then close and reopen the browser.");
    } else {
      setVerdict("warn", "No cameras reported",
        "Check Windows Settings > Privacy > Camera, then scan again.");
    }
  } catch (err) {
    setVerdict("bad", "Scan failed", err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Scan cameras";
  }
}

document.getElementById("scan").addEventListener("click", scan);
stopBtn.addEventListener("click", stopPreview);
navigator.mediaDevices && navigator.mediaDevices.addEventListener
  ? navigator.mediaDevices.addEventListener("devicechange", scan)
  : null;
scan();
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    server_version = "SnapVanishCameraCheck"

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path in ("/", "/index.html"):
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/health":
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, fmt: str, *args) -> None:  # silence request spam
        pass


def _free_port(preferred: int, attempts: int = 12) -> int:
    for offset in range(attempts):
        port = preferred + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise OSError(f"No free port in {preferred}-{preferred + attempts - 1}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="List the cameras a browser can see (what WhatsApp Web / Meet use)."
    )
    parser.add_argument("--port", type=int, default=8765, help="first port to try (default: 8765)")
    parser.add_argument("--no-open", action="store_true", help="do not open the browser automatically")
    args = parser.parse_args(argv)

    try:
        port = _free_port(args.port)
    except OSError as exc:
        print(f"Could not bind a local port: {exc}", file=sys.stderr)
        return 1

    url = f"http://127.0.0.1:{port}/"
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=server.serve_forever, name="snapvanish-browser-check", daemon=True)
    thread.start()

    print("SnapVanish browser camera check")
    print(f"  Open: {url}")
    print("  Allow camera access when the browser asks, then read the green/amber banner.")
    print("  If 'OBS Virtual Camera' is listed, WhatsApp Web will list it too.")
    print("  Press Ctrl+C here to stop.\n")

    if not args.no_open:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        thread.join()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
