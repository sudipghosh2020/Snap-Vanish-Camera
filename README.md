# Snap Vanish Camera

**Snap your fingers and vanish from your webcam.**

SnapVanish is a real-time camera filter for Windows. It watches your webcam and
listens to your microphone; when you snap your fingers, you dissolve into golden
dust and disappear, leaving behind the empty room (or a backdrop of your choice).
Snap again and you are back. Feed the result into WhatsApp, Zoom, Google Meet,
Microsoft Teams or any other video-call app through **OBS Virtual Camera**.

No cloud, no accounts, no video uploads: everything runs locally on your PC.

```
 visible  ── snap! ──▶  golden-dust dissolve  ──▶  empty room / backdrop
    ▲                                                        │
    └────────────────────── snap! ◀──────────────────────────┘
```

> It is a camera effect (the call receives the processed video), not true
> invisibility: you stay in the room and on the camera, the other participants
> simply see the empty room instead of you.

![Built-in backdrop styles: Aurora, Midnight and Sunset](assets/backdrops.jpg)

---

## Features
- easy to use
- **Finger-snap detection** from live microphone audio — no keyboard needed.
  Also toggles manually with `SPACE` (and works with `--no-mic`).
- **Clean plate ("empty room") vanish** — press `C` and step out of frame once;
  SnapVanish records your empty room. When you vanish, only *you* are replaced
  by the empty room; the live room around you keeps moving and is colour-matched
  to the current lighting.
- **Built-in backdrops** — Aurora, Midnight, Sunset, blurred room, black, or
  any custom image of your own — as stylish fallbacks before a clean plate
  exists, or whenever you want a full-scene vanish.
- **Golden-dust dissolve** — a particle-and-glow transition instead of a hard
  cut, so the vanish looks like magic.
- **Person segmentation** with MediaPipe's selfie segmenter (runs on CPU).
- **OBS Virtual Camera output** so the processed feed appears as a webcam in
  any video-call app. The virtual-camera feed is never mirrored and has no
  overlays.
- **Live preview** with a mirror view, status HUD and quick keys.
- **Recorder** (`--record`) to save the processed video (unmirrored, HUD-free).
- **Graceful fallback** — if OBS Virtual Camera is not installed or no
  microphone is available, SnapVanish still runs as a preview + recorder and
  tells you what is missing.

---

## Quick start (Windows)

Requirements: Windows 10/11, Python 3.9 or newer, a webcam and a microphone.
Python 3.11–3.13 is recommended and 3.11 is what SnapVanish was developed and
tested with; very new releases (such as 3.15) may not yet have builds of every
dependency, so pick an older Python if package installation fails.

The setup and run scripts use an existing `.venv` first, then the `python` on
your PATH, then the Windows `py` launcher.

### 1. Install dependencies

Double-click **`setup.bat`** (or in PowerShell run `.\setup.ps1`).

It creates a virtual environment in `.venv`, installs the packages from
`requirements.txt`, and downloads the ~250 KB segmentation model into
`models\selfie_segmenter.tflite`.

- `setup.bat --system` / `.\setup.ps1 -System` installs into your existing
  Python instead of creating `.venv`.
- If PowerShell refuses to run the `.ps1` script, use
  `powershell -ExecutionPolicy Bypass -File .\setup.ps1`.

Manual alternative:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\download_model.py
```

### 2. Start SnapVanish

Double-click **`run.bat`** (or run `.\run.ps1`), or from a terminal:

```powershell
python -m snapvanish
```

The preview window opens, the first time with a help card that fades after a
few seconds (`H` toggles it).

### 3. Teach it your empty room

1. Press **`C`**, then step out of the camera's view. A short on-screen
   countdown (about 1.6 s) gives you time to get out before sampling starts.
2. Stay out of frame for a moment while SnapVanish samples and saves your empty
   room (`data\cleanplate.png`). A toast confirms *"Clean plate saved"* and the
   scene switches to *Clean plate*.
3. Step back into view.

### 4. Vanish

Snap your fingers — or press `SPACE` — and you dissolve into the empty room.
Snap again to reappear.

> If a toast in the preview says **OBS Virtual Camera not found**, see the next
> section. Without it, SnapVanish still works as a preview, but video-call apps
> cannot see its output yet.

---

## Using SnapVanish as your camera in WhatsApp, Zoom, Meet or Teams

SnapVanish outputs its video to **OBS Virtual Camera**, which every major call
app lists as an ordinary webcam. Only OBS's virtual-camera *driver* is needed;
the OBS Studio app itself does not have to stay open.

### One-time setup: install OBS Studio

Pick one:

- **Setup helper:** run
  `powershell -ExecutionPolicy Bypass -File scripts\setup_virtual_camera.ps1`.
  It first checks whether the virtual camera already works, and otherwise
  installs OBS Studio with `winget`. Accept the Windows UAC prompt if shown
  (`-CheckOnly` only checks; `-Force` reinstalls).
- **Manually with winget:**
  `winget install --id OBSProject.OBSStudio -e --version 31.1.2`
- **Download:** the [OBS Studio 31.1.2 release](https://github.com/obsproject/obs-studio/releases/tag/31.1.2)
  and install with the default options (keep the *Virtual Camera* component
  enabled).

> **Why 31.1.2?** In testing on Windows 11, OBS Studio **33.0.3**'s virtual
> camera installed and was listed by apps, but Chrome and OpenCV could not
> start it (*"Could not start video source"*). OBS Studio **31.1.2** was
> verified end-to-end: SnapVanish → OBS Virtual Camera → Chrome/WhatsApp Web.
> If you already have another OBS version, reinstall with `-Force` (or run the
> winget command above) to switch to 31.1.2. Newer releases may work too —
> run `python scripts\check_virtual_camera.py` to check yours.

If the camera still does not show up afterwards, reboot Windows once. The OBS
Studio app itself does not need to be launched — only its virtual-camera driver
is used.

### Check that the virtual camera works

Close SnapVanish, then run:

```powershell
python scripts\check_virtual_camera.py --duration 15
```

The script feeds a moving "SNAPVANISH — VIRTUAL CAMERA TEST" card into the
virtual camera for 15 seconds. Open your camera settings in WhatsApp / Zoom /
Meet / Teams during that time and pick **OBS Virtual Camera**:

- you see the gold test card → you are ready;
- the script reports *Virtual camera unavailable* → follow its printed hints
  (usually OBS is not installed yet, or a reboot is pending).

**WhatsApp Web / browser callers.** Browsers only list virtual cameras through
the same browser camera API that WhatsApp Web and Google Meet use. To see
exactly what your browser sees, run:

```powershell
python scripts\check_browser_camera.py
```

It opens a local page (`http://127.0.0.1:8765/`) that lists every camera the
browser reports and previews the one you click. If **OBS Virtual Camera** is
listed there and shows the preview, WhatsApp Web will list it too (Chrome and
Edge are the most reliable browsers for this). Start SnapVanish (or
`python scripts\check_virtual_camera.py`) *before* clicking **OBS Virtual
Camera** in that page: the device only opens while something is feeding it, and
the page shows a helpful reminder if you forget. This exact flow — SnapVanish
running, Chrome opening **OBS Virtual Camera**, live SnapVanish video in the
preview — is verified working with OBS Studio 31.1.2. If it is not listed,
close the browser completely, make sure OBS finished installing (reboot once if
you installed it just now) and scan again.

### In your video call

1. Start SnapVanish (`run.bat`). The status line should say
   `V-Cam : LIVE -> OBS Virtual Camera ...`, and the preview's `CAM` chip shows
   the live virtual-camera device instead of **Preview only**.
2. Keep SnapVanish running (it can be minimised).
3. In the call app's audio/video settings, choose **OBS Virtual Camera** as the
   camera. You can pick any microphone there as usual — SnapVanish only reads
   the mic locally for snap detection.
4. Snap your fingers: call participants see you turn to dust and the empty room
   remain; snap again to come back.

App notes:

- **WhatsApp:** use WhatsApp Web in **Chrome or Edge** (recommended — verified
  with Chrome's camera stack) or WhatsApp Desktop. In WhatsApp Web open
  *Settings → Calls* (or the camera icon in a call's video settings) and select
  **OBS Virtual Camera**. WhatsApp Web uses the browser's camera list, so run
  `python scripts\check_browser_camera.py` if it is missing: if the page lists
  *OBS Virtual Camera* and previews SnapVanish, WhatsApp Web will too. If it is
  not listed, close WhatsApp/the browser completely and reopen it after the OBS
  driver is installed — a running browser tab does not pick up a newly
  installed camera. If WhatsApp Web lists *OBS Virtual Camera* but the preview
  stays black or says it cannot start the camera, you are probably on an OBS
  version other than 31.1.2 — see *Why 31.1.2?* above.
- **Zoom:** *Settings → Video → Camera → OBS Virtual Camera*.
- **Google Meet:** in the browser, allow camera access and pick
  *OBS Virtual Camera* in the camera menu before joining.
- **Microsoft Teams:** *Settings → Devices → Camera → OBS Virtual Camera*.
- **Discord / others:** choose *OBS Virtual Camera* wherever the camera is
  selected.

Only one application can open a physical webcam at a time, so SnapVanish must
be the one holding your real camera. The preview window may be minimised while
you are in a call: the virtual-camera feed never contains the HUD overlays or
the preview's mirror flip, so nothing from the preview leaks into the call.
(The `H` key only shows/hides the help card in the preview.)

### No OBS yet?

Without the OBS Virtual Camera driver, SnapVanish starts in **PREVIEW ONLY**
mode: the preview and `--record` still work, and the HUD reminds you what is
missing. Install OBS as described above and restart SnapVanish to go live.

---

## Getting the best "empty room" vanish

The clean plate is what makes the illusion convincing.

1. Make sure the camera and lighting are set up the way they will be during the
   call. Auto-exposure adjusts for a few seconds when you step away, so give
   the camera a moment to settle.
2. Press `C`, then **leave the frame completely** (head, shoulders, hands).
   The preview dims and shows a countdown ("Step out of frame - capturing in
   2..."), so you have about a second and a half to get out whether you press
   `C` first and then move, or press it while already out of view.
3. Keep still until the toast confirms the capture (14 frames are sampled and
   reduced to a noise-free median). The plate is saved to `data\cleanplate.png`
   and the *Clean plate* scene is selected automatically. It is reused on the
   next launch.
4. Step back in and snap.

How it works at vanish time:

- In **Clean plate** mode only the person's silhouette is replaced — by the
  empty-room plate — while the rest of the live camera image stays untouched.
  A colour-matching step adapts the plate to current lighting so changes in
  exposure or white balance do not give the trick away.
- The clean plate is stored **unmirrored** (as the raw camera sees the room) and
  the virtual-camera output is unmirrored too. Only the preview window is
  mirrored, like a mirror, so the two match visually for you.
- If you move furniture, change the camera position, or the room gets much
  brighter/darker, capture a new plate with `C`.
- Before any plate exists, *Clean plate* mode falls back to the **Midnight**
  backdrop so the very first snap already works.
- Pressing `C` while you are still in frame is allowed, but you must be out of
  view once the countdown ends and the 14 frames are sampled — otherwise the
  plate contains you and you would "vanish" into a past image of yourself.

You can delete `data\cleanplate.png` at any time to reset the plate.

---

## Scenes

Cycle scenes live with **`M`**, or select one at launch with `--scene NAME`.

| Scene       | What appears when you vanish                                           | Type        |
|-------------|------------------------------------------------------------------------|-------------|
| `cleanplate`| Your captured empty room where you stood (Midnight if none yet)        | Clean plate |
| `aurora`    | Green-blue glowing aurora sky                                          | Backdrop    |
| `midnight`  | Deep blue night sky with soft golden and blue bokeh                    | Backdrop    |
| `sunset`    | Pink-orange sunset with a low sun and layered hills                    | Backdrop    |
| `blur`      | Your live camera image, heavily blurred                                | Live effect |
| `black`     | Black screen                                                           | Live effect |
| `image`     | Your own picture (`--scene image --background photo.jpg`)              | Backdrop    |

Backdrop scenes replace the whole frame with the scene when you vanish: during
the dissolve, your silhouette turns to dust first and the room around you melts
into the backdrop right behind you. `cleanplate` (with a saved plate) patches
only you, keeping the live room around you moving.

With a clean plate saved, the cycle order is: Clean plate → Aurora → Midnight →
Sunset → Blur → Black (→ Image, when `--background` was given). Without a plate
the first press of `M` moves on to Aurora.

---

## Keys in the preview window

| Key           | Action                                                             |
|---------------|--------------------------------------------------------------------|
| `SPACE`       | Vanish / reappear (works even without a microphone)                |
| `C`           | Capture your empty room as clean plate (countdown, then 14-frame median) |
| `M`           | Cycle scene: clean plate, backdrops, blur, black, custom image     |
| `[` / `]`     | Snap sensitivity: lower / higher (low ↔ medium ↔ high)             |
| `F`           | Toggle fullscreen preview                                          |
| `H`           | Show / hide the help card                                          |
| `Q` or `Esc`  | Quit (closing the window also quits)                               |

Keys only affect the preview; they are not shown in the virtual camera or the
recording.

---

## Snap detection and tuning

Snap detection runs in a background audio thread and classifies a sound as a
finger snap from its acoustic fingerprint: a very fast, sharp broadband
transient with most energy in the high frequencies and almost no tail. It
adapts to the room's noise floor automatically.

- **One snap toggles** by default. In rooms with background noise, claps, or
  when typing/knocking could trigger it, use **`--double-snap`**: two snaps
  within 1.25 s toggle, a single one does nothing.
- **Sensitivity** — change with `[` / `]` while running, or start with
  `--sensitivity low|medium|high`:

  | Level    | Use it when…                                                                 |
  |----------|------------------------------------------------------------------------------|
  | `low`    | Noisy room, or you want only loud, clean snaps. Very few false triggers.     |
  | `medium` | Default; works for a normal room and a laptop microphone.                    |
  | `high`   | Your snaps are soft or the mic is far away; may also react to claps/keys.    |

- **Snapping tips:** a quick, crisp snap with dry hands works best. Snapping
  at arm's length from the microphone (or cupping a hand behind the snapping
  fingers to reflect the sound toward the mic) gives the strongest signal.
- **Silence the detector:** press `SPACE` to toggle manually, or launch with
  `--no-mic`. The HUD then shows `MIC OFF`.
- **Debugging detections:** run with `--debug-audio --verbose` to log every
  accepted snap with its features (peak level, high-frequency ratio, rise time).

The microphone is only read locally to detect snaps; nothing is recorded or
sent anywhere.

---

## Command-line reference

```text
python -m snapvanish [options]
```

### Devices

| Option | Default | Description |
|--------|---------|-------------|
| `--camera INDEX` | `0` | Camera index (run `--list-devices` to see them). |
| `--mic INDEX_OR_NAME` | system default | Microphone index or name (see `--list-devices`; partial names work). |
| `--width N` / `--height N` | `1280` / `720` | Capture and output resolution (minimum 320×240). |
| `--fps N` | `30` | Target frame rate (5–120). |
| `--list-devices` | — | List cameras and microphones, then exit. |

The camera backend is chosen automatically (Media Foundation → DirectShow →
any). If another app is holding the camera, close it first.

### Look & feel

| Option | Default | Description |
|--------|---------|-------------|
| `--scene NAME` | `cleanplate` | `cleanplate`, `aurora`, `midnight`, `sunset`, `blur`, `black` or `image`. |
| `--background PATH` | — | Custom background image; required for `--scene image`. |
| `--transition SECONDS` | `0.42` | Length of the golden-dust dissolve. |
| `--start-vanished` | off | Start already vanished. |
| `--no-mirror-preview` | off (preview is mirrored) | Show the preview unmirrored. The virtual camera is never mirrored. |
| `--fullscreen` | off | Start the preview in fullscreen (`F` toggles). |
| `--no-help` | off | Do not show the help card at startup. |

### Snap detection

| Option | Default | Description |
|--------|---------|-------------|
| `--sensitivity LEVEL` | `medium` | `low`, `medium` or `high`. |
| `--double-snap` | off | Require two snaps within 1.25 s to toggle. |
| `--no-mic` | off | Disable the microphone; toggle with `SPACE`. |
| `--debug-audio` | off | Log accepted snaps with features. |

### Output

| Option | Default | Description |
|--------|---------|-------------|
| `--no-virtual-cam` | off | Do not try to feed OBS Virtual Camera. |
| `--no-preview` | off | Run without the preview window (with `--record` and/or `--duration`). |
| `--record FILE.mp4` | — | Record the processed video (unmirrored, HUD-free) to an MP4 file. |
| `--duration SECONDS` | `0` (until `Q`) | Stop automatically after N seconds. |
| `--data-dir DIR` | `data` | Where `cleanplate.png` is stored. |
| `--model PATH` | `models/selfie_segmenter.tflite` | Segmentation model file. |
| `--segment-threads N` | `2` | CPU threads for the model (0 = auto). |
| `--verbose` | off | Enable INFO/DEBUG logging. |
| `--version` | — | Print the version and exit. |

Examples:

```powershell
# Choose another camera and microphone
python -m snapvanish --camera 1 --mic "Microphone Array"

# Noisy room: double snap, lower sensitivity, start vanished
python -m snapvanish --double-snap --sensitivity low --start-vanished

# Stylish full-scene vanish with your own picture
python -m snapvanish --scene image --background C:\Pictures\beach.jpg

# Smaller capture for a slower PC
python -m snapvanish --width 640 --height 480 --fps 24
```

---

## Recording and demo renders

**Record the processed feed** (including vanishes, without the preview overlay):

```powershell
python -m snapvanish --no-preview --duration 10 --scene midnight --record demo.mp4
```

`--no-preview` runs headless together with `--duration`; add `--start-vanished`
or drive it with `--no-mic` if you do not want audio triggers. Recording is
written at the `--fps` rate, so on a slow machine the effective frame rate of
the effect can be lower than the playback rate of the file.

**Render a still photo through the real dissolve pipeline** (no webcam or mic
needed) — handy to check segmentation quality or to create a preview image:

```powershell
python scripts\make_demo.py --image me.jpg --out demo.jpg --scene sunset --steps 5
```

This writes a contact sheet showing your photo at successive stages of the
vanish.

---

## Troubleshooting

| Symptom | What to do |
|---------|------------|
| `Virtual camera unavailable` / `PREVIEW ONLY` in the status line | OBS Virtual Camera is not installed. Run `scripts\setup_virtual_camera.ps1` or install OBS Studio, reboot if needed, then restart SnapVanish and the call app. Verify with `python scripts\check_virtual_camera.py`. |
| The call app does not list *OBS Virtual Camera* | Start SnapVanish first, then open the app's camera settings. Restart the app/browser after installing OBS. Check Windows *Settings → Privacy & security → Camera* allows desktop apps to use the camera. |
| `OBS Virtual Camera is in use` or the call shows a black frame | Close other apps that may be holding the virtual camera (OBS, another SnapVanish, another call), then restart SnapVanish. |
| Chrome/WhatsApp Web lists *OBS Virtual Camera* but says *Could not start video source* | OBS Studio 33.0.x's virtual camera had this problem in testing. Reinstall OBS Studio 31.1.2: `powershell -ExecutionPolicy Bypass -File scripts\setup_virtual_camera.ps1 -Force`, reboot, then run `python scripts\check_virtual_camera.py` and try again. |
| `No camera found` / `Camera ... could not be opened` | Close other apps using the webcam (Teams, Zoom, Camera app, browser tabs). Check the camera's privacy switch and Windows camera permission. Try another index: `--list-devices`, then `--camera 1`. |
| `Microphone unavailable` / no reaction to snaps | Pass `--mic INDEX_OR_NAME` (see `--list-devices`), check the Windows microphone privacy setting, or just use `SPACE`. |
| Snaps are missed | Snap sharper or closer to the mic, raise sensitivity with `]` or `--sensitivity high`, and make sure the right microphone is selected. |
| It toggles by itself (claps, typing, noise) | Use `--double-snap` and/or lower sensitivity with `[` or `--sensitivity low`. Check `--debug-audio --verbose` to see what is being accepted. |
| The room looks different from the background after vanishing | Recapture the clean plate (press `C`, step out of frame before the countdown ends) under the current lighting, and wait a few seconds after stepping away so camera auto-exposure settles. |
| Edges around the vanished person are rough or glow | Improve lighting (avoid strong backlight), keep the camera steady, and use `--scene midnight`/`aurora`/`sunset` for a full-frame backdrop instead of patching. |
| Preview feels slow / low frame rate | Try `--width 640 --height 480 --fps 24`, close heavy apps, or lower `--segment-threads` to 1. The virtual camera still delivers frames in real time; the rate just drops. |
| `Model file not found` | Run `python scripts\download_model.py` (or re-run setup). |
| Setup script blocked by PowerShell | `powershell -ExecutionPolicy Bypass -File .\setup.ps1` (or simply double-click `setup.bat`). |

Logs with details: add `--verbose` to any command.

---

## Project layout

```text
snapvanish/
  __main__.py      python -m snapvanish entry point
  app.py           startup, camera reader thread, main loop, input, capture
  audio.py         snap feature extraction, detector, single/double-snap gate, mic thread
  vision.py        MediaPipe person segmentation -> smooth, feathered matte
  renderer.py      golden-dust dissolve renderer (glow, particles, compositing)
  scenes.py        clean plate capture/storage, colour matching, scene cycling
  backdrops.py     procedural Aurora / Midnight / Sunset backdrops
  hud.py           preview HUD, help card, toasts, splash screen
  virtualcam.py    OBS Virtual Camera output via pyvirtualcam
  cli.py           command-line interface
  config.py        settings dataclass and shared paths

scripts/
  download_model.py          download the segmentation model
  check_virtual_camera.py    feed a test card to OBS Virtual Camera
  check_browser_camera.py    list the cameras Chrome/Edge (WhatsApp Web) can see
  setup_virtual_camera.ps1   optional OBS Studio installer / checker
  make_demo.py               render a photo through the dissolve pipeline

models/selfie_segmenter.tflite   person segmentation model (downloaded)
assets/backdrops.jpg             preview of the built-in backdrops
tests/                           pytest suite
setup.bat / setup.ps1            one-time setup for Windows
run.bat / run.ps1                launch SnapVanish with the right Python
requirements.txt                 runtime dependencies
pyproject.toml                   package metadata
```

At runtime, `data/cleanplate.png` keeps your saved empty-room plate (created on
the first `C` capture; ignored by git).

---

## Tests and development

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest -q
```

The suite (171 tests) covers the audio feature extraction and snap gate, the
MediaPipe matte, the renderer's dissolve and full-frame backdrops, clean-plate
capture (including the countdown)/colour matching, the HUD, the virtual-camera
wrapper, the CLI configuration and the browser camera-check page. It does not
need a camera or microphone; hardware-dependent parts (real webcam, OBS driver)
are exercised by running the app, `scripts\check_virtual_camera.py` and
`scripts\check_browser_camera.py`.

---

## Credits and technical notes

- Person segmentation: [MediaPipe Selfie Segmentation](https://developers.google.com/mediapipe/solutions/vision/image_segmenter)
  (`selfie_segmenter.tflite`, Apache-2.0), downloaded from
  `storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/`.
- Virtual camera: [OBS Studio](https://obsproject.com/) Virtual Camera driver,
  opened through [pyvirtualcam](https://github.com/letmaik/pyvirtualcam).
- Video I/O and drawing: OpenCV; numeric work: NumPy; audio capture:
  python-sounddevice (PortAudio).
- The built-in backdrops are generated procedurally at runtime — there are no
  bundled image assets besides the preview strip in `assets/`.
- Everything (segmentation, audio analysis, rendering, clean plate) runs
  locally on the CPU; SnapVanish makes no network connections at runtime.
