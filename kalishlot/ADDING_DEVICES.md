# Kalishlot — adding a new device type

Kalishlot is the lab's unified browser GUI: a canvas of boxes, one box per
device, served by `server.py` (FastAPI, port **8090** — on this PC port 8000
is reserved by Windows and 8080 is occupied). This document is the recipe for
adding a new device type. It is written for a future Claude session (or any
developer) with no context from the session that created this code.

## Architecture in one minute

```
device layer (pure python)   adapter (kalishlot/adapters/)   frontend box (static/boxes/)
  e.g. basler_cam/            wraps ONE device instance,       plain-JS renderer for
  basler_cameras.py           translates it to the uniform     that device type's box
  — no GUI imports,     -->   vocabulary: open/close,     -->  — talks REST + WebSocket,
  threads + callbacks         describe, command, frames,       registered in app.js
                              events
```

- **The server owns devices.** They stay connected when no browser is open.
  Browsers re-attach on reload (`GET /api/devices` on page load).
- **Multiple viewers** may watch the same device; state changes are broadcast
  as events so all viewers stay in sync.
- **No build step.** Frontend is plain JS ES-modules + vendored libs in
  `static/vendor/` (currently Gridstack). Do not introduce npm/webpack.

## Step 1 — the device layer (pure Python, no GUI imports)

Put the actual instrument control in its own module *outside* kalishlot
(pattern: `basler_cam/basler_cameras.py`). Rules, per the lab's standing
decision (see memory `device-gui-decoupling`):

- No Qt / matplotlib / HTML imports. Plain classes, methods, properties.
- JSON-friendly types at the boundaries (numbers, dicts, numpy arrays).
- If the device streams or needs a background loop, use `threading` with
  callbacks (`on_frame(...)`, `on_error(...)`), not Qt signals. See
  `CameraStreamer` in `basler_cam/basler_cameras.py` for the reference
  pattern, including its `submit(command)` queue: **if the underlying SDK is
  not thread-safe, all device access must happen in the device's own thread**,
  and setting changes are submitted as callables executed between operations.

## Step 2 — the adapter (`kalishlot/adapters/<name>.py`)

Subclass `DeviceAdapter` from `adapters/base.py`. It already provides
thread-safe frame storage and event fan-out; you implement the vocabulary:

```python
from .base import DeviceAdapter

class MyDeviceAdapter(DeviceAdapter):
    type_name = 'my_device'            # api identifier, snake_case
    display_name = 'My device (nice name)'

    @staticmethod
    def list_available():
        # enumerate connectable instances (serial numbers, COM ports, ...)
        return [{'address': '12345', 'label': 'My device s/n 12345'}]

    def __init__(self, address):
        super().__init__(address)
        # build, don't connect yet

    def open(self):
        # connect; raise on failure — server turns it into a clean HTTP 409
        # whose message is shown to the user (e.g. "in use by another program")

    def close(self):
        # stop threads, release the device; must be safe to call twice

    def describe(self):
        return {'type': self.type_name,
                'label': f'{self.display_name} — {self.address}',
                'commands': ['set_setting', ...],   # what command() accepts
                'settings': [                        # rendered as number inputs
                    {'name': 'power', 'label': 'power', 'unit': 'mW',
                     'min': 0, 'max': 100, 'decimals': 1, 'value': 10.0},
                ],
                # cameras also send: 'frame_shape': [h, w], 'playing': bool
                }

    def command(self, name, args):
        # execute quickly or delegate to the device thread; return JSON-able
        # dict; raise ValueError for unknown commands (server -> HTTP 400)
        ...
```

Conventions the existing frontend already understands:

- **Command `set_setting`** with `args={'name': ..., 'value': ...}` changes a
  setting. After applying, `self.emit({'type': 'setting_applied', 'name': n,
  'value': v_actually_accepted})` — emit the value the *hardware* accepted
  (clamped/rounded), the GUI displays it back.
- **Cameras**: commands `play` / `pause` / `snap`; emit
  `{'type': 'status', 'playing': bool}` on play/pause.
- **Cameras from a NEW MANUFACTURER** (Ximea, ...): do NOT write commands or
  describe() yourself — subclass `CameraAdapterBase` from
  `adapters/camera_base.py` and implement only its hardware hooks
  (`_open/_close/_play/_pause/_snap/_apply_setting/_settings_schema/
  _sensor_shape`, plus `_store_camera_frame(frame, display)` from the frame
  thread; override `LEVELS_MAX`, `PIXEL_SIZE_MM`, `DISPLAY_DOWNSAMPLE`).
  That already includes the ROI, the Gaussian fit and the intensity
  monitor — see below.
  The frontend camera box is manufacturer-agnostic: register the new
  type_name in server.py DEVICE_TYPES and point it at the existing
  `createCameraBox` in app.js BOX_RENDERERS — no new JS needed.
  `adapters/dummy_camera.py` is the minimal reference implementation;
  `adapters/basler.py` shows the pattern for a thread-unsafe SDK.
- **ROI** (cameras): `CameraAdapterBase` owns it — commands `set_roi` /
  `clear_roi`, the `roi` event, `describe()`'s `roi` / `sensor_full` /
  `roi_hardware`, and persistence alongside the settings. Nothing to do for a
  new camera that has no ROI feature: the base crops every frame itself in
  `_store_camera_frame` (the synthetic camera is the reference). Where the
  camera **can** crop, mix in `StreamerROIMixin` (before `CameraAdapterBase`)
  and the mixin drives the device layer's `set_roi()/set_roi_full()` — Basler
  and XIMEA both do exactly that and add nothing else, except that XIMEA
  overrides `_after_roi_applied` to re-read the frame-rate ceiling the ROI
  moved. Two rules make it work:
  - the geometry nodes are **locked while the camera is grabbing**, so the
    change goes through `CameraStreamer.submit_offline()` (stop acquisition,
    apply, restart) rather than `submit()`, and the camera's own snapped
    width/height/offsets are what gets reported back;
  - `_sensor_shape()` means the **uncropped** sensor; the current frame shape
    is derived from it and the ROI. `_open()` therefore starts from
    `set_roi_full()` — another program (xiCamTool, the pylon Viewer, the
    capture scripts) may have left a crop behind, and "No ROI" in the box has
    to mean the whole sensor.

  Coordinates: `set_roi` takes the rectangle in pixels of the frame the camera
  delivers **now**, so applying it twice zooms further in, and the adapter
  translates onto the sensor. Everything else in the box (fit results, the
  guess circle, the cross-sections) is in those same current-frame pixels; the
  guess is carried across a crop and dropped when it falls outside.
- **Intensity monitor** (cameras): `CameraLevelsMixin` in
  `adapters/camera_levels.py`, already mixed into `CameraAdapterBase` — a new
  camera inherits it and needs no work. Commands `levels_on` / `levels_off`,
  events `levels_status` and the periodic `levels`, which carries the whole
  visible window (median / 99th percentile / maximum pixel value — the box
  draws only the p99 today, on a fixed 0..`levels_max` axis and with a dashed
  line at its 10 s mean; the other two are one commented-out line each in
  `LEVELS_SERIES` in camera.js, and each drawn series gets its own mean line) rather than the newest point: `levels` is in `COALESCE_EVENT_TYPES`, so a dropped event
  must cost a stalled viewer a late redraw and never a hole in the trace.
  Times are sent as **seconds before now**, so nothing depends on the
  browser's clock matching the server's. Three rules worth keeping:
  - **the quantiles are subsampled, the maximum is not.** On a 2048x2048
    frame the exact quantiles cost ~46 ms in the camera's own thread against
    ~4 ms subsampled, for a 0.07% difference — but the maximum exists to
    catch saturation, and subsampling would miss the one hot spot;
  - **sampling is throttled** (`LEVELS_SAMPLE_INTERVAL_S`, with a 10%
    tolerance so the throttle does not beat against the frame period), so a
    100 Hz camera does not pay for a 10 Hz question;
  - **a point is aged off when the window is sent, not only when it is
    appended** — nothing appends on a paused camera, and the chart's x axis
    means "seconds ago".
  The window is never saved; it is deliberately not in `settings_snapshot()`,
  and an ROI change clears it, because the pixels being measured changed.
- **Markers** (cameras): `CameraMarkersMixin` in `adapters/camera_markers.py`,
  already mixed into `CameraAdapterBase`. One command, `set_markers`, replaces
  the whole list (the box sends it after every add / rename / show-hide /
  delete) after validating it, and broadcasts the `markers` event; the list is
  in `describe()` and in `settings_snapshot()`, so it is shared by every viewer
  and survives restarts. Unlike everything else in the box, markers are in
  **whole-sensor** pixels, so they stay on the same spot of the sensor across
  ROI changes — they exist to compare where the mode sits between
  configurations.
- **Gaussian fit** (cameras): mix in `CameraFitMixin` from
  `adapters/camera_fit.py` — call `_init_fit()` in `__init__`,
  `_store_fit_frame(frame)` from the frame thread with the full-resolution
  frame, `_stop_fit()` in `close()`, merge `fit_describe()` into `describe()`
  and delegate to `fit_command(name, args)` first in `command()`. That adds
  commands `fit_on` / `fit_off` / `set_guess` / `clear_guess` /
  `set_fit_threshold` and events `fit_status`, `fit` (params + row/column
  cuts), `guess`, `fit_threshold`, `brightness`. All fit coordinates are
  full-resolution pixels of the frame the camera currently delivers (the whole
  sensor, or the ROI — see above); the frontend scales them using
  `describe()['sensor_shape']` (add it next to the possibly-downsampled
  `frame_shape`).
  The **fit trigger** handles blinking beams (e.g. resonator transmission
  during a scan): frames whose brightness — mean inside the guess circle's
  bounding square, else a 99th-percentile measure, both in counts above
  background (`gaussian_fit.beam_brightness`) — is below the threshold are
  never submitted to the fit. The check runs in the frame thread *before*
  `FitLoop.submit()` on purpose: the loop keeps only the newest frame, so a
  dark frame arriving right after a bright one would otherwise overwrite it
  before the fit thread wakes. The throttled `brightness` events feed the
  live readout next to the threshold input (it is in `COALESCE_EVENT_TYPES`,
  like `scope_data`).
- **Frames** (optional — control-only devices simply never call this): from
  the device thread call `self._store_display_frame(img)` with a display-ready
  `uint8` grayscale numpy array (12-bit data: `(frame >> 4).astype(np.uint8)`;
  downsample large sensors ~2x, e.g. `frame[::2, ::2]`). The server encodes
  JPEG and streams it; only the newest frame is ever sent (slow viewers skip
  frames, they never lag).
- **Errors** during operation: `self.emit({'type': 'error', 'message': ...})`.
- **Settings persistence**: implement `settings_snapshot()` (JSON dict) and
  `restore_settings(snapshot)` — the server records the snapshot after every
  command and on close (`kalishlot/device_state.json`, gitignored) and
  restores it right after `open()`, so a re-opened device comes back with
  its last-used settings even across server restarts. The file is a
  `SystemState` (`utilities/system_state.py`): one section per device id
  (`type:address`) holding its snapshot, the same layout as any saved record
  of the lab's parameters. Put units in the snapshot's key names
  (`exposure_us`, `sample_rate_hz`). `CameraAdapterBase`
  implements both generically from the settings schema (set
  `RESTORE_SETTLE_S` if `_apply_setting` is asynchronous); the PicoScope
  restores only what differs (each change restarts streaming). Return None
  from `settings_snapshot()` (the default) for instruments that keep their
  own state, like the Rigol — restoring would overwrite the hardware.
- **Control-only devices** (no frames): see `adapters/rigol_dg.py` +
  `static/boxes/rigol_dg.js` — the reference for instruments that are pure
  settings/state (function generators, power supplies, ...). Broadcast every
  applied change as an event with the instrument-accepted state so all
  viewers stay in sync. NOTE the DG822 rule: connecting must be read-only
  (CH1 often drives the laser temperature scan, hard-capped at 5 Vpp in the
  adapter).
- **Streaming-plot devices** (continuous data points, e.g. oscilloscopes,
  power meters): see `adapters/picoscope.py` + `static/boxes/picoscope.js`.
  Never send or draw per-sample: the device layer accumulates into numpy
  ring buffers (`pico_scope/ps4000a_scope.py` `RingBuffer`), an adapter
  thread emits the visible window at ~20 Hz **min/max-envelope-decimated**
  to <= ~1000 points per channel as a JSON event, and the box redraws once
  per event with the vendored uPlot (`static/vendor/uPlot.iife.min.js`,
  loaded globally in index.html). Device addresses may contain '/' (the
  PicoScope serial does) — the server routes use `{device_id:path}` for
  that reason. Register the bulky periodic event type in
  `COALESCE_EVENT_TYPES` in `server.py`: a stalled viewer then receives
  only the newest one instead of a backlog burst. Anything that must see
  every sample (the scope's trigger, `Trigger` in `adapters/picoscope.py`)
  runs in the adapter on absolute sample indices of the rings
  (`samples_written` / `read_span`), never in the browser on the envelope.
- **Analysis on a snapshot** (fits on the streamed data): pause captures the
  visible window at FULL resolution into the adapter (`self._snapshot` in
  `adapters/picoscope.py`) and broadcasts one chunk built from it, so every
  viewer's chart shows exactly the frozen data. The analyses themselves are
  pluggable extensions — never written into the device module: server
  classes in `adapters/analyses/`, client modules in
  `static/boxes/extensions/`. **See `ADDING_ANALYSES.md`** for the recipe
  (and for the litmus test deciding whether a feature is an extension at
  all — the camera's live Gaussian fit, woven into the frame pipeline, is
  the canonical non-extension).
- **Frontend sockets**: always connect through `connectDeviceStream` in
  `static/boxes/stream.js` (see any box for usage) — it reconnects
  automatically with backoff and calls your `onReattach(describe)` with a
  fresh `describe()` so the box can resync state it missed while offline.
  Never hand-roll `new WebSocket(...)` in a box.

Register the class in `server.py`:

```python
DEVICE_TYPES = {cls.type_name: cls
                for cls in (DummyCameraAdapter, MyDeviceAdapter)}
```

That is ALL the server needs — the REST/WebSocket plumbing is generic.

## Step 3 — the frontend box (`static/boxes/<name>.js`)

A box renderer is one exported function; look at `static/boxes/camera.js` as
the template:

```js
export function createMyDeviceBox(device, container, sendCommand) {
  // `device` = the describe() dict + device_id
  // `container` = the box body <div>; fill it with plain DOM
  // `sendCommand(deviceId, name, args)` -> Promise of the command result

  // subscribe to the stream (JSON events always; JPEG frames if the adapter
  // produces them — binary messages):
  const ws = new WebSocket(`ws://${location.host}/ws/devices/${encodeURIComponent(device.device_id)}`);
  ws.onmessage = (m) => {
    if (typeof m.data === 'string') { /* JSON event: status/setting_applied/... */ }
    else { /* Blob: JPEG frame -> createImageBitmap -> canvas */ }
  };

  return function cleanup() { ws.close(); };   // MUST close what you opened
}
```

Register it in `app.js`:

```js
import { createMyDeviceBox } from './boxes/my_device.js';
const BOX_RENDERERS = { ..., my_device: createMyDeviceBox };
```

Every box gets a ⧉ button that opens it in its own browser window
(`/?box=<device_id>`, see `openSatellite` in `app.js`), to put an instrument on
another screen. The window runs your renderer again as one more viewer of the
same server-owned device, so a box needs nothing extra for it - but it must not
assume it is the only viewer, and anything per-viewer (a zoom, say) is per
window.

UI conventions: settings inputs commit on **Enter or focus loss** (the lab's
explicit preference), and after a `setting_applied` event the input shows the
value the hardware accepted.

### Keyboard keys for the box

`static/keyboard.js` gives every box keyboard control without any wiring in
the box: Tab moves between boxes, Esc steps back out, and `;` (pick mode)
reaches any control by a letter badge. To give a control a fixed key, put it
on the element: `data-key="F"` (several: `data-key="P Space"`, Shift with
`Shift+F`). The key acts only in the focused box, the tooltip gets the key
appended automatically, and `?` lists it. A button, checkbox, radio or
`<summary>` is clicked; a number/text field is focused; a `<select>` opens.

- Avoid the header's keys (Shift+A, Shift+D, Shift+S, Shift+L, `?`) and the
  box header's (Shift+W, Shift+X); bare letters and Shift+letters are free of
  browser shortcuts. Keys follow the physical key, not the layout.
- A list with its own navigation is a zone: `data-key-zone` plus a
  `data-key` on its container; rows `data-zone-row`, and in a row
  `data-row-toggle` (Space), `data-row-rename` (F2/Enter) and
  `data-row-delete` (Delete twice). Keys inside the zone only work after
  entering it. The camera's marker list is the example.
- So far only the camera box has fixed keys; the other boxes rely on pick mode.

## A box that is not a device: the synced video + scope pipeline

`adapters/synced_pipeline.py` + `static/boxes/synced_pipeline.js` is a *virtual*
device: no hardware, `VIRTUAL = True`. Making it an adapter (rather than a
frontend-only box) gets re-attach, satellite windows, saved settings and the
command route for free; `VIRTUAL` keeps it out of the idle watchdog and out of
`close_all_devices`, which exist to protect hardware. It reads which cameras and
scope exist from the server (`registry`, lent devices included, so it does not
grey out mid-run), holds the parameters of a `pico_scope/` mode-video run, and
runs it as a child process whose output it streams to the box (`log` / `run`
events). `PARAMS` in the adapter is the single list of offered parameters - the
box draws its widgets from `describe()['params']`, and the smoke test checks every
name against `run_config.SECTIONS`.

What a run is told travels as a JSON file named in `MODE_VIDEO_PARAMS`
(`run_config.run_params()`): the edited values, laid over the config file, and
per-parameter `adopt` flags saying which camera/scope box values the capture
takes (`mode_video_capture.adopt_kalishlot_settings`). Values never edited keep
the config file's, which is also what the widgets show. The save folder's
"browse" opens Windows' own folder window on the server PC (tkinter), which is
the lab PC the capture runs on too; the textbox stays the source of truth.

Besides the full pipeline the box has **record video only** and **record scope
only** buttons (`start` with `only: 'video' | 'scope'`). They run the pipeline
with `--only`, i.e. the capture step alone: `--no-prompt --no-scope` for the
camera, `--scope-only` (`capture_scope_only`, saved as `*_scope.npz` +
`*_scope.json`, deliberately not `*_session.json`) for the PicoScope. Each
needs only its own instrument (`ready_video` / `ready_scope`), and takes the
box's settings, the folder and the start pop-up exactly like a full run.
The video-only run also writes `<stamp>_preview.mp4` (`frame_codec.save_preview`):
a stretched 8-bit H.264 at the capture's frame rate, so it plays in any media
player in real time. The `.mkv` holds the raw sensor counts and looks black in
one; full pipeline runs write no preview.

**Trailing scope capture** (`capture.TRAILING_SCOPE_S`, blank = none; full
pipeline only): after the main block is read, the capture records a second scope
block of that length, saved as `<stamp>_scope_tail.npz` with a `scope_tail` entry
in the session JSON (`start_offset_s` = tail start relative to the main trace's
t = 0 by the host clocks, plus what was done to the generator). It is a separate
file on purpose: `scope.npz` stays exactly video + pads, so the sync fit and the
viewer are untouched. With `capture.TRAILING_SCOPE_AUX_FG` the Rigol's CH2 is
switched on through kalishlot's command route (`loan_client.device_command`)
just after the tail block starts, and back off afterwards if it was off; the
adapter refuses to start when that is ticked and no generator box is open. A
parameter with `needs=<key>` is greyed in the box while that one is blank. The
synced viewer does not draw the tail; it is plotted with `plot_scope.py` (below).

**Show a capture…** asks for a folder or a file (`file_dialogs.ask_capture`) and
`classify_capture` in the adapter picks the tool: a folder with one
`*_session.json` -> the synced viewer (`pico_scope/mode_video_sync_show.py`); a
`.npz` (a synced capture's `_scope.npz`, its `_scope_tail.npz`, or a stand-alone
scope-only capture) -> `kalishlot/plot_scope.py`, one y axis per channel with the
sampling conditions (rate, samples, each channel's range and coupling) in the
title, read from the session / scope json beside it; a `.mkv` / `.avi` / `.mp4` /
`.npy` frames file -> `kalishlot/plot_video.py` (moved here from
`utilities/media_tools`). Each runs as its own process on the lab PC.

## A new signal for the aligner box

The aligner box (`adapters/aligner.py`, see MECHANICAL_CONTROL.md "Aligner box") offers every signal
the open devices can measure. To make a device's quantity alignable, add a provider class to
`alignment/signals.py` (`available(devices)`, `owns(id, devices)`, `prepare(ids, devices)`,
`measure(ids, devices, since)` -> `{id: Metric}`; ids are `<device_id>/<quantity>`) and list it in
`PROVIDERS`. It must measure only data taken after `since` (host time) and read the adapter
in-process. `ComSignals` (camera centre of mass) is the example.

## A new quantity for the analysis box

The analysis box (`adapters/analysis.py` + `static/boxes/analysis.js`) plots chosen
numbers of the open boxes against time, one row per line. It lists by itself what
each open box offers (`quantities_of(adapter)`: `{'key', 'label', 'unit'}`) and
records it in its own sampler thread, in-process. To offer a new device's numbers:
add a branch to `quantities_of` and read it in `_tick` - from the adapter's own
events through a listener (the cameras: `camera_value`), from its data buffers (the
scope's rings: `_read_scope`, min/max per bin so peaks survive any window), or by
polling (motion axis positions). A missing value is `None` (a gap), never 0. Lines
share a y axis per unit (first unit left, second right, a third is not drawn), so
give comparable quantities the same unit string (lengths in `um`).
`python kalishlot/test_analysis.py` tests it without hardware.

## Step 4 — test without hardware first

`adapters/dummy_camera.py` exists exactly for this: a synthetic device
exercising the whole pipeline. For a new device type, either add a dummy mode
to the adapter or a second dummy adapter. Then extend `smoke_test.py` (it
boots its own server on port 8765 — no hardware, no browser needed):

    python kalishlot/smoke_test.py

Manual test: `python kalishlot/server.py`, open http://localhost:8090, click
`+ add device`. Other lab computers: http://<this-pc>:8090 (Windows Firewall
must allow inbound Python — it prompts once).

## The HTTP/WS protocol (for reference)

| Endpoint | Meaning |
|---|---|
| `GET /api/device-types` | registered types (from `DEVICE_TYPES`) |
| `GET /api/device-types/{type}/available` | adapter's `list_available()` |
| `POST /api/devices {type, address}` | open (or attach to already-open); 409 + message on failure |
| `GET /api/devices` | open devices, for browser re-attach |
| `DELETE /api/devices/{id}` | close device |
| `POST /api/devices/{id}/command {name, args}` | adapter's `command()` |
| `WS /ws/devices/{id}` | per-viewer stream: binary = JPEG frame, text = JSON event |
| `GET /api/idle` | idle-watchdog config + any warning already counting down |
| `POST /api/idle/dismiss` | dismiss the warning / restart the countdown |
| `WS /ws/idle` | watchdog broadcasts: `idle_warning`, `idle_clear`, `idle_disconnected` |

`GET /api/layout` and `PUT /api/layout/boxes` serve the saved dashboard layout (see
"Layout" below).

`device_id` is always `f'{type_name}:{address}'`.

### Layout
The server keeps `kalishlot/layout.json` (git-ignored): the devices open and where
each box sits. On start it re-opens those devices before serving; the page puts
each box back at its saved x/y/w/h and sends changes back (debounced). A device
leaves the list only when its box is closed by the user - the idle shutdown and a
server stop keep it, which is the case it exists for. One that cannot be opened
at start (unplugged, off) is reported in the server's console and stays listed,
so it returns once it is available. A new device type needs nothing for this.

### Idle watchdog

`server.py -t SECONDS` (default 3600, `0` disables) closes **every** device
after that long without user activity, so hardware is not left running
overnight. Activity means a deliberate user action reaching the server —
`POST /api/devices`, a device command, a log write, or a dismissal — not the
frames/data a running device produces on its own. A warning goes to every
viewer `IDLE_GRACE_S` (10 s) before the disconnect; dismissing it restarts the
countdown. Nothing device-specific: a new adapter needs no work here, it just
has to survive `close()` being called at any time.

## Roadmap context

The desktop GUI `basler_cam/basler_gui.py` is the functional reference for the
camera box (fit overlay, cross-sections, circle annotation — kalishlot phases
2–4 in the approved plan at the time of writing). Keep feature parity in mind
but never import Qt code here.
