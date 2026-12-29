# Kalishlot scratchpad — one-off calculations without touching the GUI

Some measurements need a special calculation once or twice (where is the
waist, what is the ratio of two cameras' powers, ...). Such features do not go
into the GUI as buttons nobody will use again. They are **scratchpad
scripts**: small standalone programs, run next to a running kalishlot, that
listen to the data the boxes already produce and compute whatever is needed.

```
kalishlot server (unchanged)  ── /ws/devices/<id> ──►  scratchpad/<script>.py
  camera boxes, scope, ...       the same JSON event      listens, computes,
  (fit on, etc.)                 stream the boxes use      prints / plots
```

## Rules

- **Read-only by default.** A scratchpad script only listens. It never opens
  hardware, so it can't conflict with the boxes, and closing it changes
  nothing. A script that really must act (move a stage, change a setting) may
  call `POST /api/devices/<id>/command` — make that an explicit, commented
  decision in the script.
- **Separate process.** Scripts are never imported by the server, so a bug or
  a hang in one can't take the devices down.
- **No GUI edits.** If a scratchpad feature turns out to be needed all the
  time, promote it to a real box or analysis extension
  (`../ADDING_DEVICES.md`, `../ADDING_ANALYSES.md`) and delete the script.
- **Setup as constants** at the top of the script (positions, wavelength,
  which cameras), so adapting it to the day's setup is a quick edit.
- Shared math lives in the lab's modules (`utilities/`, `pico_scope/...`),
  not copied into scripts, as everywhere else in the repo.

## The helper: `observe.py`

```python
from observe import Observer, CameraFits

obs = Observer()                          # http://localhost:8090
cam = obs.find('near')                    # substring of id, label or box name
fits = CameraFits(cam, keep=10)           # newest fits, converted to mm
obs.subscribe(cam['device_id'], fits.on_event, types={'fit'})

fits.latest()                  # {'w_x', 'w_y', 'w_major', 'w_minor', 'x_0', 'y_0', 't'}
fits.mean('w_x', max_age_s=3)  # (mean, std, n)
```

- `Observer.devices()` — every open device's `describe()` plus `device_id`.
  `python observe.py` prints them, to find the names to match.
- `Observer.find(match)` — the one device whose id, label or **box name**
  (the free text typed next to the box title, e.g. "Near camera") contains
  `match`. Box names make scripts read like the setup: `find('near')`.
- `Observer.subscribe(device_id, on_event, types=None)` — calls
  `on_event(device_id, event)` from a background thread for each JSON event
  (the same events the box gets: `fit`, `setting_applied`, `scope_data`,
  `com`, ...). It reconnects by itself when the device is closed, lent to
  a script, or kalishlot restarts.
- `CameraFits` — keeps a camera box's latest Gaussian-fit results. **The fit
  must be switched on in the box** (or needed by something else in kalishlot,
  e.g. an analysis-box row: the camera fits on demand, adapters/camera_demand.py). Widths are 1/e² intensity radii in mm.
  `w_x` / `w_y` are projected on the sensor axes, so they can be compared
  across cameras even when the beam's major axis flips between them.

For a device without a helper, write the `on_event` yourself. The event shapes
are in the adapter that emits them (`../adapters/`) and in `ADDING_DEVICES.md`.

The stream also carries the box's JPEG frames. `observe.py` skips them, so the
cost is only the localhost bandwidth.

## Scripts

| script | what it does |
|---|---|
| `waist_target.py` | Two cameras at known z₁, z₂ → the beam waist w₀, z₀ (x and y separately) and its offset from a target z. Keeps the solution with the waist **outside** the two cameras. `--selftest` checks the math. |

Add a line here for each new script, and say in its docstring what it needs
switched on in the GUI.
