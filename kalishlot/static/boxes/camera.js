// Camera box: live video over WebSocket, play / pause / single-frame,
// exposure & gain inputs (commit on Enter or focus loss), Gaussian fit with
// ellipse overlay + cross-section plots, an ROI, and two draggable circles:
//   marker ◯ — labelled annotations kept by the server (so every viewer
//              and every reload sees the same set), in sensor pixels so they
//              stay put when the ROI changes; a list beside the image
//              renames, hides and deletes them;
//   guess ◯  — the fit's initial guess (dashed green): center -> (x_0, y_0),
//              radius -> sigma; lives on the server so the fit can use it.
// Shared by every camera-like device type (dummy, Basler).
//
// The ROI radio buttons are the three states it can be in: no ROI, editing
// the rectangle (drag it out, then move it or pull its handles), and applied —
// at which point the cropped frame IS the image and every coordinate in the
// box (fit, guess, the rectangle itself) counts from its corner — the
// markers alone are kept in whole-sensor pixels and shifted for display.
// Whether the crop happens in the camera or in the server is the adapter's
// business; nothing here depends on which.
//
// The frame intensity (median / 99% / max pixel value) is not drawn here: the
// analysis box (boxes/analysis.js) plots it, against time, straight from the
// camera's frames, with nothing to switch on in this box.
//
// The 'CoM' checkbox turns on the server's centre of mass (camera_com.py): a
// fast position readout (pink cross, dashed 2σ ellipse of its moments) for
// steering a spot onto a marker. 'cut' is the fraction of the peak height
// above background below which pixels are ignored; 'CoM → marker' makes a
// marker at the current centre (a target for the spot aligner). Next to the
// centre: 'time std', the standard deviation of its position over the last 10 s
// (how much it moves), and 'spatial std', the intensity-weighted standard
// deviation of the spot along x and y (how wide it is; the dashed ellipse's
// diameters are 4 of these).
//
// Returns a cleanup function that closes the socket.

import { connectDeviceStream } from './stream.js';
import { logEntry } from './logger.js';
import { showPlayToggle } from './transport.js';
import { editZoneRow } from '../keyboard.js';

const STRIP = 70;        // cross-section strip thickness, px
const GAP = 4;

const COLOR_DATA = 'rgb(70, 140, 220)';        // cross-section data
const COLOR_FIT_CURVE = 'rgb(255, 165, 40)';   // cross-section fit curve
const COLOR_ELLIPSE = 'rgba(255, 90, 90, 0.67)';
const COLOR_MARKER = 'rgba(0, 220, 220, 0.86)';
// each new marker takes the first of these not already in use
const MARKER_COLORS = ['#00dcdc', '#ffb347', '#d77ae6', '#8fd65a', '#ff7a7a',
                       '#6fa8ff', '#f0e05a', '#e6e6e6'];
const MARKERS_W = 210;     // minimum width of the marker list beside the image, px
const COLOR_GUESS = 'rgba(110, 255, 110, 0.86)';
const COLOR_COM = 'rgba(255, 64, 170, 0.95)';    // centre of mass
const COLOR_GRID = 'rgba(255, 255, 255, 0.28)';
const COLOR_ROI = 'rgba(255, 205, 70, 0.95)';
const GRID_SPACING_MM = 1;
const ROI_HANDLE_PX = 9;   // hit radius for the rectangle's handles, css px
const ROI_MIN_PX = 16;     // matches CameraAdapterBase.MIN_ROI_PX
let roiGroupCount = 0;

export function createCameraBox(device, container, sendCommand) {
  // fit coordinates are pixels of the frame the camera currently delivers —
  // the whole sensor, or the ROI once one is applied. The video stream may be
  // downsampled, so all drawing is scaled from sensor_shape, which the server
  // re-sends (with a 'roi' event) whenever the crop changes.
  let [sensorH, sensorW] = device.sensor_shape ?? device.frame_shape;
  let [fullH, fullW] = device.sensor_full ?? [sensorH, sensorW];
  let roi = device.roi ?? null;   // {x, y, width, height} in sensor px, or null
  const pixelMm = device.pixel_size_mm ?? 0;
  const levelsMax = device.levels_max ?? 4095; // raw-data full scale

  // radio groups are document-wide by name, so each box needs its own
  const roiGroup = `cam-roi-${++roiGroupCount}`;
  container.innerHTML = `
    <div class="toolbar cam-controls">
      <button class="play-toggle" data-key="P Space" aria-label="play / pause"></button>
      <button data-command="snap" data-key="S">single frame</button>
      <span class="subgroup cam-settings"></span>
      <span class="subgroup">
        <label class="field">
          <input type="checkbox" class="cam-fit" data-key="F"> fit</label>
        <button class="cam-fit-marker" data-key="Shift+F" disabled title="make a marker from the current fit (its 2σ ellipse). Available once the fit has a result">fit → marker</button>
      </span>
      <span class="subgroup">
        <label class="field" title="centre of mass of the spot, computed on the server for every frame (up to 30 per second; milliseconds each, unlike the fit): pink cross, readout in sensor pixels (the markers' units). The spot must be the brightest thing in the frame — crop with the ROI when it is not">
          <input type="checkbox" class="cam-com" data-key="O"> CoM</label>
        <label class="field" title="pixels below this fraction of the spot's height above background are ignored (never less than 5 noise std). Higher = less background, but a smaller part of the spot is used">
          cut <input type="number" class="cam-com-cut" min="0" max="95" step="5">%</label>
        <button class="cam-com-marker" data-key="Shift+O" disabled title="make a marker at the current centre of mass (a target to steer the spot back to). Available once the centre of mass has a result">CoM → marker</button>
      </span>
      <span class="subgroup">
        <label class="field" title="1 mm grid, centered on the image">
          <input type="checkbox" class="cam-grid" data-key="G" checked> grid</label>
      </span>
      <span class="subgroup">
        <label class="field"
               title="show (and fit) only frames at least this bright, in counts above background: a dimmer frame is dropped and the view holds the last bright one. Brightness is measured inside the guess circle when there is one, so draw it on the mode you want to catch. Empty or 0 = show every frame">
          trigger <input type="number" class="cam-trigger" data-key="T" min="0" placeholder="off"></label>
        <button class="cam-auto-trigger" data-key="Shift+T"
                title="watch the video for 5 s, then set the trigger to 90% of the brightest frame seen (brightness as the readout next to it measures it: inside the guess circle when there is one)">auto</button>
        <span class="cam-brightness readout"
              title="live beam brightness, counts above background: mean inside the guess circle's bounding square, or the 99th-percentile pixel when no guess circle is set. 'held' = below the trigger, the view is showing the last frame that passed"></span>
      </span>
      <span class="subgroup">
        <span class="field"
              title="crop the camera to a region: pick edit (the full sensor is shown, with the current ROI on it), drag the rectangle on the image (its handles resize it, its middle moves it), then apply">
          ROI <span class="segmented cam-roi" role="radiogroup">
            <label><input type="radio" name="${roiGroup}" value="none" data-key="Shift+R" aria-label="ROI none"><span>none</span></label>
            <label><input type="radio" name="${roiGroup}" value="edit" data-key="R" aria-label="ROI edit"><span>edit</span></label>
            <label><input type="radio" name="${roiGroup}" value="apply" data-key="A" aria-label="ROI apply"><span>apply</span></label>
          </span></span>
      </span>
      <span class="subgroup">
        <button class="cam-mark" data-key="M" title="add a marker: drag from the circle center to its edge. A list beside the image renames, hides and deletes them">marker ◯</button>
        <button class="cam-mark-clear" data-key="Shift+M" aria-label="delete the marker" title="delete the marker">✕</button>
        <button class="cam-guess" data-key="U" title="drag the fit initial guess: center → (x₀, y₀), radius → σ">guess ◯</button>
        <button class="cam-guess-clear" data-key="Shift+U" aria-label="clear the guess" title="clear the guess circle">✕</button>
      </span>
      <span class="subgroup">
        <button class="cam-copy-figure" data-key="C" title="copy the figure (image, overlays, cross-sections, title) to the clipboard as PNG">copy figure</button>
        <button class="cam-copy-fit" data-key="W" title="copy the fitted beam radii w_minor, w_major (mm) and their ratio w_major / w_minor, tab-separated, to the clipboard">copy w</button>
        <button class="cam-record-fit" data-key="V" title="append the current fit values to the log">record fit values</button>
      </span>
      <span class="subgroup cam-video">
        <select class="cam-video-format" title="MP4: 8-bit video. RAW: full-depth frames, uncompressed">
          <option value="mp4">MP4</option>
          <option value="raw">RAW</option>
        </select>
        <label class="field">fps <input type="number" class="cam-video-fps" min="0.1" max="1000" value="10"></label>
        <label class="field">length <input type="number" class="cam-video-length" min="0.1" max="3600" value="10"><span class="unit">s</span></label>
        <label class="field">bitrate <input type="number" class="cam-video-bitrate" min="0.1" max="1000" value="8"><span class="unit">Mbit/s</span></label>
        <button class="cam-video-toggle">record video</button>
        <span class="cam-video-info readout"></span>
      </span>
      <span class="cam-status status-line"></span>
    </div>
    <div class="cam-info"></div>
    <div class="cam-view"></div>`;

  const status = container.querySelector('.cam-status');
  const info = container.querySelector('.cam-info');
  const view = container.querySelector('.cam-view');

  // ------------------------------------------------------- play/pause/snap
  const buttons = {
    toggle: container.querySelector('.play-toggle'),
    snap: container.querySelector('[data-command="snap"]'),
  };
  let isPlaying = true;

  function setPlaying(playing) {
    isPlaying = playing;
    showPlayToggle(buttons.toggle, playing);
    status.textContent = playing ? 'streaming' : 'paused';
  }
  setPlaying(device.playing ?? true);

  buttons.toggle.onclick = () => {
    const next = !isPlaying;
    sendCommand(device.device_id, next ? 'play' : 'pause')
      .then(() => setPlaying(next)).catch((e) => alert(e.message));
  };
  buttons.snap.onclick = () => sendCommand(device.device_id, 'pause')
    .then(() => { setPlaying(false); return sendCommand(device.device_id, 'snap'); })
    .catch((e) => alert(e.message));


  // ------------------------------------------------------------- settings
  // Number inputs from the adapter's settings schema. Commit on Enter or
  // focus loss; the input then shows the value the hardware accepted
  // (delivered as a 'setting_applied' event). The exposure also gets a dot
  // to drag along a line (log scale: it spans decades) and :2 / ×2 buttons.
  // A read-only setting (the frame rate: the most the camera can do at this
  // exposure and ROI) is text, updated by the same events.
  const DRAGGABLE = new Set(['exposure']);
  const DRAG_SEND_MS = 100; // at most one command per this while dragging
  const settingsSpan = container.querySelector('.cam-settings');
  const settingInputs = {}; // name -> { input, decimals, slider } or { text, decimals }
  // keyboard: the field's key, and the :2 / ×2 keys of the draggable ones
  const SETTING_KEYS = { exposure: 'E', gain: 'Shift+G' };
  const STEP_KEYS = { exposure: ['[', ']'] };
  for (const setting of device.settings ?? []) {
    if (setting.readonly) {
      const label = document.createElement('span');
      label.className = 'field cam-readonly';
      label.textContent = `${setting.label} `;
      label.title = setting.name === 'framerate'
        ? 'the most the camera can do at this exposure and ROI' : '';
      const text = document.createElement('span');
      text.className = 'cam-readonly-value';
      text.textContent = setting.value.toFixed(setting.decimals);
      const unit = document.createElement('span');
      unit.textContent = setting.unit;
      unit.className = 'unit';
      label.append(text, unit);
      settingInputs[setting.name] = { text, decimals: setting.decimals };
      settingsSpan.appendChild(label);
      continue;
    }
    const label = document.createElement('label');
    label.className = 'field';
    label.textContent = `${setting.label}`;
    const input = document.createElement('input');
    input.type = 'number';
    input.min = setting.min;
    input.max = setting.max;
    input.step = setting.decimals ? Math.pow(10, -setting.decimals) : 1;
    input.value = setting.value.toFixed(setting.decimals);
    input.dataset.committed = input.value;
    if (SETTING_KEYS[setting.name]) input.dataset.key = SETTING_KEYS[setting.name];
    input.setAttribute('aria-label', setting.label);
    const unit = document.createElement('span');
    unit.textContent = setting.unit;
    unit.className = 'unit';
    label.appendChild(input);
    label.appendChild(unit);
    const entry = { input, decimals: setting.decimals, slider: null };
    settingInputs[setting.name] = entry;

    const send = (value) => {
      sendCommand(device.device_id, 'set_setting', { name: setting.name, value })
        .catch((e) => { status.textContent = e.message; });
    };
    const commit = () => {
      const value = parseFloat(input.value);
      if (!isFinite(value) || input.value === input.dataset.committed) return;
      input.dataset.committed = input.value;
      send(value);
    };
    input.addEventListener('keydown', (e) => { if (e.key === 'Enter') commit(); });
    input.addEventListener('blur', commit);

    if (!DRAGGABLE.has(setting.name)) {
      settingsSpan.appendChild(label);
      continue;
    }
    const group = document.createElement('span');
    group.className = 'cam-setting';
    group.appendChild(label);
    entry.slider = makeSettingSlider(group, entry, setting, send);
    settingsSpan.appendChild(group);
  }

  // A dot on a line for one setting, with :2 and ×2 buttons around it. The
  // line runs from the setting's min to its current max (which can move).
  function makeSettingSlider(group, entry, setting, send) {
    const { input, decimals } = entry;
    const range = () => [parseFloat(input.min), parseFloat(input.max)];
    const clamp = (v) => { const [lo, hi] = range(); return Math.min(hi, Math.max(lo, v)); };
    const toFrac = (v, [lo, hi]) => {
      if (!(hi > lo)) return 0;
      const f = lo > 0 ? Math.log(v / lo) / Math.log(hi / lo) : (v - lo) / (hi - lo);
      return Math.min(1, Math.max(0, f));
    };
    const fromFrac = (f, [lo, hi]) => (lo > 0 ? lo * Math.pow(hi / lo, f) : lo + f * (hi - lo));

    const half = document.createElement('button');
    half.className = 'cam-step';
    half.textContent = ':2';
    half.title = `halve the ${setting.label}`;
    half.setAttribute('aria-label', `halve the ${setting.label}`);
    if (STEP_KEYS[setting.name]) half.dataset.key = STEP_KEYS[setting.name][0];
    const track = document.createElement('span');
    track.className = 'cam-track';
    track.title = `drag to change the ${setting.label} (log scale)`;
    const dot = document.createElement('span');
    dot.className = 'cam-dot';
    track.appendChild(dot);
    const twice = document.createElement('button');
    twice.className = 'cam-step';
    twice.textContent = '×2';
    twice.title = `double the ${setting.label}`;
    twice.setAttribute('aria-label', `double the ${setting.label}`);
    if (STEP_KEYS[setting.name]) twice.dataset.key = STEP_KEYS[setting.name][1];
    group.append(half, track, twice);

    let dragging = null; // { range, lastSent, pending, timer } while dragging
    const placeDot = (value, r = range()) => {
      dot.style.left = `${100 * toFrac(value, r)}%`;
    };
    placeDot(parseFloat(input.value));

    const setValue = (value) => {
      input.value = clamp(value).toFixed(decimals);
      input.dataset.committed = input.value;
      return parseFloat(input.value);
    };
    const step = (factor) => {
      const current = parseFloat(input.dataset.committed);
      if (!isFinite(current)) return;
      const value = setValue(current * factor);
      placeDot(value);
      send(value);
    };
    half.onclick = () => step(0.5);
    twice.onclick = () => step(2);

    // While dragging, commands go out throttled, and the camera's replies
    // for this setting are ignored until release so the dot doesn't jump
    // back under the pointer. The range is frozen at the press so the scale
    // holds still while dragging.
    const flush = () => {
      if (!dragging) return;
      dragging.timer = null;
      if (dragging.pending == null) return;
      send(dragging.pending);
      dragging.lastSent = performance.now();
      dragging.pending = null;
    };
    const dragTo = (event) => {
      const rect = track.getBoundingClientRect();
      const frac = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
      const value = setValue(fromFrac(frac, dragging.range));
      placeDot(value, dragging.range);
      dragging.pending = value;
      const wait = DRAG_SEND_MS - (performance.now() - dragging.lastSent);
      if (wait <= 0) flush();
      else if (!dragging.timer) dragging.timer = setTimeout(flush, wait);
    };
    track.onpointerdown = (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      track.setPointerCapture(event.pointerId);
      track.classList.add('dragging');
      dragging = { range: range(), lastSent: -Infinity, pending: null, timer: null };
      dragTo(event);
    };
    track.onpointermove = (event) => { if (dragging) dragTo(event); };
    const release = () => {
      if (!dragging) return;
      clearTimeout(dragging.timer);
      // the final position always goes out again: its replies are the ones
      // the box listens to once the drag is over
      const value = parseFloat(input.value);
      dragging = null;
      track.classList.remove('dragging');
      send(value);
    };
    track.onpointerup = release;
    track.onpointercancel = release;

    return {
      get dragging() { return dragging !== null; },
      show(value) { placeDot(value); },
    };
  }

  function showAppliedSetting(name, value) {
    const entry = settingInputs[name];
    if (!entry) return;
    if (entry.text) {
      entry.text.textContent = value.toFixed(entry.decimals);
      return;
    }
    if (entry.slider?.dragging) return;
    entry.input.value = value.toFixed(entry.decimals);
    entry.input.dataset.committed = entry.input.value;
    entry.slider?.show(value);
  }

  // ------------------------------------------- view: canvases and layout
  // Desktop-GUI arrangement: row cross-section strip on top, image below it,
  // column cross-section strip to the right. The strips keep their slots
  // also when the fit is off. Sizes are computed here (not with CSS) so the
  // strips stay exactly aligned with the image axes.
  function makeCanvas(background) {
    const canvas = document.createElement('canvas');
    canvas.style.position = 'absolute';
    if (background) canvas.style.background = background;
    view.appendChild(canvas);
    return canvas;
  }
  const hCanvas = makeCanvas('#14161d');       // row cut, above the image
  const vCanvas = makeCanvas('#14161d');       // column cut, right of image
  const videoCanvas = makeCanvas('#0e1015');
  const overlay = makeCanvas(null);            // ellipses + circles, on top
  overlay.style.touchAction = 'none';
  // the marker list, shown from the first marker on (see "markers" below)
  const markerPanel = document.createElement('div');
  markerPanel.className = 'cam-markers';
  // keyboard: K enters the list (see keyboard.js zones)
  markerPanel.dataset.key = 'K';
  markerPanel.dataset.keyZone = '';
  markerPanel.setAttribute('aria-label', 'marker list');
  markerPanel.style.position = 'absolute';
  markerPanel.hidden = true;
  view.appendChild(markerPanel);

  function place(element, x, y, w, h) {
    element.style.left = `${x}px`;
    element.style.top = `${y}px`;
    element.style.width = `${w}px`;
    element.style.height = `${h}px`;
  }

  function layout() {
    const showMarkers = markerListShown();
    const reserved = showMarkers ? MARKERS_W + GAP : 0;
    const scale = Math.max(Math.min(
      (view.clientWidth - STRIP - GAP - reserved) / sensorW,
      (view.clientHeight - STRIP - GAP) / sensorH), 0.01);
    const w = Math.round(sensorW * scale);
    const h = Math.round(sensorH * scale);
    place(hCanvas, 0, 0, w, STRIP);
    place(videoCanvas, 0, STRIP + GAP, w, h);
    place(overlay, 0, STRIP + GAP, w, h);
    place(vCanvas, w + GAP, STRIP + GAP, STRIP, h);
    hCanvas.width = w; hCanvas.height = STRIP;
    vCanvas.width = STRIP; vCanvas.height = h;
    overlay.width = w; overlay.height = h;
    markerPanel.hidden = !showMarkers;
    if (showMarkers) {
      // MARKERS_W is a minimum: the list runs to the box's edge, so long
      // labels are not clipped
      const x = w + GAP + STRIP + GAP;
      place(markerPanel, x, STRIP + GAP, Math.max(view.clientWidth - x, MARKERS_W), h);
    }
    redrawOverlay();
    drawStrips();
  }
  const resizeObserver = new ResizeObserver(layout);
  resizeObserver.observe(view);

  // --------------------------------------------------------- overlay state
  let fitParams = null;   // last successful fit, sensor px
  let fitCross = null;    // {step, row, col} pixel cuts through the center
  let fitReason = '';
  let comResult = null;   // newest 'com' event (sensor_x/_y: uncropped px), or null
  // [{id, label, x, y, r, visible, color}] in WHOLE-SENSOR px; the server's
  // 'markers' event is the source of truth
  let markers = device.markers ?? [];
  let draftMarker = null; // {x, y, r} current-frame px, while being dragged
  let editRect = null;    // ROI being edited: {x, y, w, h} in current-frame px
  let guess = device.guess
    ? { x: device.guess.x_0, y: device.guess.y_0, r: device.guess.sigma } : null;

  const toCss = (v) => v * overlay.width / sensorW; // aspect is preserved

  function drawCross(ctx, cx, cy, size) {
    ctx.beginPath();
    ctx.moveTo(cx - size, cy); ctx.lineTo(cx + size, cy);
    ctx.moveTo(cx, cy - size); ctx.lineTo(cx, cy + size);
    ctx.stroke();
  }

  function drawCircle(ctx, circle, color, dashed) {
    ctx.strokeStyle = color;
    ctx.setLineDash(dashed ? [6, 4] : []);
    ctx.beginPath();
    ctx.arc(toCss(circle.x), toCss(circle.y), toCss(circle.r), 0, 2 * Math.PI);
    ctx.stroke();
    ctx.setLineDash([]);
    drawCross(ctx, toCss(circle.x), toCss(circle.y), 5);
  }

  function drawGrid(ctx) {
    // spacing in sensor px for GRID_SPACING_MM, centered on the SENSOR so an
    // intersection falls at its middle — a one-pixel offset from dropping the
    // fractional half-cell at either edge doesn't matter here. Anchoring it
    // to the sensor rather than to the image keeps the grid still under the
    // beam when the view is cropped to an ROI.
    if (!pixelMm) return;
    const stepPx = GRID_SPACING_MM / pixelMm;
    ctx.strokeStyle = COLOR_GRID;
    ctx.setLineDash([]);
    ctx.lineWidth = 1;
    const cx = fullW / 2 - (roi ? roi.x : 0);
    const cy = fullH / 2 - (roi ? roi.y : 0);
    ctx.beginPath();
    for (let x = cx; x >= 0; x -= stepPx) { ctx.moveTo(toCss(x), 0); ctx.lineTo(toCss(x), overlay.height); }
    for (let x = cx + stepPx; x <= sensorW; x += stepPx) { ctx.moveTo(toCss(x), 0); ctx.lineTo(toCss(x), overlay.height); }
    for (let y = cy; y >= 0; y -= stepPx) { ctx.moveTo(0, toCss(y)); ctx.lineTo(overlay.width, toCss(y)); }
    for (let y = cy + stepPx; y <= sensorH; y += stepPx) { ctx.moveTo(0, toCss(y)); ctx.lineTo(overlay.width, toCss(y)); }
    ctx.stroke();
  }

  function redrawOverlay() {
    const ctx = overlay.getContext('2d');
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    ctx.lineWidth = 1;
    if (gridCheck.checked) drawGrid(ctx);
    if (fitParams) {
      // thin translucent ellipses at 1 sigma and at the beam radius w = 2 sigma;
      // angle_rad is the major axis from +x toward +y, as canvas rotates
      ctx.strokeStyle = COLOR_ELLIPSE;
      const cx = toCss(fitParams.x_0), cy = toCss(fitParams.y_0);
      for (const k of [1, 2]) {
        ctx.beginPath();
        ctx.ellipse(cx, cy, toCss(k * fitParams.sigma_major),
          toCss(k * fitParams.sigma_minor), fitParams.angle_rad, 0, 2 * Math.PI);
        ctx.stroke();
      }
      drawCross(ctx, cx, cy, 6);
    }
    if (comResult && comResult.valid) {
      // drawn from the sensor position, so a crop since the frame cannot shift it
      const cx = toCss(comResult.sensor_x - (roi ? roi.x : 0));
      const cy = toCss(comResult.sensor_y - (roi ? roi.y : 0));
      ctx.strokeStyle = COLOR_COM;
      ctx.lineWidth = 1.5;
      drawCross(ctx, cx, cy, 9);
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.ellipse(cx, cy, Math.max(toCss(2 * comResult.sigma_x), 1),
        Math.max(toCss(2 * comResult.sigma_y), 1), 0, 0, 2 * Math.PI);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (const m of markers) {
      if (m.visible) drawMarker(ctx, toFrame(m), m.color, m.label);
    }
    if (draftMarker) drawMarker(ctx, draftMarker, nextMarkerColor(), '');
    if (guess) drawCircle(ctx, guess, COLOR_GUESS, true);
    if (editRect) drawEditRect(ctx);
  }

  // The rectangle being edited: everything outside it is dimmed, so what the
  // camera would deliver after Apply ROI is what stays bright.
  function drawEditRect(ctx) {
    const x = toCss(editRect.x), y = toCss(editRect.y);
    const w = toCss(editRect.w), h = toCss(editRect.h);
    ctx.fillStyle = 'rgba(0, 0, 0, 0.45)';
    ctx.fillRect(0, 0, overlay.width, y);
    ctx.fillRect(0, y + h, overlay.width, overlay.height - y - h);
    ctx.fillRect(0, y, x, h);
    ctx.fillRect(x + w, y, overlay.width - x - w, h);
    ctx.strokeStyle = COLOR_ROI;
    ctx.setLineDash([5, 3]);
    ctx.lineWidth = 1;
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
    ctx.fillStyle = COLOR_ROI;
    for (const [hx, hy] of roiHandlePoints(x, y, w, h)) {
      ctx.fillRect(hx - 3, hy - 3, 6, 6);
    }
  }

  // the eight grab points, in the order of ROI_HANDLES
  function roiHandlePoints(x, y, w, h) {
    return [[x, y], [x + w / 2, y], [x + w, y],
            [x, y + h / 2], [x + w, y + h / 2],
            [x, y + h], [x + w / 2, y + h], [x + w, y + h]];
  }

  // ------------------------------------------------- cross-section strips
  function polyline(ctx, points, color) {
    if (!points.length) return;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(points[0][0], points[0][1]);
    for (let i = 1; i < points.length; i++) ctx.lineTo(points[i][0], points[i][1]);
    ctx.stroke();
  }

  function drawStrips() {
    const hCtx = hCanvas.getContext('2d');
    const vCtx = vCanvas.getContext('2d');
    hCtx.clearRect(0, 0, hCanvas.width, hCanvas.height);
    vCtx.clearRect(0, 0, vCanvas.width, vCanvas.height);
    if (!fitParams || !fitCross) return;
    const p = fitParams;
    const step = fitCross.step;
    // data: the image row/column through the fit center
    polyline(hCtx, fitCross.row.map((value, i) =>
      [i * step * hCanvas.width / sensorW,
       hCanvas.height * (1 - value / levelsMax)]), COLOR_DATA);
    polyline(vCtx, fitCross.col.map((value, i) =>
      [vCanvas.width * value / levelsMax,
       i * step * vCanvas.height / sensorH]), COLOR_DATA);
    // analytic cuts of the fitted 2D Gaussian along y = y0 and x = x0
    const sin2 = Math.sin(p.angle_rad) ** 2, cos2 = Math.cos(p.angle_rad) ** 2;
    const a = cos2 / (2 * p.sigma_major ** 2) + sin2 / (2 * p.sigma_minor ** 2);
    const c = sin2 / (2 * p.sigma_major ** 2) + cos2 / (2 * p.sigma_minor ** 2);
    const n = 200;
    const hPoints = [], vPoints = [];
    for (let i = 0; i <= n; i++) {
      const x = i / n * sensorW;
      const hValue = p.offset + p.amplitude * Math.exp(-a * (x - p.x_0) ** 2);
      hPoints.push([x * hCanvas.width / sensorW,
                    hCanvas.height * (1 - hValue / levelsMax)]);
      const y = i / n * sensorH;
      const vValue = p.offset + p.amplitude * Math.exp(-c * (y - p.y_0) ** 2);
      vPoints.push([vCanvas.width * vValue / levelsMax,
                    y * vCanvas.height / sensorH]);
    }
    polyline(hCtx, hPoints, COLOR_FIT_CURVE);
    polyline(vCtx, vPoints, COLOR_FIT_CURVE);
  }

  // -------------------------------------------------------- the info line
  // The fit as a small table: a label over each value. The beam radii and
  // their ratio are what people read across the room, so they are large; the
  // centre, the angle and the fit time follow, small, past a divider. The
  // cells are built once and only their text changes per fit, so the table
  // does not flicker or reflow at the fit rate. Guess, ROI and fit messages
  // stay free text after it.
  const fitTable = document.createElement('div');
  fitTable.className = 'cam-fit-table';
  fitTable.hidden = true;
  // the centre of mass (its own checkbox, independent of the fit) has its own
  // cells at the end; each group shows only while it has a result
  const fitCells = {};
  const groupCells = {fit: [], com: []};
  for (const [key, label, unit, kind, group] of [
    ['minor', 'w_minor', 'mm', 'primary', 'fit'],
    ['major', 'w_major', 'mm', 'primary', 'fit'],
    ['ratio', 'major / minor', '', 'primary', 'fit'],
    ['x', 'x₀', 'px', 'aux first', 'fit'],
    ['y', 'y₀', 'px', 'aux', 'fit'],
    ['angle', 'major axis', '', 'aux', 'fit'],
    ['time', 'fit', 's', 'aux time', 'fit'],
    ['comWidthX', 'spatial std x', 'mm', 'aux', 'com'],
    ['comWidthY', 'spatial std y', 'mm', 'aux', 'com'],
    ['comX', 'CoM x', 'px', 'aux com', 'com'],
    ['comY', 'CoM y', 'px', 'aux com', 'com'],
    ['comStdX', 'time std x', 'px', 'aux', 'com'],
    ['comStdY', 'time std y', 'px', 'aux', 'com'],
  ]) {
    const cell = document.createElement('div');
    cell.className = `cam-fit-cell ${kind}`;
    groupCells[group].push(cell);
    const name = document.createElement('span');
    name.className = 'cam-fit-label';
    name.textContent = label;
    const value = document.createElement('span');
    value.className = 'cam-fit-value';
    const number = document.createElement('span');
    value.append(number);
    if (unit) {
      const unitSpan = document.createElement('span');
      unitSpan.className = 'cam-fit-unit';
      unitSpan.textContent = unit;
      value.append(unitSpan);
    }
    cell.append(name, value);
    fitTable.append(cell);
    fitCells[key] = number;
    if (key.startsWith('comStd')) cell.title = 'how much the centre moved: standard deviation of its position over the last 10 s';
    if (key.startsWith('comWidth')) cell.title = 'how wide the spot is: intensity-weighted standard deviation of its shape (pixels above the cut). The dashed ellipse is 4 of these across';
  }
  const infoAux = document.createElement('span');
  infoAux.className = 'cam-info-aux';
  info.append(fitTable, infoAux);
  // the same information as one line, for the copied figure's title
  let infoSummary = '';

  // The fit (utilities/beam_fit.py) reports the beam along its own axes:
  // w_minor <= w_major, and their ratio (1 = round) is the astigmatism.
  function fitAxes(p) {
    return {minor: p.w_minor * pixelMm, major: p.w_major * pixelMm,
            ratio: p.w_minor > 0 ? p.w_major / p.w_minor : NaN};
  }

  // a number with fixed decimals, or a dash when the fit did not send it (a
  // server still running an older fit) - never an exception that leaves the
  // whole info line unwritten
  function fixed(value, digits, signed = false) {
    if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
    return `${signed && value >= 0 ? '+' : ''}${value.toFixed(digits)}`;
  }

  function updateInfo() {
    const summary = [];
    const showFit = Boolean(fitParams && !fitReason);
    const showCom = Boolean(comResult && comResult.valid);
    // each group's cells stay for as long as its checkbox is on, a failed fit
    // or a frame with no spot only blanking them to dashes: hiding them would
    // collapse the table, and with it shift the image, at every blink of the mode
    const fitCellsOn = fitCheck.checked || showFit;
    const comCellsOn = comCheck.checked || showCom;
    fitTable.hidden = !fitCellsOn && !comCellsOn;
    for (const cell of groupCells.fit) cell.hidden = !fitCellsOn;
    for (const cell of groupCells.com) cell.hidden = !comCellsOn;
    // the divider before the CoM cells only when there are fit cells before it
    groupCells.com[0].classList.toggle('first', fitCellsOn);
    fitCells.comX.textContent = showCom ? fixed(comResult.sensor_x, 2) : '—';
    fitCells.comY.textContent = showCom ? fixed(comResult.sensor_y, 2) : '—';
    fitCells.comStdX.textContent = showCom ? fixed(comResult.std_x, 3) : '—';
    fitCells.comStdY.textContent = showCom ? fixed(comResult.std_y, 3) : '—';
    fitCells.comWidthX.textContent = showCom ? fixed(comResult.sigma_x * pixelMm, 3) : '—';
    fitCells.comWidthY.textContent = showCom ? fixed(comResult.sigma_y * pixelMm, 3) : '—';
    if (!showFit) {
      for (const key of ['minor', 'major', 'ratio', 'x', 'y', 'angle', 'time']) {
        fitCells[key].textContent = '—';
      }
    } else {
      const p = fitParams, w = fitAxes(p);
      const angle = `${fixed(p.major_axis_deg, 1, true)}°`;
      fitCells.minor.textContent = fixed(w.minor, 3);
      fitCells.major.textContent = fixed(w.major, 3);
      fitCells.ratio.textContent = fixed(w.ratio, 3);
      fitCells.x.textContent = fixed(p.x_0, 1);
      fitCells.y.textContent = fixed(p.y_0, 1);
      fitCells.angle.textContent = angle;
      fitCells.time.textContent = fixed(p.time, 2);
      summary.push(`w_minor = ${fixed(w.minor, 3)} mm, w_major = ${fixed(w.major, 3)} mm, `
        + `ratio = ${fixed(w.ratio, 3)}`,
        `x₀ = ${fixed(p.x_0, 1)} px, y₀ = ${fixed(p.y_0, 1)} px, major axis at ${angle}`);
    }
    if (showCom) {
      summary.push(`spatial std = (${fixed(comResult.sigma_x * pixelMm, 3)}, ${fixed(comResult.sigma_y * pixelMm, 3)}) mm, `
        + `ellipse diameters (4 std) = (${fixed(4 * comResult.sigma_x * pixelMm, 3)}, `
        + `${fixed(4 * comResult.sigma_y * pixelMm, 3)}) mm`,
        `CoM = (${fixed(comResult.sensor_x, 2)}, ${fixed(comResult.sensor_y, 2)}) sensor px, `
        + `time std = (${fixed(comResult.std_x, 3)}, ${fixed(comResult.std_y, 3)}) px`);
    }

    const parts = [];
    if (fitReason) parts.push(fitReason);
    // the CoM values are in the table; its flags (saturated, at the edge) and
    // why there is no result stay here as text
    if (comResult && comResult.reason) parts.push(`CoM: ${comResult.reason}`);
    if (guess) {
      parts.push(`guess: (${guess.x.toFixed(0)}, ${guess.y.toFixed(0)}) px, `
        + `σ = ${guess.r.toFixed(1)} px`);
    }
    if (roi) {
      parts.push(`ROI: ${roi.width}×${roi.height} px at (${roi.x}, ${roi.y}) `
        + `of ${fullW}×${fullH}`);
    }
    if (editRect) {
      parts.push(`ROI edit: ${Math.round(editRect.w)}×${Math.round(editRect.h)}`
        + ` px at (${Math.round(editRect.x)}, ${Math.round(editRect.y)})`);
    }
    infoAux.textContent = parts.join('   |   ');
    infoSummary = [...summary, ...parts].join('   |   ');
  }

  // ------------------------------------------------------------------ fit
  const fitCheck = container.querySelector('.cam-fit');
  fitCheck.checked = device.fitting ?? false;
  const fitMarkerButton = container.querySelector('.cam-fit-marker');
  function updateFitMarkerButton() {
    fitMarkerButton.disabled = !fitCheck.checked || !fitParams;
  }
  updateFitMarkerButton();
  fitMarkerButton.onclick = (event) => { event.preventDefault(); addFitMarker(); };
  fitCheck.onchange = () => {
    updateFitMarkerButton();
    sendCommand(device.device_id, fitCheck.checked ? 'fit_on' : 'fit_off')
      .catch((e) => { status.textContent = e.message; });
  };

  // ----------------------------------------------------- centre of mass
  const comCheck = container.querySelector('.cam-com');
  const comCutInput = container.querySelector('.cam-com-cut');
  const comMarkerButton = container.querySelector('.cam-com-marker');
  function updateComMarkerButton() {
    comMarkerButton.disabled = !comCheck.checked || !(comResult && comResult.valid);
  }
  function showComState(enabled, cut) {
    comCheck.checked = enabled;
    if (cut !== undefined && cut !== null) {
      comCutInput.value = Math.round(cut * 100);
      comCutInput.dataset.committed = comCutInput.value;
    }
    if (!enabled && comResult) {
      comResult = null;
      redrawOverlay();
      updateInfo();
    }
    updateComMarkerButton();
  }
  showComState(device.com ?? false, device.com_cut ?? 0);
  comCheck.onchange = () => {
    sendCommand(device.device_id, comCheck.checked ? 'com_on' : 'com_off')
      .catch((e) => { status.textContent = e.message; });
  };
  const commitComCut = () => {
    if (comCutInput.value === comCutInput.dataset.committed) return;
    const percent = parseFloat(comCutInput.value);
    if (!isFinite(percent) || percent < 0 || percent >= 100) {
      comCutInput.value = comCutInput.dataset.committed;
      return;
    }
    comCutInput.dataset.committed = comCutInput.value;
    sendCommand(device.device_id, 'set_com_cut', { value: percent / 100 })
      .catch((e) => { status.textContent = e.message; });
  };
  comCutInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') commitComCut(); });
  comCutInput.addEventListener('blur', commitComCut);
  comMarkerButton.onclick = (event) => { event.preventDefault(); addComMarker(); };

  // grid is a local display preference only (like the marker circle) — not
  // sent to the server, not shared across viewers.
  const gridCheck = container.querySelector('.cam-grid');
  gridCheck.onchange = () => redrawOverlay();

  // The crop changed: the image is a different frame now, so everything drawn
  // in the old frame's pixels is stale. The guess is the exception — the
  // server moves it with the crop and broadcasts it — and the video canvas is
  // cleared so a frame from before the change is not left stretched over the
  // new aspect ratio.
  function applyRoiState(newRoi, shape, full) {
    newRoi = newRoi ?? null;
    // a reattach re-sends the state unchanged: don't throw away the marker
    // and the last fit just because the socket reconnected
    const changed = JSON.stringify(newRoi) !== JSON.stringify(roi);
    roi = newRoi;
    if (shape) [sensorH, sensorW] = shape;
    if (full) [fullH, fullW] = full;
    if (changed || editRect) {
      // 'edit' on an applied ROI clears the crop first, and the rectangle
      // waits for the full frame to arrive: it is the old ROI, now on the
      // whole sensor, ready to be moved or resized
      editRect = !newRoi && pendingEditRect ? pendingEditRect : null;
      pendingEditRect = null;
      roiDrag = null;
      fitParams = null;
      fitCross = null;
      videoCanvas.getContext('2d').clearRect(0, 0, videoCanvas.width,
                                             videoCanvas.height);
    }
    showRoiState();
    layout();          // the frame's aspect ratio moved: re-place the canvases
    updateInfo();
  }

  function clearFitDisplay() {
    fitParams = null;
    updateFitMarkerButton();
    fitCross = null;
    fitReason = '';
    lastBrightness = null;
    paintBrightness();
    redrawOverlay();
    drawStrips();
    updateInfo();
  }

  // --------------------------------------------- fit trigger (blinking beam)
  // Frames dimmer than the threshold are not fitted (the last fit result
  // stays on screen). The live readout blinks with the beam — watch it and
  // set the threshold between the dark and bright values.
  const triggerInput = container.querySelector('.cam-trigger');
  const brightnessSpan = container.querySelector('.cam-brightness');
  let fitThreshold = 0;
  let lastBrightness = null; // newest 'brightness' event value, or null
  let lastHeld = false;      // ... and whether the view is holding a frame

  function paintBrightness() {
    if (lastBrightness === null) {
      brightnessSpan.textContent = '';
      return;
    }
    const holding = lastHeld && fitThreshold > 0;
    brightnessSpan.textContent = lastBrightness.toFixed(0) + (holding ? ' held' : '');
    const above = fitThreshold <= 0 || lastBrightness >= fitThreshold;
    brightnessSpan.style.color = above ? '#52c46a' : 'rgba(224, 85, 85, 0.9)';
  }

  function showThreshold(value) {
    fitThreshold = value;
    triggerInput.value = value > 0 ? value : '';
    triggerInput.dataset.committed = triggerInput.value;
    paintBrightness();
  }
  showThreshold(device.fit_threshold ?? 0);

  const commitTrigger = () => {
    if (triggerInput.value === triggerInput.dataset.committed) return;
    const value = triggerInput.value === '' ? 0 : parseFloat(triggerInput.value);
    if (!isFinite(value) || value < 0) return;
    triggerInput.dataset.committed = triggerInput.value;
    sendCommand(device.device_id, 'set_fit_threshold', { value })
      .catch((e) => { status.textContent = e.message; });
  };
  triggerInput.addEventListener('keydown', (e) => { if (e.key === 'Enter') commitTrigger(); });
  triggerInput.addEventListener('blur', commitTrigger);

  // auto: the server watches every frame for a few seconds and sets the
  // trigger itself; its 'auto_trigger' events drive the button (every viewer's)
  const autoTriggerButton = container.querySelector('.cam-auto-trigger');
  let autoTriggerTimer = null;
  function showAutoTrigger(event) {
    clearTimeout(autoTriggerTimer);
    if (event.state === 'watching') {
      autoTriggerButton.disabled = true;
      autoTriggerButton.textContent = `watching ${event.seconds} s`;
      return;
    }
    autoTriggerButton.disabled = false;
    if (event.state === 'done') {
      autoTriggerButton.textContent = 'set';
      status.textContent = `trigger ${event.value}: ${Math.round(100 * event.fraction)}% of the brightest `
        + `(${event.brightest}) of ${event.frames} frames`;
    } else {
      autoTriggerButton.textContent = 'failed';
      status.textContent = `auto trigger: ${event.message}`;
    }
    autoTriggerTimer = setTimeout(() => { autoTriggerButton.textContent = 'auto'; }, 2000);
  }
  autoTriggerButton.onclick = () => sendCommand(device.device_id, 'auto_trigger')
    .catch((e) => { status.textContent = e.message; });

  // ------------------------------------------------------------------ ROI
  // Three states as radio buttons: no crop, editing the rectangle, cropped.
  // Editing always happens on the full sensor — choosing 'edit' while cropped
  // clears the crop and puts the old ROI back as the rectangle — so a new ROI
  // can be bigger than, or outside, the current one. 'apply' sends the
  // rectangle in current-frame pixels; the server translates it onto the
  // sensor and answers with a 'roi' event carrying the size the hardware
  // snapped to.
  const roiInputs = [...container.querySelectorAll('.cam-roi input')];
  let pendingEditRect = null;   // the ROI to edit once the full frame is back
  const ROI_HANDLES = ['nw', 'n', 'ne', 'w', 'e', 'sw', 's', 'se'];
  const ROI_CURSORS = {nw: 'nwse-resize', n: 'ns-resize', ne: 'nesw-resize',
                       w: 'ew-resize', e: 'ew-resize', sw: 'nesw-resize',
                       s: 'ns-resize', se: 'nwse-resize', move: 'move'};
  let roiDrag = null;     // {handle, start:{x,y}, rect0} while dragging

  function showRoiState() {
    const value = editRect || pendingEditRect ? 'edit' : (roi ? 'apply' : 'none');
    for (const input of roiInputs) input.checked = input.value === value;
    overlay.style.cursor = editRect ? 'crosshair' : (armed ? 'crosshair' : '');
  }

  const onRoiChange = (mode) => {
    if (mode === 'edit') {
      setArmed(null);   // the rectangle owns the pointer while editing
      if (roi) {
        pendingEditRect = {x: roi.x, y: roi.y, w: roi.width, h: roi.height};
        status.textContent = 'showing the full sensor to edit the ROI…';
        sendCommand(device.device_id, 'clear_roi').catch((e) => {
          pendingEditRect = null;
          status.textContent = e.message;
          showRoiState();
        });
        return;   // the 'roi' event brings the full frame and the rectangle
      }
      // start from the middle half of what is on screen; a drag on empty
      // image replaces it outright
      if (!editRect) {
        editRect = {x: sensorW / 4, y: sensorH / 4,
                    w: sensorW / 2, h: sensorH / 2};
      }
      status.textContent = 'drag the rectangle, then choose apply';
    } else if (mode === 'apply') {
      if (!editRect) {
        status.textContent = 'nothing to apply — pick edit and drag a rectangle first';
        showRoiState();
        return;
      }
      sendCommand(device.device_id, 'set_roi',
        {x: Math.round(editRect.x), y: Math.round(editRect.y),
         width: Math.round(editRect.w), height: Math.round(editRect.h)})
        .catch((e) => { status.textContent = e.message; });
      // the 'roi' event does the rest (new frame shape, rectangle cleared)
      return;
    } else {
      editRect = null;
      pendingEditRect = null;
      if (roi) {
        sendCommand(device.device_id, 'clear_roi')
          .catch((e) => { status.textContent = e.message; });
        return;   // again, the 'roi' event finishes it
      }
    }
    redrawOverlay();
    updateInfo();
  };
  for (const input of roiInputs) input.onchange = () => onRoiChange(input.value);

  function roiHandleAt(event) {
    if (!editRect) return null;
    const rect = overlay.getBoundingClientRect();
    const px = (event.clientX - rect.left) * overlay.width / rect.width;
    const py = (event.clientY - rect.top) * overlay.height / rect.height;
    const points = roiHandlePoints(toCss(editRect.x), toCss(editRect.y),
                                   toCss(editRect.w), toCss(editRect.h));
    for (let i = 0; i < points.length; i++) {
      if (Math.abs(px - points[i][0]) <= ROI_HANDLE_PX
          && Math.abs(py - points[i][1]) <= ROI_HANDLE_PX) return ROI_HANDLES[i];
    }
    const inside = px > toCss(editRect.x) && px < toCss(editRect.x + editRect.w)
      && py > toCss(editRect.y) && py < toCss(editRect.y + editRect.h);
    return inside ? 'move' : null;
  }

  function resizeEditRect(handle, rect0, dx, dy) {
    // work in edges, so dragging a handle past the opposite one just flips
    // the rectangle instead of collapsing it
    let left = rect0.x, top = rect0.y;
    let right = rect0.x + rect0.w, bottom = rect0.y + rect0.h;
    if (handle === 'move') {
      left += dx; right += dx; top += dy; bottom += dy;
      const shiftX = Math.min(0, left) + Math.max(0, right - sensorW);
      const shiftY = Math.min(0, top) + Math.max(0, bottom - sensorH);
      left -= shiftX; right -= shiftX; top -= shiftY; bottom -= shiftY;
    } else {
      if (handle.includes('w')) left += dx;
      if (handle.includes('e')) right += dx;
      if (handle.includes('n')) top += dy;
      if (handle.includes('s')) bottom += dy;
    }
    const x0 = Math.max(0, Math.min(left, right));
    const x1 = Math.min(sensorW, Math.max(left, right));
    const y0 = Math.max(0, Math.min(top, bottom));
    const y1 = Math.min(sensorH, Math.max(top, bottom));
    return {x: x0, y: y0, w: Math.max(x1 - x0, ROI_MIN_PX),
            h: Math.max(y1 - y0, ROI_MIN_PX)};
  }

  // -------------------------------------------------------------- circles
  const markButton = container.querySelector('.cam-mark');
  const guessButton = container.querySelector('.cam-guess');
  let armed = null;      // 'marker' | 'guess' — next drag draws this circle
  let dragCenter = null;

  // the armed glow (button.armed in CSS) lights up in each circle's color
  markButton.style.setProperty('--mark', COLOR_MARKER);
  guessButton.style.setProperty('--mark', COLOR_GUESS);
  function setArmed(which) {
    if (which && editRect) {
      // the circles and the ROI rectangle cannot share the pointer: arming
      // one abandons the unapplied rectangle
      editRect = null;
      roiDrag = null;
      showRoiState();
      redrawOverlay();
      updateInfo();
    }
    armed = which;
    markButton.classList.toggle('armed', armed === 'marker');
    guessButton.classList.toggle('armed', armed === 'guess');
    overlay.style.cursor = armed ? 'crosshair' : '';
  }
  markButton.onclick = () => setArmed(armed === 'marker' ? null : 'marker');
  guessButton.onclick = () => setArmed(armed === 'guess' ? null : 'guess');
  const markClearButton = container.querySelector('.cam-mark-clear');
  markClearButton.onclick = () => sendMarkers([]);
  container.querySelector('.cam-guess-clear').onclick = () => {
    guess = null; // the 'guess' broadcast event confirms for all viewers
    redrawOverlay();
    updateInfo();
    sendCommand(device.device_id, 'clear_guess')
      .catch((e) => { status.textContent = e.message; });
  };

  function toSensor(event) {
    const rect = overlay.getBoundingClientRect();
    return { x: (event.clientX - rect.left) / rect.width * sensorW,
             y: (event.clientY - rect.top) / rect.height * sensorH };
  }
  overlay.onpointerdown = (event) => {
    if (editRect) {
      // while the ROI rectangle is being edited it owns the pointer: a grab
      // on a handle resizes, inside moves, anywhere else draws a new one
      overlay.setPointerCapture(event.pointerId);
      const handle = roiHandleAt(event);
      const point = toSensor(event);
      if (handle) {
        roiDrag = {handle, start: point, rect0: {...editRect}};
      } else {
        editRect = {x: point.x, y: point.y, w: ROI_MIN_PX, h: ROI_MIN_PX};
        roiDrag = {handle: 'se', start: point, rect0: {...editRect}};
      }
      event.preventDefault();
      return;
    }
    if (!armed) return;
    overlay.setPointerCapture(event.pointerId);
    dragCenter = toSensor(event);
    event.preventDefault();
  };
  overlay.onpointermove = (event) => {
    if (editRect && !roiDrag) {
      const handle = roiHandleAt(event);
      overlay.style.cursor = handle ? ROI_CURSORS[handle] : 'crosshair';
      return;
    }
    if (roiDrag) {
      const point = toSensor(event);
      editRect = resizeEditRect(roiDrag.handle, roiDrag.rect0,
                                point.x - roiDrag.start.x,
                                point.y - roiDrag.start.y);
      redrawOverlay();
      updateInfo();
      return;
    }
    if (!dragCenter) return;
    const point = toSensor(event);
    const circle = { x: dragCenter.x, y: dragCenter.y,
                     r: Math.hypot(point.x - dragCenter.x, point.y - dragCenter.y) };
    if (armed === 'marker') draftMarker = circle;
    else guess = circle;
    redrawOverlay();
    updateInfo();
  };
  overlay.onpointerup = () => {
    if (roiDrag) {
      roiDrag = null;
      return;
    }
    if (!dragCenter) return;
    const which = armed;
    dragCenter = null;
    setArmed(null);
    if (which === 'marker' && draftMarker) {
      addMarker(draftMarker);
      draftMarker = null;
    }
    if (which === 'guess' && guess) {
      sendCommand(device.device_id, 'set_guess',
        { x_0: guess.x, y_0: guess.y, sigma: Math.max(guess.r, 1) })
        .catch((e) => { status.textContent = e.message; });
    }
  };

  // -------------------------------------------------------------- markers
  // Stored in whole-sensor pixels, drawn in current-frame pixels: the ROI
  // offset is the only difference. Every edit sends the whole list; the
  // server validates it, saves it with the camera and broadcasts it back,
  // and showMarkers() redraws from that.

  function toFrame(m) {
    return {x: m.x - (roi ? roi.x : 0), y: m.y - (roi ? roi.y : 0), r: m.r,
            ellipse: m.ellipse};
  }

  function drawMarker(ctx, circle, color, label) {
    if (circle.ellipse) {
      ctx.strokeStyle = color;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.ellipse(toCss(circle.x), toCss(circle.y), toCss(circle.ellipse.a),
        toCss(circle.ellipse.b), -circle.ellipse.angle, 0, 2 * Math.PI);   // stored negated
      ctx.stroke();
      drawCross(ctx, toCss(circle.x), toCss(circle.y), 5);
    } else drawCircle(ctx, circle, color, false);
    if (!label) return;
    // up and to the right of the circle, where it least covers the beam —
    // or below it when that would run off the top of the image
    const reach = circle.ellipse ? Math.max(circle.ellipse.a, circle.ellipse.b) : circle.r;
    const offset = toCss(reach) * 0.71 + 3;
    const above = toCss(circle.y) - offset;
    ctx.fillStyle = color;
    ctx.font = '11px Consolas, monospace';
    ctx.fillText(label, toCss(circle.x) + offset,
                 above >= 11 ? above : toCss(circle.y) + offset + 9);
  }

  function nextMarkerColor() {
    const used = new Set(markers.map((m) => m.color));
    return MARKER_COLORS.find((c) => !used.has(c))
      ?? MARKER_COLORS[markers.length % MARKER_COLORS.length];
  }

  function nextMarkerLabel() {
    const used = new Set(markers.map((m) => m.label));
    let n = markers.length + 1;
    while (used.has(`M${n}`)) n++;
    return `M${n}`;
  }

  // a new marker opens its name for typing at once (Enter keeps it)
  function addAndRename(marker) {
    sendMarkers([...markers, marker]);
    const row = [...markerPanel.querySelectorAll('.cam-marker-row')]
      .find((r) => r.dataset.markerId === marker.id);
    if (row) editZoneRow(row);
  }

  function addMarker(circle) {
    addAndRename({
      id: `m${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`,
      label: nextMarkerLabel(),
      x: circle.x + (roi ? roi.x : 0),
      y: circle.y + (roi ? roi.y : 0),
      r: circle.r,
      visible: true,
      color: nextMarkerColor(),
    });
  }

  // the current fit as a marker: its 2 std ellipse (= the beam radius w)
  function addFitMarker() {
    if (!fitCheck.checked || !fitParams) return;
    const p = fitParams;
    const a = p.w_major, b = p.w_minor;
    addAndRename({
      id: `m${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`,
      label: nextMarkerLabel(),
      x: p.x_0 + (roi ? roi.x : 0),
      y: p.y_0 + (roi ? roi.y : 0),
      r: (a + b) / 2,
      // stored with the old fit's sign, so markers saved before still draw
      // right: the `a` axis lies at MINUS angle (see drawMarker)
      ellipse: {a, b, angle: -p.angle_rad},
      visible: true,
      color: nextMarkerColor(),
    });
  }

  // the current centre of mass as a marker: a circle of its 2σ moments radius
  function addComMarker() {
    if (!comCheck.checked || !comResult || !comResult.valid) return;
    const c = comResult;
    addAndRename({
      id: `m${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`,
      label: nextMarkerLabel(),
      x: c.sensor_x,
      y: c.sensor_y,
      r: Math.max(c.sigma_x + c.sigma_y, 3),   // = mean of the 2σ semi-axes
      visible: true,
      color: nextMarkerColor(),
    });
  }

  function sendMarkers(list) {
    showMarkers(list);   // at once; the broadcast confirms (or corrects) it
    sendCommand(device.device_id, 'set_markers', {markers: list})
      .catch((e) => { status.textContent = e.message; });
  }

  function markerListShown() { return markers.length >= 1; }

  function showMarkers(list) {
    const wasShown = markerListShown();
    markers = list;
    markClearButton.hidden = markerListShown();  // the list deletes then
    markClearButton.disabled = markers.length === 0;
    renderMarkerList();
    if (markerListShown() !== wasShown) layout();
    redrawOverlay();
    updateInfo();
  }

  const updateMarker = (id, changes) =>
    sendMarkers(markers.map((m) => (m.id === id ? {...m, ...changes} : m)));

  // Rebuilt from scratch on every change — except while a label is being
  // typed, when that would throw the half-typed text away: then it is
  // rebuilt once the field is left.
  let markerListStale = false;
  // set while a file window is open on the lab PC; read by renderMarkerList
  let markerFileBusy = false;
  let markerDialog = null;       // the replace/add pop-up while it is open
  let clearAllArmedUntil = 0;

  function renderMarkerList() {
    const focused = document.activeElement;
    if (markerPanel.contains(focused) && focused.type === 'text') {
      markerListStale = true;
      return;
    }
    markerListStale = false;
    markerPanel.replaceChildren();
    if (!markerListShown()) return;

    const list = document.createElement('div');
    list.className = 'cam-markers-list';
    for (const m of markers) {
      const row = document.createElement('div');
      row.className = 'cam-marker-row';
      row.classList.toggle('is-hidden', !m.visible);
      row.dataset.zoneRow = '';
      row.dataset.markerId = m.id;

      const visible = document.createElement('input');
      visible.type = 'checkbox';
      visible.checked = m.visible;
      visible.title = 'show or hide this marker';
      visible.dataset.rowToggle = '';
      visible.onchange = () => updateMarker(m.id, {visible: visible.checked});

      const dot = document.createElement('span');
      dot.className = 'cam-marker-dot';
      dot.style.borderColor = m.color;

      const label = document.createElement('input');
      label.type = 'text';
      label.className = 'cam-marker-label';
      label.value = m.label;
      label.maxLength = 40;
      label.dataset.rowRename = '';
      label.title = `(${m.x.toFixed(0)}, ${m.y.toFixed(0)}) sensor px, `
        + `r = ${(m.r * pixelMm).toFixed(3)} mm — click to rename`;
      label.onkeydown = (event) => {
        if (event.key === 'Enter') label.blur();
        if (event.key === 'Escape') { label.value = m.label; label.blur(); }
      };
      label.onblur = () => {
        const text = label.value.trim();
        if (text !== m.label) updateMarker(m.id, {label: text});
        else if (markerListStale) renderMarkerList();
      };

      const where = document.createElement('span');
      where.className = 'cam-marker-where';
      where.textContent = `${m.x.toFixed(0)}, ${m.y.toFixed(0)}`;
      where.title = 'center, sensor px';

      const remove = document.createElement('button');
      remove.className = 'cam-marker-delete';
      remove.textContent = '✕';
      remove.title = 'delete this marker';
      remove.dataset.rowDelete = '';
      remove.onclick = () => sendMarkers(markers.filter((x) => x.id !== m.id));

      row.append(visible, dot, label, where, remove);
      list.appendChild(row);
    }

    const footer = document.createElement('div');
    footer.className = 'cam-markers-footer';
    const footerButton = (text, title, onclick, key) => {
      const button = document.createElement('button');
      button.textContent = text;
      button.title = title;
      button.dataset.key = key;
      button.onclick = onclick;
      footer.appendChild(button);
      return button;
    };
    footerButton('all on', 'show every marker',
                 () => sendMarkers(markers.map((m) => ({...m, visible: true}))), 'A');
    footerButton('all off', 'hide every marker',
                 () => sendMarkers(markers.map((m) => ({...m, visible: false}))), 'Z');
    // two clicks, so one stray click cannot wipe a session's markers
    const clearAll = footerButton('clear all', 'delete every marker (click twice)',
      () => {
        if (Date.now() < clearAllArmedUntil) {
          clearAllArmedUntil = 0;
          sendMarkers([]);
          return;
        }
        clearAllArmedUntil = Date.now() + 3000;
        clearAll.textContent = 'sure?';
        clearAll.classList.add('armed');
        setTimeout(() => {
          clearAll.textContent = 'clear all';
          clearAll.classList.remove('armed');
        }, 3000);
      }, 'X');

    // the file windows open on the lab PC, so these wait for them
    const saveButton = footerButton('save…', 'save the markers to a file (a window opens on the lab PC)',
      () => saveMarkers(), 'S');
    const openButton = footerButton('open…', 'load markers from a file, replacing or adding to these (asks first)',
      () => openMarkersDialog(), 'O');
    saveButton.disabled = openButton.disabled = markerFileBusy;

    // two or more markers shown: how far the last one sits from the one before it
    const shown = markers.filter((m) => m.visible);
    const diff = document.createElement('div');
    diff.className = 'cam-markers-diff';
    if (shown.length >= 2) {
      const a = shown[shown.length - 2], b = shown[shown.length - 1];
      const dx = b.x - a.x, dy = b.y - a.y;
      diff.textContent = `diff = (${dx.toFixed(0)}, ${dy.toFixed(0)}) px`;
    }
    diff.hidden = shown.length < 2;

    markerPanel.append(list, diff, footer);
  }
  showMarkers(markers);

  // --------------------------------------------------- marker files (save/open)
  // The server opens Windows' own file window (adapters/file_dialogs.py) and
  // reads or writes the file; the page only says what to do. Opening asks
  // first - replace what is on the camera, or add to it - and only then does
  // the file window appear. A cancelled window changes nothing.

  async function markerFileCommand(name, args, waiting) {
    markerFileBusy = true;
    status.textContent = waiting;
    renderMarkerList();
    try {
      return await sendCommand(device.device_id, name, args);
    } catch (error) {
      status.textContent = error.message;
      return null;
    } finally {
      markerFileBusy = false;
      renderMarkerList();
    }
  }

  const fileName = (path) => path.split(/[\\/]/).pop();

  async function saveMarkers() {
    const result = await markerFileCommand(
      'save_markers', {}, 'choose where to save the markers, in the window on the lab PC…');
    if (!result) return;
    status.textContent = result.path
      ? `saved ${result.count} markers to ${fileName(result.path)}` : '';
  }

  async function loadMarkers(mode) {
    const result = await markerFileCommand(
      'load_markers', { mode }, 'choose the marker file, in the window on the lab PC…');
    if (!result) return;
    status.textContent = result.path
      ? `loaded ${result.count} markers from ${fileName(result.path)} (${mode === 'add' ? 'added' : 'replaced'})`
      : '';
  }

  function closeMarkerDialog() {
    if (markerDialog) markerDialog.remove();
    markerDialog = null;
  }

  function openMarkersDialog() {
    closeMarkerDialog();
    const backdrop = document.createElement('div');
    backdrop.className = 'cam-modal-backdrop';
    const box = document.createElement('div');
    box.className = 'cam-modal';
    const title = document.createElement('h2');
    title.textContent = 'open markers';
    const text = document.createElement('p');
    text.textContent = `There ${markers.length === 1 ? 'is 1 marker' : `are ${markers.length} markers`} on the camera now. `
      + 'The markers in the file should:';
    const actions = document.createElement('div');
    actions.className = 'cam-modal-actions';
    const choice = (label, hint, mode) => {
      const button = document.createElement('button');
      button.textContent = label;
      button.title = hint;
      button.onclick = () => { closeMarkerDialog(); loadMarkers(mode); };
      actions.appendChild(button);
      return button;
    };
    const first = choice('replace the existing ones', 'delete the markers on the camera, then load the file', 'replace');
    choice('be added on top', 'keep the markers on the camera and add the file\'s', 'add');
    const cancel = document.createElement('button');
    cancel.textContent = 'cancel';
    cancel.onclick = closeMarkerDialog;
    actions.appendChild(cancel);
    box.append(title, text, actions);
    backdrop.appendChild(box);
    backdrop.addEventListener('click', (event) => {
      if (event.target === backdrop) closeMarkerDialog();
    });
    backdrop.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') closeMarkerDialog();
    });
    // on the page itself, not in the box: a box can be moved or resized, and
    // a pop-up should centre on the screen whatever the box is doing
    document.body.appendChild(backdrop);
    markerDialog = backdrop;
    first.focus();
  }

  // ------------------------------------------------------ clipboard export
  function composeFigure() {
    // one PNG laid out like the box: title + info line, row cross-section
    // strip, image with overlays, column strip — at on-screen resolution
    const width = overlay.width, height = overlay.height;
    const infoFont = '11px Consolas, monospace';
    const figure = document.createElement('canvas');
    figure.width = width + GAP + STRIP;
    // the info line wraps between its parts, so a narrow image does not cut it
    const measure = figure.getContext('2d');
    measure.font = infoFont;
    const infoLines = [''];
    for (const part of infoSummary.split('   |   ')) {
      const last = infoLines.length - 1;
      const joined = infoLines[last] ? `${infoLines[last]}   |   ${part}` : part;
      if (!infoLines[last] || measure.measureText(joined).width <= figure.width - 8) infoLines[last] = joined;
      else infoLines.push(part);
    }
    const titleHeight = 26 + 14 * infoLines.length;
    figure.height = titleHeight + STRIP + GAP + height;
    const ctx = figure.getContext('2d');
    ctx.fillStyle = '#1a1d26';
    ctx.fillRect(0, 0, figure.width, figure.height);
    ctx.fillStyle = '#e6e8ef';
    ctx.font = 'bold 13px system-ui, sans-serif';
    ctx.fillText(`${device.label} — ${new Date().toLocaleString()}`, 4, 16);
    ctx.fillStyle = '#939aae';
    ctx.font = infoFont;
    infoLines.forEach((line, i) => ctx.fillText(line, 4, 32 + 14 * i));
    ctx.fillStyle = '#14161d';
    ctx.fillRect(0, titleHeight, width, STRIP);
    ctx.fillRect(width + GAP, titleHeight + STRIP + GAP, STRIP, height);
    ctx.drawImage(hCanvas, 0, titleHeight);
    ctx.drawImage(videoCanvas, 0, titleHeight + STRIP + GAP, width, height);
    ctx.drawImage(overlay, 0, titleHeight + STRIP + GAP);
    ctx.drawImage(vCanvas, width + GAP, titleHeight + STRIP + GAP);
    return figure;
  }

  function downloadBlob(blob) {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    link.download = `${device.device_id.replace(/[^\w-]+/g, '_')}_${stamp}.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  }

  container.querySelector('.cam-copy-figure').onclick = async () => {
    const blob = await new Promise((resolve) =>
      composeFigure().toBlob(resolve, 'image/png'));
    try {
      // image clipboard needs a secure context (localhost or https)
      await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
      status.textContent = 'figure copied to clipboard';
    } catch {
      downloadBlob(blob);
      status.textContent = 'clipboard unavailable here — saved as PNG file instead';
    }
  };

  container.querySelector('.cam-copy-fit').onclick = async () => {
    if (!fitParams) {
      status.textContent = 'no fit result to copy — enable the fit first';
      return;
    }
    const w = fitAxes(fitParams);
    const text = `${fixed(w.minor, 4)}\t${fixed(w.major, 4)}\t${fixed(w.ratio, 4)}`;
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // http from another computer: fall back to the legacy copy command
      const scratch = document.createElement('textarea');
      scratch.value = text;
      document.body.appendChild(scratch);
      scratch.select();
      document.execCommand('copy');
      scratch.remove();
    }
    status.textContent = `copied: w_minor, w_major [mm], ratio = ${text.replaceAll('\t', ', ')}`;
  };

  container.querySelector('.cam-record-fit').onclick = () => {
    if (!fitParams) {
      status.textContent = 'no fit result to record — enable the fit first';
      return;
    }
    const p = fitParams, w = fitAxes(p);
    const text = `${device.label}: x0=${fixed(p.x_0, 1)} px, y0=${fixed(p.y_0, 1)} px, `
      + `w_minor=${fixed(w.minor, 3)} mm, w_major=${fixed(w.major, 3)} mm, `
      + `ratio=${fixed(w.ratio, 3)}, `
      + `major axis at ${fixed(p.major_axis_deg, 1)} deg`;
    logEntry(text);
    status.textContent = 'recorded fit values to the log';
  };

  // ------------------------------------------------------- video recording
  // Files are written by the server, on its own PC (adapters/camera_video.py).
  const video = {
    format: container.querySelector('.cam-video-format'),
    fps: container.querySelector('.cam-video-fps'),
    length: container.querySelector('.cam-video-length'),
    bitrate: container.querySelector('.cam-video-bitrate'),
    toggle: container.querySelector('.cam-video-toggle'),
    info: container.querySelector('.cam-video-info'),
  };
  let videoRecording = false;
  const megabytes = (n) => (n >= 1e9 ? `${(n / 1e9).toFixed(2)} GB` : `${(n / 1e6).toFixed(1)} MB`);

  function showVideoEstimate() {
    const raw = video.format.value === 'raw';
    video.bitrate.disabled = videoRecording || raw || !device.video_bitrate;
    if (videoRecording) return;
    const seconds = parseFloat(video.length.value);
    let bytes = null;
    if (raw) {
      bytes = sensorW * sensorH * (levelsMax > 255 ? 2 : 1) * parseFloat(video.fps.value) * seconds;
    } else if (device.video_bitrate) {
      bytes = parseFloat(video.bitrate.value) * 1e6 / 8 * seconds;
    }
    if (bytes === null) video.info.textContent = 'size unknown (no bitrate control)';
    else if (isFinite(bytes)) {
      video.info.textContent = `≈ ${megabytes(bytes)}`
        + (bytes > device.video_free_bytes ? ' (not enough disk space)' : '');
    }
  }

  function showVideo(event) {
    videoRecording = event.recording;
    video.toggle.textContent = videoRecording ? 'stop video' : 'record video';
    for (const element of [video.format, video.fps, video.length]) element.disabled = videoRecording;
    showVideoEstimate();
    if (videoRecording) {
      video.info.textContent = `● ${event.elapsed_s.toFixed(0)} / ${event.duration_s} s, `
        + megabytes(event.size_bytes);
    } else if (event.path) {
      video.info.textContent = `saved ${megabytes(event.size_bytes)}`
        + (event.message ? ` (${event.message})` : '');
      video.info.title = event.path;
      status.textContent = `video: ${event.path}`;
    }
  }

  for (const element of [video.format, video.fps, video.length, video.bitrate]) {
    element.addEventListener('input', showVideoEstimate);
  }
  video.toggle.onclick = () => {
    const request = videoRecording
      ? sendCommand(device.device_id, 'video_stop')
      : sendCommand(device.device_id, 'video_start', {
        format: video.format.value,
        fps: parseFloat(video.fps.value),
        duration_s: parseFloat(video.length.value),
        bitrate_mbps: parseFloat(video.bitrate.value),
      });
    request.catch((e) => { status.textContent = e.message; });
  };
  showVideoEstimate();
  if (device.video?.recording) showVideo(device.video);

  // ----------------------------------------------------------- the stream
  const stream = connectDeviceStream({
    deviceId: device.device_id,
    status,
    onEvent(event) {
      if (event.type === 'status') setPlaying(event.playing);
      else if (event.type === 'video') showVideo(event);
      else if (event.type === 'setting_applied') {
        showAppliedSetting(event.name, event.value);
      }
      else if (event.type === 'fit_status') {
        fitCheck.checked = event.enabled;
        if (!event.enabled) clearFitDisplay();
        updateFitMarkerButton();
        updateInfo();  // the fit cells come and go with the checkbox
      } else if (event.type === 'fit') {
        // the server also fits for others (the analysis box, the aligner)
        // while this box's checkbox is off: shown only when it is on
        if (!fitCheck.checked) return;
        if (event.success) {
          fitParams = event.params;
          fitCross = event.cross ?? null;
          fitReason = '';
        } else {
          fitParams = null;
          fitCross = null;
          fitReason = `fit: ${event.reason}`;
        }
        updateFitMarkerButton();
        redrawOverlay();
        drawStrips();
        updateInfo();
      } else if (event.type === 'com_status') {
        showComState(event.enabled, event.cut);
        updateInfo();  // the CoM cells come and go with the checkbox
      } else if (event.type === 'com') {
        if (comCheck.checked) {
          comResult = event;
          updateComMarkerButton();
          redrawOverlay();
          updateInfo();
        }
      } else if (event.type === 'guess') {
        guess = event.guess
          ? { x: event.guess.x_0, y: event.guess.y_0, r: event.guess.sigma } : null;
        redrawOverlay();
        updateInfo();
      } else if (event.type === 'markers') {
        showMarkers(event.markers);
      } else if (event.type === 'roi') {
        applyRoiState(event.roi, event.sensor_shape, event.sensor_full);
        showVideoEstimate();   // the RAW size depends on the frame size
        status.textContent = event.roi
          ? `ROI ${event.roi.width}×${event.roi.height} applied`
          : (editRect ? 'drag the rectangle, then choose apply' : 'ROI cleared');
      } else if (event.type === 'brightness') {
        lastBrightness = event.value;
        lastHeld = event.held ?? false;
        paintBrightness();
      } else if (event.type === 'fit_threshold') {
        showThreshold(event.value);
      } else if (event.type === 'auto_trigger') {
        showAutoTrigger(event);
      } else if (event.type === 'error') {
        status.textContent = `error: ${event.message}`;
      }
    },
    async onFrame(blob) {
      const bitmap = await createImageBitmap(blob);
      if (videoCanvas.width !== bitmap.width || videoCanvas.height !== bitmap.height) {
        videoCanvas.width = bitmap.width;
        videoCanvas.height = bitmap.height;
      }
      videoCanvas.getContext('2d').drawImage(bitmap, 0, 0);
      bitmap.close();
    },
    onReattach(describe) {
      setPlaying(describe.playing ?? true);
      // the crop may have changed while this viewer was offline
      applyRoiState(describe.roi, describe.sensor_shape, describe.sensor_full);
      fitCheck.checked = describe.fitting ?? false;
      if (!fitCheck.checked) clearFitDisplay();
      guess = describe.guess
        ? { x: describe.guess.x_0, y: describe.guess.y_0, r: describe.guess.sigma } : null;
      showThreshold(describe.fit_threshold ?? 0);
      showComState(describe.com ?? false, describe.com_cut ?? 0);
      showMarkers(describe.markers ?? []);
      for (const setting of describe.settings ?? []) {
        showAppliedSetting(setting.name, setting.value);
      }
      redrawOverlay();
      updateInfo();
      if (describe.video) showVideo(describe.video);
    },
  });

  showRoiState();
  updateInfo();

  return function cleanup() {
    stream.close();
    closeMarkerDialog();
    resizeObserver.disconnect();
  };
}
