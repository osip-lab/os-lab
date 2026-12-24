// Canvas logic: the grid of device boxes, the "+ add device" flow, and the
// lifecycle of each box. Device-specific UI lives in boxes/*.js — this file
// only maps device types to their box renderers.

import { createCameraBox } from './boxes/camera.js';
import { createPicoScopeBox } from './boxes/picoscope.js';
import { createRigolDGBox } from './boxes/rigol_dg.js';
import { createMotionAxesBox } from './boxes/motion_axes.js';
import { createAlignerBox } from './boxes/aligner.js';
import { createAnalysisBox } from './boxes/analysis.js';
import { createSyncedPipelineBox } from './boxes/synced_pipeline.js';
import { initLogger, openLogger, toggleLogger } from './boxes/logger.js';
import { initIdle } from './boxes/idle.js';
import { initKeyboard, registerGlobalKey, toggleHelp } from './keyboard.js';

const BOX_RENDERERS = {
  dummy_camera: createCameraBox,
  basler_camera: createCameraBox,
  ximea_camera: createCameraBox,
  rigol_dg: createRigolDGBox,
  motion_axes: createMotionAxesBox,
  aligner: createAlignerBox,
  analysis: createAnalysisBox,
  picoscope: createPicoScopeBox,
  synced_pipeline: createSyncedPipelineBox,
};

// ?box=<device_id> turns this page into a satellite window showing just that
// one box, so an instrument can sit on another screen - see openSatellite().
const SATELLITE_ID = new URLSearchParams(location.search).get('box');
document.body.classList.toggle('satellite', SATELLITE_ID !== null);

const grid = SATELLITE_ID !== null ? null : GridStack.init({
  cellHeight: 90,
  margin: 8,
  // Compact: boxes rise to fill gaps. With float the grid grew without end
  // when a box was dragged to the bottom edge (auto-scroll -> more room -> ...).
  float: false,
  handle: '.box-header',
});

initLogger();
initKeyboard();
registerGlobalKey('Shift+L', 'open / close the log', toggleLogger);
document.getElementById('keys-help').onclick = toggleHelp;
// works whatever box is focused, satellite windows included: during a grid scan
// the signal being watched is usually in another box than the aligner
registerGlobalKey('B', 'aligner: record where the controls are now', async () => {
  try {
    const { state } = await sendCommand('aligner:main', 'record_state');
    toast(`state ${state.id} recorded`);
  } catch (error) {
    toast(`no state recorded: ${error.message}`, true);
  }
});

// ------------------------------------------------------------------ layout
// Where each box sat, kept by the server (layout.json) so the next session
// brings the dashboard back as it was. Saved positions are fetched once before
// the boxes are built, and every change of the grid is sent back, debounced.
let savedBoxes = {};
let boxNames = {};   // device_id -> the free-text name next to the box title

// The editable name to the right of a box's title ("near camera"). Saved on
// Enter / leaving the field; Esc restores the saved name.
function nameField(deviceId) {
  const input = document.createElement('input');
  input.className = 'box-name';
  input.type = 'text';
  input.placeholder = 'name';
  input.spellcheck = false;
  input.title = 'a free-text name for this box';
  input.value = boxNames[deviceId] ?? '';
  input.onkeydown = (event) => {
    if (event.key === 'Enter') input.blur();
    if (event.key === 'Escape') input.value = boxNames[deviceId] ?? '';
  };
  input.onchange = async () => {
    try {
      const saved = await api('/api/layout/names', {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ device_id: deviceId, name: input.value }),
      });
      boxNames[deviceId] = saved.name;
      input.value = saved.name;
    } catch (error) {
      console.warn('saving the box name failed:', error);
    }
  };
  return input;
}
const SAVE_LAYOUT_MS = 400;
let saveTimer = null;

function saveLayout() {
  if (!grid) return;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    const boxes = {};
    for (const node of grid.engine.nodes) {
      const id = node.el?.dataset.deviceId;
      if (id) boxes[id] = { x: node.x, y: node.y, w: node.w, h: node.h };
    }
    if (!Object.keys(boxes).length) return;
    Object.assign(savedBoxes, boxes);   // a box closed and re-added meanwhile
    fetch('/api/layout/boxes', {
      method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ boxes }),
    }).catch(() => { /* a layout that is not saved costs nothing but the layout */ });
  }, SAVE_LAYOUT_MS);
}
if (grid) grid.on('change', saveLayout);

// ------------------------------------------------------------ theme toggle
// Ultra-dark is applied in index.html before first paint; this only flips it.
const themeToggle = document.getElementById('theme-toggle');
function syncThemeToggle() {
  themeToggle.classList.toggle('lit', document.documentElement.dataset.theme === 'ultra-dark');
}
themeToggle.onclick = () => {
  const root = document.documentElement;
  if (root.dataset.theme === 'ultra-dark') delete root.dataset.theme;
  else root.dataset.theme = 'ultra-dark';
  try { localStorage.setItem('kalishlot-theme', root.dataset.theme ?? ''); } catch { /* not persisted */ }
  syncThemeToggle();
};
syncThemeToggle();

// ------------------------------------------------------- page screenshot
// The visible part of the dashboard, as on screen, to the clipboard as PNG.
// html-to-image (vendor/) has the browser itself draw a copy of the page, so
// every CSS rule, the theme and the canvases come out as they look. The copy
// is drawn whole and unscrolled, so two pieces are cut out of it: the
// scrolled-to window, then the sticky header pasted back over its top.
const screenshotButton = document.getElementById('screenshot');

async function renderViewport() {
  const body = document.body;
  const full = await htmlToImage.toCanvas(body, {
    width: body.scrollWidth,
    height: body.scrollHeight,
    pixelRatio: window.devicePixelRatio || 1,
  });
  const ratio = full.width / body.scrollWidth;
  const width = document.documentElement.clientWidth;
  const height = document.documentElement.clientHeight;
  const shot = document.createElement('canvas');
  shot.width = Math.round(width * ratio);
  shot.height = Math.round(height * ratio);
  const ctx = shot.getContext('2d');
  ctx.drawImage(full, window.scrollX * ratio, window.scrollY * ratio,
                shot.width, shot.height, 0, 0, shot.width, shot.height);
  const header = document.querySelector('header');
  if (header && getComputedStyle(header).display !== 'none') {
    const top = header.getBoundingClientRect().top;
    const h = header.offsetHeight * ratio;
    ctx.drawImage(full, window.scrollX * ratio, 0, shot.width, h,
                  0, top * ratio, shot.width, h);
  }
  return new Promise((resolve) => shot.toBlob(resolve, 'image/png'));
}

// One box as on screen - its header and everything in it - drawn the same
// way, but only that element.
async function renderElement(element) {
  const shot = await htmlToImage.toCanvas(element, {
    pixelRatio: window.devicePixelRatio || 1,
  });
  return new Promise((resolve) => shot.toBlob(resolve, 'image/png'));
}

// The PNG a render is making, to the clipboard; where there is no image
// clipboard (it needs localhost or https), to a file named <stem>_<time>.png.
// Call it in the click itself, with the render's promise: the render takes
// longer than the browser keeps the click's permission to write the clipboard.
// A write that never settles (seen when the page had no click to go by)
// counts as failed CLIPBOARD_WAIT_MS after the picture is ready.
const CLIPBOARD_WAIT_MS = 3000;
async function copyPng(blob, stem) {
  try {
    const written = navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
    const stuck = Promise.resolve(blob).then(() => new Promise((_, reject) => {
      setTimeout(() => reject(new Error('clipboard did not answer')), CLIPBOARD_WAIT_MS);
    }));
    await Promise.race([written, stuck]);
    return 'copied';
  } catch {
    const link = document.createElement('a');
    link.href = URL.createObjectURL(await blob);
    const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    link.download = `${stem}_${stamp}.png`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
    return 'saved as file';
  }
}

// A button that copies a picture: its label says how it went for 2 s.
// Busy is a flag, not .disabled: a disabled button would be in the picture.
function pictureButton(button, render, stem) {
  const label = button.textContent;
  let busy = false;
  button.onclick = async () => {
    if (busy) return;
    busy = true;
    let outcome;
    try {
      outcome = await copyPng(render(), stem());
    } catch (error) {
      console.error('picture failed', error);
      outcome = 'failed';
    } finally {
      busy = false;
    }
    button.textContent = outcome;
    setTimeout(() => { button.textContent = label; }, 2000);
  };
}

pictureButton(screenshotButton, renderViewport, () => 'dashboard');

// a file name from what the box is called on screen
const fileStem = (text) => (text || 'box').trim().replace(/[^\w.-]+/g, '_').slice(0, 60);
function boxStem(content, device) {
  const name = content.querySelector('.box-name')?.value;
  return fileStem(name || device.label);
}

const openBoxes = new Map(); // device_id -> { element, cleanup }

// ------------------------------------------------------------- API helpers
async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail; } catch { /* keep statusText */ }
    throw new Error(detail);
  }
  return response.json();
}

export function sendCommand(deviceId, name, args = {}) {
  return api(`/api/devices/${encodeURIComponent(deviceId)}/command`, {
    method: 'POST',
    body: JSON.stringify({ name, args }),
  });
}

// A short note over the page, for an action whose own box may be out of sight.
function toast(text, warn = false) {
  document.querySelector('.toast')?.remove();
  const note = document.createElement('div');
  note.className = 'toast' + (warn ? ' warn' : '');
  note.textContent = text;
  document.body.appendChild(note);
  setTimeout(() => note.remove(), warn ? 5000 : 1800);
}

// ------------------------------------------------------------------- modal
const backdrop = document.getElementById('modal-backdrop');
const modalTitle = document.getElementById('modal-title');
const modalChoices = document.getElementById('modal-choices');
document.getElementById('modal-cancel').onclick = () => closeModal();
backdrop.onclick = (event) => { if (event.target === backdrop) closeModal(); };

// keyboard: Esc cancels, ↑ ↓ move between the choices, Enter takes one
backdrop.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') { closeModal(); event.preventDefault(); return; }
  if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
  const buttons = [...backdrop.querySelectorAll('button')];
  const at = buttons.indexOf(document.activeElement);
  const next = (at + (event.key === 'ArrowDown' ? 1 : -1) + buttons.length) % buttons.length;
  buttons[next]?.focus();
  event.preventDefault();
});

let modalResolve = null;
function closeModal(value = null) {
  backdrop.hidden = true;
  if (modalResolve) { modalResolve(value); modalResolve = null; }
}

// Show a list of choices; resolves with the chosen item's value or null.
function askChoice(title, choices) {
  modalTitle.textContent = title;
  modalChoices.innerHTML = '';
  for (const choice of choices) {
    const button = document.createElement('button');
    button.className = 'choice';
    button.textContent = choice.label;
    button.onclick = () => closeModal(choice.value);
    modalChoices.appendChild(button);
  }
  modalChoices.querySelector('button')?.focus();
  if (choices.length === 0) {
    const note = document.createElement('p');
    note.textContent = 'nothing available';
    modalChoices.appendChild(note);
  }
  backdrop.hidden = false;
  return new Promise((resolve) => { modalResolve = resolve; });
}

// -------------------------------------------------------------- + add flow
document.getElementById('add-device').onclick = async () => {
  try {
    const types = await api('/api/device-types');
    const type = await askChoice('Choose device type',
      types.map((t) => ({ label: t.display_name, value: t.type })));
    if (!type) return;

    const available = await api(`/api/device-types/${type}/available`);
    const address = await askChoice('Choose device',
      available.map((d) => ({ label: d.label, value: d.address })));
    if (!address) return;

    const device = await api('/api/devices', {
      method: 'POST',
      body: JSON.stringify({ type, address }),
    });
    if (openBoxes.has(device.device_id)) {
      alert('this device already has a box on the canvas');
      return;
    }
    addBox(device);
  } catch (error) {
    alert(`could not add device:\n${error.message}`);
  }
};

// ---------------------------------------------------------------- box life
function addBox(device) {
  const element = document.createElement('div');
  element.className = 'grid-stack-item';
  element.innerHTML = `
    <div class="grid-stack-item-content">
      <div class="box-header">
        <span class="box-title"></span>
        <button class="box-capture" data-key="Shift+C" title="copy a picture of this box to the clipboard as PNG">capture</button>
        <button class="box-log" data-key="Shift+L" title="open log">log</button>
        <button class="box-window" data-key="Shift+W" title="open in its own window (to move it to another screen)">⧉</button>
        <button class="box-close" data-key="Shift+X" title="close device and remove box">✕</button>
      </div>
      <div class="box-body"></div>
    </div>`;
  element.querySelector('.box-title').textContent = device.label;
  element.querySelector('.box-title').after(nameField(device.device_id));
  element.querySelector('.box-log').onclick = () => openLogger();
  element.querySelector('.box-window').onclick = () => openSatellite(device, element);
  const content = element.querySelector('.grid-stack-item-content');
  pictureButton(element.querySelector('.box-capture'),
                () => renderElement(content), () => boxStem(content, device));

  element.dataset.deviceId = device.device_id;
  document.querySelector('.grid-stack').appendChild(element);
  grid.makeWidget(element, { w: 5, h: 6, ...(savedBoxes[device.device_id] ?? {}) });
  saveLayout();

  const body = element.querySelector('.box-body');
  const renderer = BOX_RENDERERS[device.type];
  const cleanup = renderer
    ? renderer(device, body, sendCommand)
    : (() => { body.textContent = `no renderer for device type ${device.type}`; return () => {}; })();

  openBoxes.set(device.device_id, { element, cleanup });

  element.querySelector('.box-close').onclick = async (event) => {
    // a click from the keyboard (detail 0) asks first: one stray key press
    // should not close a device
    if (event.detail === 0 && !confirm(`Close ${device.label}?`)) return;
    removeBox(device.device_id);
    try {
      await api(`/api/devices/${encodeURIComponent(device.device_id)}`, { method: 'DELETE' });
    } catch (error) {
      console.warn('closing device failed:', error);
    }
  };
}

// ------------------------------------------------------- satellite windows
// A box cannot leave the browser window it is drawn in, so "pop out" opens a
// second window of this same page that draws only that box. Nothing is handed
// over: the device belongs to the server, and the satellite attaches to it as
// one more viewer, exactly as a second browser tab would. The box in the grid
// stays live too. The window's name is per device, so pressing the button
// again focuses the open one instead of making another.
function openSatellite(device, element) {
  const { width, height } = element.getBoundingClientRect();
  const name = `kalishlot-${device.device_id.replace(/\W/g, '_')}`;
  const url = `/?box=${encodeURIComponent(device.device_id)}`;
  const features = `popup=yes,width=${Math.round(width)},height=${Math.round(height)}`;
  const opened = window.open(url, name, features);
  if (!opened) {
    alert('the browser blocked the new window - allow pop-ups for this page');
    return;
  }
  opened.focus();
}

// The satellite page: one box, filling the window.
function showSatelliteNote(text) {
  const holder = document.querySelector('.grid-stack');
  holder.className = 'satellite-note';
  holder.textContent = text;
}

async function runSatellite(deviceId) {
  document.title = 'Kalishlot';
  const holder = document.querySelector('.grid-stack');
  const say = (text) => { holder.textContent = text; holder.className = 'satellite-note'; };
  let device;
  try {
    const open = await api('/api/devices');
    device = open.find((d) => d.device_id === deviceId);
    if (!device) {     // lent to a script: the box waits for it, as in the grid
      const loan = (await api('/api/loans')).find((l) => l.device_id === deviceId);
      if (loan) device = { ...loan.describe, device_id: deviceId };
    }
  } catch (error) {
    say(`server unreachable: ${error.message}`);
    return;
  }
  if (!device) {
    say(`${deviceId} is not open - open it in the dashboard first`);
    return;
  }
  document.title = `${device.label} - Kalishlot`;
  holder.className = 'satellite-box';
  holder.innerHTML = `
    <div class="grid-stack-item-content">
      <div class="box-header">
        <span class="box-title"></span>
        <button class="box-capture" title="copy a picture of this box to the clipboard as PNG">capture</button>
        <button class="box-log" title="open log">log</button>
        <button class="box-close" title="close this window (the device stays open)">✕</button>
      </div>
      <div class="box-body"></div>
    </div>`;
  holder.querySelector('.box-title').textContent = device.label;
  try { boxNames = (await api('/api/layout')).names ?? {}; } catch { boxNames = {}; }
  holder.querySelector('.box-title').after(nameField(device.device_id));
  holder.querySelector('.box-log').onclick = () => openLogger();
  const content = holder.querySelector('.grid-stack-item-content');
  pictureButton(holder.querySelector('.box-capture'),
                () => renderElement(content), () => boxStem(content, device));
  holder.querySelector('.box-close').onclick = () => window.close();
  const body = holder.querySelector('.box-body');
  const renderer = BOX_RENDERERS[device.type];
  if (renderer) renderer(device, body, sendCommand);
  else body.textContent = `no renderer for device type ${device.type}`;
}

function removeBox(deviceId) {
  const box = openBoxes.get(deviceId);
  if (!box) return;
  openBoxes.delete(deviceId);
  try { box.cleanup(); } catch { /* box already dead */ }
  grid.removeWidget(box.element);
}

// -------------------------------------------- re-attach on load / status
async function reattachOpenDevices() {
  const status = document.getElementById('server-status');
  try {
    try {
      const saved = await api('/api/layout');
      savedBoxes = saved.boxes ?? {};
      boxNames = saved.names ?? {};
    } catch { savedBoxes = {}; boxNames = {}; }
    const open = await api('/api/devices');
    for (const device of open) addBox(device);
    // devices lent to a script get their box too, built from the state they
    // had when lent; it waits and re-attaches once they are returned
    const loans = await api('/api/loans');
    for (const loan of loans) addBox({ ...loan.describe, device_id: loan.device_id });
    status.textContent = open.length
      ? `re-attached to ${open.length} running device(s)` : '';
  } catch (error) {
    status.textContent = `server unreachable: ${error.message}`;
  }
}

if (SATELLITE_ID === null) reattachOpenDevices();
else runSatellite(SATELLITE_ID);

// the idle watchdog closes the devices server-side; drop their boxes too, so
// the canvas is not left full of boxes pointing at nothing
initIdle({
  onDisconnected(deviceIds) {
    if (SATELLITE_ID !== null) {
      if (deviceIds.includes(SATELLITE_ID)) {
        showSatelliteNote('idle timeout - the device was disconnected');
      }
      return;
    }
    for (const deviceId of deviceIds) removeBox(deviceId);
    document.getElementById('server-status').textContent =
      `idle timeout — disconnected ${deviceIds.length} device(s)`;
  },
});
