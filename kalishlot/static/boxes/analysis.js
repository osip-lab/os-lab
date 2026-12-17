// Analysis box: numbers of the other boxes on one chart against time
// (adapters/analysis.py). Each row picks an open box and one of its quantities;
// the server records them all and sends the whole window a few times a second,
// so this box only draws. The setup (rows, window, fixed y limits) lives on the
// server and persists; every edit is sent as set_setup.
//
// Y axes go by unit: the first unit among the shown rows gets the left axis,
// the second the right one; a row with a third unit is not drawn (its row says
// so). A gap in a line is a real gap (failed fit, closed box), never a zero.
// "Freeze" stops redrawing in this window only; the recording goes on.
// Returns a cleanup function that closes the socket.

import { connectDeviceStream } from './stream.js';

const UNIT_LABEL = { um: 'µm', ratio: 'ratio', counts: 'counts', deg: '°' };
const unitLabel = (unit) => UNIT_LABEL[unit] ?? unit ?? '';
const fmt = (v) => (v === null || v === undefined || !isFinite(v))
  ? '—' : parseFloat(Number(v).toPrecision(5)).toString();
const newId = () => `r${Date.now().toString(36)}${Math.random().toString(36).slice(2, 5)}`;

const axisStyle = {
  stroke: '#9aa1b5',
  font: '11px Consolas, monospace',
  grid: { stroke: '#252a38' },
  ticks: { stroke: '#2e3342' },
};

// as many decimals as the tick spacing needs (see picoscope.js)
function tickValues(u, splits, axisIndex, space, incr) {
  const decimals = Math.max(0, -Math.floor(Math.log10(incr) + 1e-9));
  return splits.map((v) => (v == null ? '' : (Math.abs(v) < incr / 2 ? 0 : v).toFixed(decimals)));
}
function tickAxisSize(u, values) {
  const longest = Math.max(0, ...(values ?? []).map((v) => String(v).length));
  return Math.max(50, Math.ceil(longest * 6.5) + 20);
}

export function createAnalysisBox(device, container, sendCommand) {
  container.innerHTML = `
    <div class="toolbar">
      <button class="an-add primary" title="add a line: pick a box, then what to plot from it">+ line</button>
      <label class="field" title="how far back the chart reaches">window <select class="an-window"></select></label>
      <button class="an-freeze" title="stop redrawing in this window (the recording goes on)">Freeze</button>
      <button class="an-clear" title="forget everything recorded so far">Clear</button>
      <button class="an-export" title="download the window as CSV, at full recorded resolution">Export CSV</button>
    </div>
    <table class="an-rows"><tbody></tbody></table>
    <div class="toolbar an-axes"></div>
    <div class="an-chart"></div>
    <div class="status-line an-status"></div>`;

  const $ = (sel) => container.querySelector(sel);
  const status = $('.an-status');
  const send = (name, args) => sendCommand(device.device_id, name, args)
    .then((r) => { status.textContent = ''; return r; })
    .catch((e) => { status.textContent = e.message; throw e; });

  let setup = structuredClone(device.setup);
  let catalog = device.catalog;
  let traces = device.traces;
  let frozen = false;
  const units = new Map();      // row id -> unit, from the last traces event
  const readouts = new Map();   // row id -> {value, note} cells

  const pushSetup = () => send('set_setup', { setup }).catch(() => {});

  // ------------------------------------------------------------- toolbar
  function fillWindows() {
    const select = $('.an-window');
    const choices = catalog.window_choices_s ?? [10, 30, 60, 300, 3600];
    select.innerHTML = choices.map((s) =>
      `<option value="${s}">${s >= 60 ? `${s / 60} min` : `${s} s`}</option>`).join('');
    select.value = String(setup.window_s);
  }
  $('.an-window').onchange = (e) => { setup.window_s = parseFloat(e.target.value); pushSetup(); };
  $('.an-add').onclick = () => {
    if (setup.rows.length >= (catalog.max_rows ?? 12)) { status.textContent = 'no more lines'; return; }
    const used = new Set(setup.rows.map((r) => r.color));
    const colors = catalog.colors ?? ['#4e9ad6'];
    const box = catalog.boxes[0];
    setup.rows.push({
      id: newId(),
      device_id: box?.device_id ?? '',
      quantity: box?.quantities[0]?.key ?? '',
      color: colors.find((c) => !used.has(c)) ?? colors[setup.rows.length % colors.length],
      visible: true,
    });
    renderRows();
    pushSetup();
  };
  $('.an-freeze').onclick = () => {
    frozen = !frozen;
    $('.an-freeze').textContent = frozen ? 'Live' : 'Freeze';
    $('.an-freeze').classList.toggle('primary', frozen);
    if (!frozen) draw();
  };
  $('.an-clear').onclick = () => send('clear').catch(() => {});
  $('.an-export').onclick = () => send('export').then((r) => {
    const stamp = new Date().toISOString().slice(0, 19).replace(/[-:]/g, '').replace('T', '_');
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([r.csv], { type: 'text/csv' }));
    link.download = `analysis_${stamp}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }).catch(() => {});

  // ---------------------------------------------------------------- rows
  const boxOf = (id) => catalog.boxes.find((b) => b.device_id === id);
  // what tells two boxes of a kind apart goes first: the select is narrow
  const addressOf = (deviceId) => deviceId.split(':').slice(1).join(':');
  const boxLabel = (box) => `${box.name || addressOf(box.device_id)} · ${box.label}`;
  function rowLabel(row) {
    const box = boxOf(row.device_id);
    const quantity = box?.quantities.find((q) => q.key === row.quantity);
    return `${box?.name || addressOf(row.device_id)} · ${quantity?.label ?? row.quantity}`;
  }

  function renderRows() {
    const body = $('.an-rows tbody');
    body.innerHTML = '';
    readouts.clear();
    for (const row of setup.rows) {
      const tr = document.createElement('tr');
      tr.classList.toggle('an-off', !row.visible);

      const color = document.createElement('input');
      color.type = 'color';
      color.value = row.color;
      color.title = 'line colour';
      color.onchange = () => { row.color = color.value; pushSetup(); };

      const show = document.createElement('input');
      show.type = 'checkbox';
      show.checked = row.visible;
      show.title = 'show this line';
      show.onchange = () => { row.visible = show.checked; tr.classList.toggle('an-off', !row.visible); pushSetup(); };

      const boxSelect = document.createElement('select');
      const boxes = [...catalog.boxes];
      boxSelect.innerHTML = boxes.map((b) => `<option></option>`).join('');
      boxes.forEach((b, i) => { boxSelect.options[i].value = b.device_id; boxSelect.options[i].textContent = boxLabel(b); });
      if (row.device_id && !boxOf(row.device_id)) {
        boxSelect.add(new Option(`(closed) ${row.device_id}`, row.device_id));
      }
      if (!boxes.length && !row.device_id) boxSelect.add(new Option('(no box to plot from)', ''));
      boxSelect.value = row.device_id;

      const quantitySelect = document.createElement('select');
      const box = boxOf(row.device_id);
      for (const q of box?.quantities ?? []) {
        quantitySelect.add(new Option(`${q.label} (${unitLabel(q.unit)})`, q.key));
      }
      if (row.quantity && !box?.quantities.some((q) => q.key === row.quantity)) {
        quantitySelect.add(new Option(row.quantity, row.quantity));
      }
      quantitySelect.value = row.quantity;

      boxSelect.onchange = () => {
        row.device_id = boxSelect.value;
        const quantities = boxOf(row.device_id)?.quantities ?? [];
        // keep the same quantity on another box of the same kind (camera to camera)
        if (!quantities.some((q) => q.key === row.quantity)) row.quantity = quantities[0]?.key ?? '';
        renderRows();
        pushSetup();
      };
      quantitySelect.onchange = () => { row.quantity = quantitySelect.value; pushSetup(); };

      const value = document.createElement('span');
      value.className = 'an-value';
      const note = document.createElement('span');
      note.className = 'an-note';

      const remove = document.createElement('button');
      remove.textContent = '✕';
      remove.title = 'remove this line';
      remove.onclick = () => {
        setup.rows = setup.rows.filter((r) => r !== row);
        renderRows();
        pushSetup();
      };

      for (const cell of [[color, show], [boxSelect], [quantitySelect], [value, note], [remove]]) {
        const td = document.createElement('td');
        td.append(...cell);
        tr.append(td);
      }
      body.append(tr);
      readouts.set(row.id, { value, note });
    }
    showReadouts();
    renderAxes();
    rebuildChartIfNeeded();
  }

  // the row's current value and why it may not be drawn
  function showReadouts() {
    const byId = new Map((traces?.rows ?? []).map((r) => [r.id, r]));
    const axisUnits = shownUnits();
    for (const row of setup.rows) {
      const cells = readouts.get(row.id);
      const trace = byId.get(row.id);
      if (!cells) continue;
      const unit = trace?.unit ?? units.get(row.id);
      cells.value.textContent = trace ? `${fmt(trace.last)} ${unitLabel(unit)}` : '';
      let note = trace?.note ?? '';
      if (row.visible && unit && !axisUnits.includes(unit)) note = 'third unit: not drawn';
      cells.note.textContent = note;
    }
  }

  // ---------------------------------------------------------------- axes
  // units of the shown rows, in row order: [left, right]
  function shownUnits() {
    const out = [];
    for (const row of setup.rows) {
      const unit = units.get(row.id);
      if (row.visible && unit && !out.includes(unit)) out.push(unit);
    }
    return out.slice(0, 2);
  }

  function renderAxes() {
    const div = $('.an-axes');
    div.innerHTML = '';
    shownUnits().forEach((unit, i) => {
      const fixed = setup.y_fixed?.[unit];
      const label = document.createElement('label');
      label.className = 'field';
      label.title = 'unticked: the axis follows the data; ticked: fixed limits (Enter to apply)';
      const check = document.createElement('input');
      check.type = 'checkbox';
      check.checked = !!fixed;
      const lo = document.createElement('input');
      const hi = document.createElement('input');
      for (const input of [lo, hi]) {
        input.type = 'number';
        input.step = 'any';
        input.className = 'an-lim';
        input.disabled = !fixed;
      }
      [lo.value, hi.value] = fixed ? fixed.map(String) : currentRange(i).map((v) => (isFinite(v) ? fmt(v) : ''));
      const commit = () => {
        setup.y_fixed = { ...(setup.y_fixed ?? {}) };
        const a = parseFloat(lo.value);
        const b = parseFloat(hi.value);
        if (check.checked && isFinite(a) && isFinite(b) && a < b) setup.y_fixed[unit] = [a, b];
        else delete setup.y_fixed[unit];
        pushSetup();
        if (chart) chart.setData(chart.data);
      };
      check.onchange = () => { lo.disabled = hi.disabled = !check.checked; commit(); };
      for (const input of [lo, hi]) {
        input.addEventListener('keydown', (e) => { if (e.key === 'Enter') commit(); });
        input.addEventListener('blur', () => { if (check.checked) commit(); });
      }
      label.append(check, `${i ? 'right' : 'left'} (${unitLabel(unit)}) fixed`, lo, '…', hi);
      div.append(label);
    });
  }

  function currentRange(axisIndex) {
    const scale = chart?.scales[axisIndex ? 'y2' : 'y'];
    return scale ? [scale.min, scale.max] : [NaN, NaN];
  }

  // --------------------------------------------------------------- chart
  const chartDiv = $('.an-chart');
  const resizeObserver = new ResizeObserver(fitChart);
  resizeObserver.observe(chartDiv);
  let chart = null;
  let builtFor = null;     // key of the rows/units/colours the chart was built for
  let drawn = [];          // rows drawn as series, in series order

  function chartSize() {
    const legend = chartDiv.querySelector('.u-legend');
    return {
      width: Math.max(chartDiv.clientWidth, 120),
      height: Math.max(chartDiv.clientHeight - (legend ? legend.offsetHeight : 30) - 4, 60),
    };
  }

  // The chart gets the height the legend leaves. The legend wraps, so its
  // height follows the width: it is watched too (see rebuildChartIfNeeded) -
  // a box first laid out narrow would otherwise keep a flat chart, because
  // the chart area itself never changes size when the legend unwraps.
  function fitChart() {
    if (chart) chart.setSize(chartSize());
  }

  function yRange(unit, min, max) {
    const fixed = setup.y_fixed?.[unit];
    if (fixed) return fixed;
    if (min == null || max == null) return [0, 1];
    return uPlot.rangeNum(min, max, 0.1, true);
  }

  function rebuildChartIfNeeded() {
    const axisUnits = shownUnits();
    drawn = setup.rows.filter((r) => r.visible && axisUnits.includes(units.get(r.id)));
    const key = JSON.stringify([axisUnits, setup.window_s >= 300,
                                drawn.map((r) => [r.id, r.color, rowLabel(r)])]);
    if (chart && key === builtFor) return;
    builtFor = key;
    if (chart) {
      resizeObserver.unobserve(chart.root.querySelector('.u-legend'));
      chart.destroy();
    }
    chart = null;
    const size = chartSize();
    const long = setup.window_s >= 300;
    const scales = { x: { time: false, range: () => [-setup.window_s, 0] } };
    axisUnits.forEach((unit, i) => {
      scales[i ? 'y2' : 'y'] = { auto: true, range: (u, min, max) => yRange(unit, min, max) };
    });
    chart = new uPlot({
      ...size,
      scales,
      series: [
        { label: long ? 't (min)' : 't (s)', value: (u, v) => (v == null ? '-' : long ? (v / 60).toFixed(2) : v.toFixed(2)) },
        ...drawn.map((row) => {
          const unit = units.get(row.id);
          return {
            label: rowLabel(row),
            scale: axisUnits.indexOf(unit) ? 'y2' : 'y',
            stroke: row.color,
            width: 1.5,
            points: { show: false },
            value: (u, v) => (v == null ? '-' : `${fmt(v)} ${unitLabel(unit)}`),
          };
        }),
      ],
      axes: [
        { ...axisStyle,
          ...(long ? { incrs: [15, 30, 60, 120, 300, 600, 900, 1800] } : {}),   // whole minutes
          values: long ?(u, splits) => splits.map((v) => (v == null ? '' : `${+(v / 60).toFixed(1)}`)) : tickValues },
        ...axisUnits.map((unit, i) => ({
          ...axisStyle,
          scale: i ? 'y2' : 'y',
          side: i ? 1 : 3,
          grid: { ...axisStyle.grid, show: i === 0 },
          label: unitLabel(unit),
          values: tickValues,
          size: tickAxisSize,
        })),
      ],
      cursor: { drag: { x: false, y: false } },
    }, chartData(), chartDiv);
    resizeObserver.observe(chart.root.querySelector('.u-legend'));
  }

  // Rows have their own times; uPlot wants one x array. Merge them: a row
  // gets undefined where another row has a point (uPlot draws across it) and
  // keeps null where it has a gap of its own (uPlot breaks the line there).
  function chartData() {
    const byId = new Map((traces?.rows ?? []).map((r) => [r.id, r]));
    const rows = drawn.map((row) => byId.get(row.id) ?? { t: [], v: [] });
    const xs = [...new Set(rows.flatMap((r) => r.t))].sort((a, b) => a - b);
    const index = new Map(xs.map((x, i) => [x, i]));
    const data = [xs];
    for (const r of rows) {
      const ys = new Array(xs.length).fill(undefined);
      r.t.forEach((t, i) => { ys[index.get(t)] = r.v[i]; });
      data.push(ys);
    }
    if (!xs.length) return [[-setup.window_s, 0], ...rows.map(() => [null, null])];
    return data;
  }

  function draw() {
    if (frozen) return;
    rebuildChartIfNeeded();
    chart.setData(chartData());
  }

  function onTraces(event) {
    traces = event;
    let unitsChanged = false;
    for (const row of event.rows) {
      if (row.unit && units.get(row.id) !== row.unit) { units.set(row.id, row.unit); unitsChanged = true; }
    }
    if (unitsChanged) renderAxes();
    showReadouts();
    draw();
  }


  // ---------------------------------------------------------------- start
  function showAll(describe) {
    setup = structuredClone(describe.setup);
    catalog = describe.catalog;
    fillWindows();
    renderRows();
    if (describe.traces) onTraces(describe.traces);
  }
  for (const row of traces?.rows ?? []) if (row.unit) units.set(row.id, row.unit);
  showAll(device);

  const stream = connectDeviceStream({
    deviceId: device.device_id,
    status,
    onEvent(event) {
      if (event.type === 'traces') onTraces(event);
      else if (event.type === 'catalog') { catalog = event.catalog; renderRows(); }
      else if (event.type === 'setup') {
        // another window (or this one) changed it: redraw unless it is what we have
        if (JSON.stringify(event.setup) !== JSON.stringify(setup)) {
          setup = structuredClone(event.setup);
          fillWindows();
          renderRows();
        }
      } else if (event.type === 'error') status.textContent = event.message;
    },
    onReattach: showAll,
  });

  return function cleanup() {
    stream.close();
    resizeObserver.disconnect();
    chart?.destroy();
  };
}
