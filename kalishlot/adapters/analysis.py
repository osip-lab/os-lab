"""Analysis box: chosen numbers of the other boxes, on one chart against time.

A virtual device (no hardware), like the aligner. The user adds rows; each row
names an open box and one of its quantities (a camera's fit width, a scope
channel, an axis position, ...). A sampler thread in this process records every
row into its own history, so the chart survives a page reload and shows the
same thing in every window; nothing is written to disk (the box exports a CSV
of the window on request).

Where the numbers come from (catalog() lists what the open boxes offer):
  cameras  the box's own events, read through a listener on the camera adapter
           (fit: widths, ratio, centre, angle, amplitude; centre of mass;
           intensity monitor: median, p99, max). A row turns the camera's fit /
           centre of mass / intensity monitor on when it is set up, as the
           aligner does for the centre of mass; the camera box shows it.
           Lengths are in um (the camera's PIXEL_SIZE_MM), so two cameras with
           different pixels compare directly. Fit and fit-centre coordinates
           are in the current frame (the ROI); centre of mass is in whole-sensor
           pixels, like the markers.
  scope    the samples themselves, read from the scope's rings like its own
           box does: min/max per bin (STORE_BINS bins per window), so a narrow
           peak is never lost however long the window. Up to the ring's length
           (~60 s) is filled in at once when a row starts.
  axes     a motion box's axis positions, polled.
A failed fit, a spot-less frame, a closed box or a restarted scope stream is a
gap (None), never a zero.

Times are host time.time(); the chart event sends seconds BEFORE now, so the
browser's clock does not matter (like the camera's intensity monitor).

Setup (persisted with the box's settings):
    {'rows': [{'id', 'device_id', 'quantity', 'color', 'visible'}],
     'window_s': 60, 'y_fixed': {unit: [min, max]}}
Commands:
    set_setup {setup}   the whole setup; rows keep their history by id
    clear     {}        forget all recorded points
    export    {}        {'csv': text} of the window at full stored resolution
Events: catalog {catalog}, setup {setup}, traces {window_s, rows: [{id, t, v,
        last, note}]} (coalesced for slow viewers: it carries the whole window)
"""

import collections
import io
import json
import math
import threading
import time

import numpy as np

from .base import DeviceAdapter

WINDOW_CHOICES_S = (10, 30, 60, 120, 300, 600, 1800, 3600)
DEFAULT_WINDOW_S = 60
MAX_ROWS = 12
TICK_S = 0.05              # sampler period: drain camera events, read new scope samples
EMIT_INTERVAL_S = 0.2      # chart refresh sent to the browsers
CATALOG_POLL_S = 1.0       # how often the open boxes are checked for changes
AXIS_POLL_S = 0.25         # motion axis positions
MAX_SHOWN = 1200           # points per row per chart event (min/max per bucket beyond)
STORE_BINS = 4000          # scope rows: min/max bins kept per window
SCOPE_BACKFILL_S = 60.0    # the scope rings hold ~70 s; fill a new row from them
MAX_POINTS = 200_000       # hard cap per row, whatever the window
COLORS = ['#4e9ad6', '#e0a040', '#5cb85c', '#d9534f', '#b07cd8', '#46c1c1',
          '#e07bb4', '#c8c85a', '#9aa1b5', '#ff8c42', '#7fb2ff', '#a8e06c']

# camera quantities: key -> (label, unit, feature, how to read it)
#   feature: the camera mode the row needs on ('fit', 'com', 'levels')
CAMERA_QUANTITIES = {
    'fit.w_major': ('fit w_major', 'um', 'fit'),
    'fit.w_minor': ('fit w_minor', 'um', 'fit'),
    'fit.ratio': ('fit w_major / w_minor', 'ratio', 'fit'),
    'fit.x_0': ('fit centre x', 'um', 'fit'),
    'fit.y_0': ('fit centre y', 'um', 'fit'),
    'fit.angle': ('fit major-axis angle', 'deg', 'fit'),
    'fit.amplitude': ('fit amplitude', 'counts', 'fit'),
    'com.x': ('CoM x (sensor)', 'um', 'com'),
    'com.y': ('CoM y (sensor)', 'um', 'com'),
    'com.counts': ('CoM counts', 'counts', 'com'),
    'levels.median': ('intensity median', 'counts', 'levels'),
    'levels.p99': ('intensity 99%', 'counts', 'levels'),
    'levels.max': ('intensity max', 'counts', 'levels'),
}
LEVELS_INDEX = {'levels.median': 1, 'levels.p99': 2, 'levels.max': 3}


def is_camera(adapter):
    return all(hasattr(adapter, a) for a in ('fit_command', 'com_command', 'levels_command'))


def is_scope(adapter):
    return getattr(adapter, 'type_name', None) == 'picoscope' and hasattr(adapter, 'scope')


def is_motion(adapter):
    return getattr(adapter, 'type_name', None) == 'motion_axes' and hasattr(adapter, 'axes')


def quantities_of(adapter):
    """[{'key', 'label', 'unit'}] that a box offers, or [] for one with nothing to plot."""
    if is_camera(adapter):
        return [{'key': k, 'label': label, 'unit': unit}
                for k, (label, unit, _) in CAMERA_QUANTITIES.items()]
    if is_scope(adapter):
        return [{'key': f'ch.{name}', 'label': f'channel {name}', 'unit': 'V'}
                for name, config in adapter.scope.channels.items() if config.get('enabled')]
    if is_motion(adapter):
        out = []
        for name, axis in adapter.axes.items():
            try:
                units = axis.describe().get('units') or ''
            except Exception:
                units = ''
            out.append({'key': f'axis.{name}', 'label': f'axis {name}', 'unit': units})
        return out
    return []


def unit_of(adapter, quantity):
    for q in quantities_of(adapter):
        if q['key'] == quantity:
            return q['unit']
    return None


def camera_value(quantity, event, pixel_um):
    """The row's number from one camera event, None for a gap, or ... when the
    event says nothing about this quantity."""
    kind = event.get('type')
    feature = quantity.split('.')[0]
    if feature == 'fit':
        if kind == 'fit_status' and not event.get('enabled'):
            return None
        if kind != 'fit':
            return ...
        if not event.get('success'):
            return None
        p = event.get('params') or {}
        name = quantity.split('.', 1)[1]
        if name in ('w_major', 'w_minor', 'x_0', 'y_0'):
            return p.get(name, math.nan) * pixel_um
        if name == 'ratio':
            minor = p.get('w_minor') or math.nan
            return p.get('w_major', math.nan) / minor
        if name == 'angle':
            return p.get('major_axis_deg')
        if name == 'amplitude':
            return p.get('amplitude')
        return None
    if feature == 'com':
        if kind == 'com_status' and not event.get('enabled'):
            return None
        if kind != 'com':
            return ...
        if not event.get('valid'):
            return None
        name = quantity.split('.', 1)[1]
        if name == 'counts':
            return event.get('counts')
        coord = event.get('sensor_x' if name == 'x' else 'sensor_y')
        return None if coord is None else coord * pixel_um
    if feature == 'levels' and kind == 'levels_status' and not event.get('enabled'):
        return None
    return ...


def _clean(v):
    """float or None (NaN, inf and non-numbers are gaps)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def shown_points(points, now, window_s, max_points=MAX_SHOWN):
    """A row's points inside the window -> (ages, values) for the chart: as
    they are when few enough, else the min and the max of each time bucket.
    Buckets sit on absolute time, so a rolling chart slides rigidly instead of
    being re-cut every refresh. A bucket holding only gaps stays a gap."""
    first = now - window_s
    pts = [p for p in points if p[0] >= first]
    if not pts:
        return [], []
    t = np.fromiter((p[0] for p in pts), float, len(pts))
    v = np.array([np.nan if p[1] is None else p[1] for p in pts], dtype=float)
    if len(pts) > max_points:
        width = window_s / (max_points // 2)
        bucket = np.floor(t / width).astype(np.int64)
        starts = np.flatnonzero(np.r_[True, bucket[1:] != bucket[:-1]])
        with np.errstate(invalid='ignore'):
            lo = np.fmin.reduceat(v, starts)
            hi = np.fmax.reduceat(v, starts)
        base = bucket[starts] * width
        t = np.empty(2 * len(starts))
        t[0::2], t[1::2] = base + 0.25 * width, base + 0.75 * width
        v = np.empty(2 * len(starts))
        v[0::2], v[1::2] = lo, hi
    ages = [round(x - now, 3) for x in t]
    values = [None if not math.isfinite(x) else float(f'{x:.7g}') for x in v]
    return ages, values


class Trace:
    """One row's recorded points: (host time, value or None)."""

    def __init__(self, row):
        self.id = row['id']
        self.device_id = row['device_id']
        self.quantity = row['quantity']
        self.points = collections.deque(maxlen=MAX_POINTS)
        self.adapter = None          # the box object the row was set up on
        self.note = ''
        self.unit = None             # kept when the box closes, so the line keeps its axis
        self.scope_key = None        # (stream generation, rate, samples per bin)
        self.next_index = None       # next scope sample to read
        self.last_poll = 0.0

    def same_source(self, row):
        return (row['device_id'], row['quantity']) == (self.device_id, self.quantity)

    def add(self, t, value):
        value = _clean(value)
        if value is None and self.points and self.points[-1][1] is None:
            return                   # one gap marker is enough
        self.points.append((t, value))


class AnalysisAdapter(DeviceAdapter):
    type_name = 'analysis'
    display_name = 'Analysis'
    VIRTUAL = True
    TICK_S = TICK_S

    registry = None     # set by server.py: () -> (devices, loans)
    names = None        # set by server.py: () -> {device_id: free-text box name}

    @staticmethod
    def list_available():
        return [{'address': 'main', 'label': 'Analysis (plot any box against time)'}]

    def __init__(self, address):
        super().__init__(address)
        self.setup = {'rows': [], 'window_s': DEFAULT_WINDOW_S, 'y_fixed': {}}
        self.traces = {}             # row id -> Trace
        self._lock = threading.Lock()
        self._camera_listeners = {}         # camera device_id -> (adapter, queue)
        self._running = threading.Event()
        self._thread = None
        self._catalog_key = None
        self._last_emit = 0.0
        self._last_catalog = 0.0

    # ------------------------------------------------------------ lifecycle
    def open(self):
        self._sync_traces()
        self._running.set()
        self._thread = threading.Thread(target=self._loop, daemon=True, name='analysis sampler')
        self._thread.start()

    def close(self):
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
        for adapter, listener in self._camera_listeners.values():
            adapter.remove_listener(listener)
        self._camera_listeners.clear()

    def settings_snapshot(self):
        return {'setup': self.setup}

    def restore_settings(self, snapshot):
        setup = (snapshot or {}).get('setup')
        if isinstance(setup, dict):
            try:
                self.setup = self._validated(setup)
            except ValueError:
                return
            self._sync_traces()

    # ------------------------------------------------------------- devices
    def _devices(self):
        return dict(self.registry()[0]) if self.registry is not None else {}

    def catalog(self, devices=None):
        devices = self._devices() if devices is None else devices
        names = self.names() if self.names is not None else {}
        boxes = []
        for device_id, adapter in devices.items():
            if adapter is self:
                continue
            try:
                quantities = quantities_of(adapter)
            except Exception:        # a box closing under us
                continue
            if quantities:
                boxes.append({'device_id': device_id, 'name': names.get(device_id, ''),
                              'label': getattr(adapter, 'display_name', device_id),
                              'quantities': quantities})
        return {'boxes': boxes, 'window_choices_s': list(WINDOW_CHOICES_S),
                'max_rows': MAX_ROWS, 'colors': COLORS}

    def describe(self):
        return {'type': self.type_name, 'label': self.display_name,
                'commands': ['set_setup', 'clear', 'export'],
                'setup': self.setup, 'catalog': self.catalog(),
                'traces': self.traces_event()}

    # -------------------------------------------------------------- setup
    def _validated(self, setup):
        rows = []
        seen = set()
        for row in setup.get('rows') or []:
            if not isinstance(row, dict):
                raise ValueError('a row must be an object')
            row_id = str(row.get('id') or '')
            if not row_id or row_id in seen:
                raise ValueError(f'row id {row_id!r} is missing or repeated')
            seen.add(row_id)
            rows.append({'id': row_id, 'device_id': str(row.get('device_id') or ''),
                         'quantity': str(row.get('quantity') or ''),
                         'color': str(row.get('color') or COLORS[len(rows) % len(COLORS)]),
                         'visible': bool(row.get('visible', True))})
        if len(rows) > MAX_ROWS:
            raise ValueError(f'at most {MAX_ROWS} rows')
        try:
            window = float(setup.get('window_s', DEFAULT_WINDOW_S))
        except (TypeError, ValueError):
            raise ValueError('window_s must be a number')
        if not 1 <= window <= max(WINDOW_CHOICES_S):
            raise ValueError(f'window must be 1..{max(WINDOW_CHOICES_S)} s')
        y_fixed = {}
        for unit, lim in (setup.get('y_fixed') or {}).items():
            try:
                lo, hi = float(lim[0]), float(lim[1])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
                y_fixed[str(unit)] = [lo, hi]
        return {'rows': rows, 'window_s': window, 'y_fixed': y_fixed}

    def _sync_traces(self):
        """Keep the history of rows that still read the same thing; new
        rows (or a row pointed elsewhere) start empty."""
        with self._lock:
            kept = {}
            for row in self.setup['rows']:
                trace = self.traces.get(row['id'])
                if trace is None or not trace.same_source(row):
                    trace = Trace(row)
                kept[row['id']] = trace
            self.traces = kept

    # ------------------------------------------------------------ commands
    def command(self, name, args):
        if name == 'set_setup':
            self.setup = self._validated(args.get('setup') or {})
            self._sync_traces()
            self.emit({'type': 'setup', 'setup': self.setup})
            self._emit_traces()
            return {'ok': True}
        if name == 'clear':
            with self._lock:
                for trace in self.traces.values():
                    trace.points.clear()
            self._emit_traces()
            return {'ok': True}
        if name == 'export':
            return {'csv': self.export_csv()}
        raise ValueError(f'unknown command {name!r}')

    def export_csv(self):
        now = time.time()
        first = now - self.setup['window_s']
        devices = self._devices()
        out = io.StringIO()
        out.write('t_unix_s,t_rel_s,box,name,quantity,unit,value\n')
        rows = {r['id']: r for r in self.setup['rows']}
        names = self.names() if self.names is not None else {}
        with self._lock:
            traces = [(t, list(t.points)) for t in self.traces.values()]
        for trace, points in traces:
            row = rows.get(trace.id)
            if row is None:
                continue
            adapter = devices.get(trace.device_id)
            unit = (unit_of(adapter, trace.quantity) if adapter is not None else None) or ''
            name = names.get(trace.device_id, '').replace(',', ' ')
            for t, v in points:
                if t < first:
                    continue
                value = '' if v is None else f'{v:.9g}'
                out.write(f'{t:.4f},{t - now:.4f},{trace.device_id},{name},'
                          f'{trace.quantity},{unit},{value}\n')
        return out.getvalue()

    # ------------------------------------------------------------- sampler
    def _loop(self):
        while self._running.is_set():
            started = time.monotonic()
            try:
                self._tick()
            except Exception as error:    # one bad tick must not end the recording
                self.emit({'type': 'error', 'message': f'analysis: {error}'})
                time.sleep(1.0)
            time.sleep(max(self.TICK_S - (time.monotonic() - started), 0.0))

    def _tick(self):
        devices = self._devices()
        now = time.time()
        window = self.setup['window_s']
        # the points are read by the HTTP threads too (describe, export):
        # every change to them happens under the lock
        with self._lock:
            traces = list(self.traces.values())
            self._attach(traces, devices, now)
            self._drain_cameras(traces, now)
            for trace in traces:
                adapter = devices.get(trace.device_id)
                if adapter is None:
                    continue
                if is_scope(adapter) and trace.quantity.startswith('ch.'):
                    self._read_scope(trace, adapter, window)
                elif is_motion(adapter) and trace.quantity.startswith('axis.'):
                    if now - trace.last_poll >= AXIS_POLL_S:
                        trace.last_poll = now
                        axis = adapter.axes.get(trace.quantity.split('.', 1)[1])
                        trace.add(now, axis.describe().get('position') if axis else None)
            keep_from = now - window - 1.0
            for trace in traces:
                while trace.points and trace.points[0][0] < keep_from:
                    trace.points.popleft()
        mono = time.monotonic()
        if mono - self._last_emit >= EMIT_INTERVAL_S:
            self._last_emit = mono
            self._emit_traces(now)
        if mono - self._last_catalog >= CATALOG_POLL_S:
            self._last_catalog = mono
            cat = self.catalog(devices)
            key = json.dumps(cat, sort_keys=True)
            if key != self._catalog_key:
                self._catalog_key = key
                self.emit({'type': 'catalog', 'catalog': cat})

    def _attach(self, traces, devices, now):
        """Follow each row's box: a closed box is a gap, a (re)opened one is
        set up again - listener for cameras, the needed feature switched on."""
        wanted = {}
        for trace in traces:
            adapter = devices.get(trace.device_id)
            unit = None if adapter is None else unit_of(adapter, trace.quantity)
            if unit is None:
                if trace.adapter is not None or not trace.note:
                    trace.add(now, None)
                trace.adapter = None
                trace.note = 'box closed' if adapter is None else 'not offered by this box now'
                continue
            trace.unit = unit
            if trace.adapter is not adapter:
                trace.adapter = adapter
                trace.note = ''
                trace.scope_key = None
                if is_camera(adapter):
                    self._switch_on(adapter, CAMERA_QUANTITIES[trace.quantity][2], trace)
            if is_camera(adapter):
                wanted[trace.device_id] = adapter
        for device_id in list(self._camera_listeners):
            adapter, listener = self._camera_listeners[device_id]
            if wanted.get(device_id) is not adapter:
                adapter.remove_listener(listener)
                del self._camera_listeners[device_id]
        for device_id, adapter in wanted.items():
            if device_id not in self._camera_listeners:
                self._camera_listeners[device_id] = (adapter, adapter.add_listener())

    @staticmethod
    def _switch_on(adapter, feature, trace):
        try:
            if feature == 'fit' and not adapter.fit_describe().get('fitting'):
                adapter.command('fit_on', {})
            elif feature == 'com' and not adapter.com_describe().get('com'):
                adapter.command('com_on', {})
            elif feature == 'levels' and not adapter.levels_describe().get('levels'):
                adapter.command('levels_on', {})
        except Exception as error:
            trace.note = f'could not switch the {feature} on: {error}'

    def _drain_cameras(self, traces, now):
        by_device = {}
        for trace in traces:
            if trace.quantity in CAMERA_QUANTITIES and trace.adapter is not None:
                by_device.setdefault(trace.device_id, []).append(trace)
        for device_id, (adapter, listener) in self._camera_listeners.items():
            events = []
            while True:
                try:
                    events.append(listener.get_nowait())
                except Exception:
                    break
            rows = by_device.get(device_id, [])
            if not events or not rows:
                continue
            pixel_um = float(getattr(adapter, 'PIXEL_SIZE_MM', 0.001)) * 1000.0
            for event in events:
                for trace in rows:
                    if trace.quantity in LEVELS_INDEX and event.get('type') == 'levels':
                        self._add_levels(trace, event, now)
                        continue
                    value = camera_value(trace.quantity, event, pixel_um)
                    if value is not ...:
                        trace.add(now, value)

    @staticmethod
    def _add_levels(trace, event, now):
        """A levels event carries the camera's whole window: add what is new."""
        index = LEVELS_INDEX[trace.quantity]
        last = trace.points[-1][0] if trace.points else -math.inf
        for point in event.get('points') or []:
            t = now + point[0]
            if t > last + 1e-3:
                trace.add(t, point[index])
                last = t

    @staticmethod
    def _read_scope(trace, adapter, window_s):
        scope = adapter.scope
        channel = trace.quantity.split('.', 1)[1]
        written = scope.samples_written(channel)
        if written is None:
            trace.note = 'channel not streaming'
            return
        rate = float(scope.sample_rate_hz)
        per_bin = max(1, int(round(window_s / STORE_BINS * rate)))
        key = (scope.stream_generation, rate, per_bin)
        if trace.scope_key != key:
            if trace.scope_key is None or trace.scope_key[:2] != key[:2] or trace.next_index is None:
                # a new row, or a new stream: its rings start afresh
                if trace.scope_key is not None:
                    trace.add(time.time(), None)
                start = max(written - int(min(window_s, SCOPE_BACKFILL_S) * rate), 0)
            else:
                start = trace.next_index      # only the window changed: go on
            trace.next_index = -(-start // per_bin) * per_bin
            trace.scope_key = key
        stop = (written // per_bin) * per_bin
        if stop <= trace.next_index:
            return
        now = time.time()
        anchor = scope.sample_at_host_time(now)
        if anchor is None:
            return
        samples = scope.read_span(channel, trace.next_index, stop)
        if samples is None:              # overwritten meanwhile: skip ahead
            trace.next_index = stop
            trace.add(now, None)
            return
        trace.note = ''
        first = trace.next_index
        trace.next_index = stop
        blocks = samples.reshape(-1, per_bin)
        to_host = lambda index: now + (index - anchor) / rate  # noqa: E731
        starts = first + per_bin * np.arange(len(blocks))
        if per_bin == 1:
            values = scope.to_volts(channel, blocks[:, 0])
            for i, v in zip(starts, values):
                trace.points.append((to_host(i), float(v)))
            return
        lo = scope.to_volts(channel, blocks.min(axis=1))
        hi = scope.to_volts(channel, blocks.max(axis=1))
        for i, a, b in zip(starts, lo, hi):
            trace.points.append((to_host(i + per_bin / 4), float(a)))
            trace.points.append((to_host(i + 3 * per_bin / 4), float(b)))

    # ------------------------------------------------------------- events
    def traces_event(self, now=None):
        now = time.time() if now is None else now
        window = self.setup['window_s']
        with self._lock:
            traces = [(t, list(t.points)) for t in self.traces.values()]
        rows = []
        for trace, points in traces:
            ages, values = shown_points(points, now, window)
            last = _clean(points[-1][1]) if points else None
            rows.append({'id': trace.id, 't': ages, 'v': values, 'unit': trace.unit,
                         'last': None if last is None else float(f'{last:.6g}'),
                         'note': trace.note})
        return {'type': 'traces', 'window_s': window, 'rows': rows}

    def _emit_traces(self, now=None):
        self.emit(self.traces_event(now))
