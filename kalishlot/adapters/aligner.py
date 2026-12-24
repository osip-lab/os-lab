"""Aligner box: automatic alignment from kalishlot's own devices.

A virtual device (no hardware), like synced_pipeline and live_measure. The
user describes an alignment as a table of signals with goals plus the
controls it may move (alignment/recipe.py); the box runs it with
alignment/loop.py's AlignmentLoop, in this process:
- signals come from the open boxes through alignment/signals.py (so far the
  cameras' centre of mass, the brightness of a blinking beam, and the scope's
  fundamental-mode peaks on a photodiode), measured in-process, from data
  taken after the move only;
- controls are the SafeAxis objects of open motion-axes boxes, which the run
  claims (MotionAxesAdapter.claim): every safety rule binds the loop, the jog
  box refuses other moves meanwhile, and its E-STOP still stops everything.

The setup (levels, rows, controls, fields) persists with the box's settings.
One level for now; several levels = the nested loop, later.

Commands (args):
    set_setup {setup}        {'levels': [{'rows': [...], 'controls': [...]}], 'fields': {...}}
    refresh  {}              re-read what can be measured and moved ('catalog' event)
    dry_run  {}              measure once; per row value, target, miss, ok. Nothing moves.
    start    {}              run level 1 (refused while running)
    pause / resume {}        hold before the next measurement (axes stand still)
    stop     {on_abort}      end after the current measurement; then 'best' (default),
                             'start' or 'stay'
    answer   {choice}        answer the pending question: 'continue', 'without' or 'stop'
    start_grid {}            manual grid scan (alignment/grid.py): the ticked controls visit
                             fields.grid_n positions each, in every combination, spaced by
                             their steps (blank: the axis's max step) around where they stand
    record_state {}          keep where the controls are right now (the B key; also mid-run)
    go_to_state {id}         move the controls to a recorded state (refused while running)
    delete_state {id}        forget a recorded state; without an id, all of them
    return_to_start {}       move the last run's controls back to where they were before
                             it started (refused while running; state 'returning')
Before a run starts, its controls' positions are kept ('before_run', with the box's
settings, so they survive a restart), for return_to_start: "I prefer how it was".
Open-loop axes (Picomotors) go back to the same COUNT, which is not exactly the same
place: their steps differ by direction, so expect to be close, not identical.
Questions: when a tracked axis seems stuck at the end of its travel (or stopped
responding), the loop checks it alone and then asks (alignment/loop.py, "Stuck
axes"). The box shows the question as a banner, state 'asking'; the run holds,
axes standing still, until answered: continue (checked / turned back by hand),
continue without that axis, or stop. Stop and E-STOP work as always; nobody
answering means it simply waits.
Grid scan: for when the coupling is too poor to optimize. A person watches any signal in
any box and presses the hotkey at a good spot. Goals, values and tolerances of the rows
play no part: their signals are only measured and logged, and one that cannot be
measured is logged as such, not an error (no rows at all is fine too). Pause and Stop
hold at the point where they were pressed (at most one measurement later), and the
controls stay there, or at the last point; return_to_start goes back to the centre.
Recorded states ('states') are {id, time, positions, index, rows}: index and rows are
the measurement taken at that state, if there is one (one still under way is filled in
when done). Kept with the box's settings, and appended to
alignment/runs/recorded_states.jsonl.
Fields: delay_s (wait after a move before data count), samples ("CoM samples": CoM
results per camera per measurement), frames_s ("window": the peak signals' window per
measurement - the brightest frame of it counts, so cover at least one blink; for the
scope, the median fundamental peak of it), max_evaluations, on_abort, reuse_jacobian (start from the
partial-derivatives matrix the previous tracking run ended with instead of probing;
it is kept with the box's settings, so it survives a restart).
A result reports the steps (travel) each control used in that run.
What can be measured and moved is watched (CATALOG_POLL_S): a box opened or
closed, a marker added or moved, an axis frozen or claimed sends a fresh
'catalog' event by itself (axis positions alone do not, so the table is not
redrawn under the user's typing during a run).

Events: catalog, setup, status {state}, evaluation {index, positions, rows, kind?},
        log {line}, result {summary, rows}, error {message},
        question {question: {axis, kind, direction, message} or None when answered}
        states {states, new?: id of the one just recorded}
"""

import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # kalishlot/: alignment, motion
from alignment import recipe  # noqa: E402
from alignment.grid import GridScan, LenientSignals  # noqa: E402
from alignment.loop import AlignmentLoop  # noqa: E402
from alignment.signals import (ComSignals, PeakSignals, ScopePeakSignals, SignalSet,  # noqa: E402
                               resolve_value)

from .base import DeviceAdapter  # noqa: E402

RUNS_DIR = Path(__file__).resolve().parents[1] / 'alignment' / 'runs'
DEFAULT_FIELDS = {'delay_s': 0.3, 'samples': 10, 'frames_s': 1.0, 'max_evaluations': 80,
                  'on_abort': 'best',
                  'reuse_jacobian': False, 'grid_n': 3}
ON_ABORT = ('best', 'start', 'stay')
HISTORY_KEPT = 2000         # evaluations kept for a box that re-attaches mid-run
CATALOG_POLL_S = 1.0        # how often the open devices / markers / axes are checked for changes
WHO = 'aligner'


def _num(v):
    return None if v is None or v != v else round(float(v), 6)


class AlignerAdapter(DeviceAdapter):
    type_name = 'aligner'
    display_name = 'Aligner'
    VIRTUAL = True
    CATALOG_POLL_S = CATALOG_POLL_S

    registry = None     # set by server.py: () -> (devices, loans)
    activity = None     # set by server.py: note_activity (a run keeps the idle watchdog quiet)

    @staticmethod
    def list_available():
        return [{'address': 'main', 'label': 'Aligner (automatic alignment)'}]

    def __init__(self, address):
        super().__init__(address)
        self.setup = {'levels': [{'rows': [], 'controls': []}], 'fields': dict(DEFAULT_FIELDS)}
        self.state = 'idle'                 # idle | running | paused | asking | stopping
        self.runs_dir = RUNS_DIR            # evaluation logs (tests point it elsewhere)
        self.jacobian = None                # the last tracking run's final matrix (loop summary)
        self.before_run = None              # {'time', 'positions': {axis: position}} of the last start
        self.states = []                    # recorded states (record_state), oldest first
        self._states_lock = threading.Lock()
        self._run_axes = None               # {name: SafeAxis} of the run in progress
        self.history = []
        self.result = None
        self._lock = threading.Lock()
        self._loop = None
        self._worker = None
        self._resume = threading.Event()
        self._resume.set()
        self.question = None                # the loop's pending question (stuck axis)
        self._answer = None
        self._answered = threading.Event()
        self._watching = threading.Event()
        self._watcher = None
        self._catalog_key = None

    # ------------------------------------------------------------ lifecycle
    def open(self):
        self._catalog_key = self._key(self.catalog())
        self._watching.set()
        self._watcher = threading.Thread(target=self._watch, daemon=True, name='aligner catalog')
        self._watcher.start()

    @staticmethod
    def _key(cat):
        """What a catalog change means for the box: everything but axis positions."""
        controls = [{k: v for k, v in c.items() if k != 'position'} for c in cat['controls']]
        return json.dumps({**cat, 'controls': controls}, sort_keys=True, default=str)

    def _watch(self):
        while self._watching.is_set():
            time.sleep(self.CATALOG_POLL_S)
            try:
                cat = self.catalog()
            except Exception:            # a device closing under us: next round
                continue
            key = self._key(cat)
            if key != self._catalog_key:
                self._catalog_key = key
                self.emit({'type': 'catalog', 'catalog': cat})

    def close(self):
        self._watching.clear()
        loop = self._loop
        if loop is not None:
            self._resume.set()
            loop.on_abort = 'best'
            loop.stop()
        if self._worker is not None:
            self._worker.join(timeout=30)

    def settings_snapshot(self):
        return {'setup': self.setup, 'jacobian': self.jacobian, 'before_run': self.before_run,
                'states': list(self.states)}

    def restore_settings(self, snapshot):
        before = (snapshot or {}).get('before_run')
        if isinstance(before, dict) and isinstance(before.get('positions'), dict):
            self.before_run = before
        states = (snapshot or {}).get('states')
        if isinstance(states, list):
            self.states = [s for s in states
                           if isinstance(s, dict) and s.get('id') and s.get('positions')]
        jac = (snapshot or {}).get('jacobian')
        if isinstance(jac, dict) and {'metrics', 'axes', 'J'} <= set(jac):
            self.jacobian = jac
        setup = (snapshot or {}).get('setup')
        if isinstance(setup, dict) and isinstance(setup.get('levels'), list) and setup['levels']:
            fields = dict(DEFAULT_FIELDS, **(setup.get('fields') or {}))
            self.setup = {'levels': setup['levels'], 'fields': fields}

    # ------------------------------------------------------------- devices
    def _devices(self):
        return dict(self.registry()[0]) if self.registry is not None else {}

    def _motion_boxes(self, devices=None):
        devices = self._devices() if devices is None else devices
        return {i: a for i, a in devices.items() if getattr(a, 'type_name', None) == 'motion_axes'}

    def _axis_index(self, devices=None):
        """axis name -> (box id, box adapter)."""
        out = {}
        for box_id, box in self._motion_boxes(devices).items():
            for name in box.axes:
                out[name] = (box_id, box)
        return out

    def catalog(self):
        devices = self._devices()
        controls = []
        for box_id, box in self._motion_boxes(devices).items():
            for name, axis in box.axes.items():
                d = axis.describe()
                controls.append({'axis': name, 'box': box_id, 'units': d.get('units'),
                                 'position': d.get('position'), 'frozen': d.get('frozen'),
                                 'max_step': axis.limits.max_step, 'min': axis.limits.min,
                                 'max': axis.limits.max, 'owner': box.owner})
        markers = {}
        for device_id, adapter in devices.items():
            if hasattr(adapter, 'com_samples'):
                ms = adapter.describe().get('markers') or []
                markers[device_id] = [{'id': m.get('id'), 'label': m.get('label') or m.get('id'),
                                       'x': m.get('x'), 'y': m.get('y'),
                                       'visible': m.get('visible', True)} for m in ms]
        signals = SignalSet(lambda: devices).available()
        return {'signals': signals, 'controls': controls, 'markers': markers,
                'goals': recipe.GOALS}

    def describe(self):
        return {'type': self.type_name, 'label': self.display_name,
                'commands': ['set_setup', 'refresh', 'dry_run', 'start', 'pause', 'resume', 'stop',
                             'answer', 'return_to_start', 'start_grid', 'record_state',
                             'go_to_state', 'delete_state'],
                'states': list(self.states),
                'before_run': self.before_run,
                'setup': self.setup, 'state': self.state, 'catalog': self.catalog(),
                'question': self.question,
                'history': self.history[-HISTORY_KEPT:], 'result': self.result,
                'jacobian': self._jacobian_info()}

    def _jacobian_info(self):
        """What the box shows about the kept matrix (not the numbers)."""
        jac = self.jacobian
        if not jac:
            return None
        return {'time': jac.get('time'), 'axes': jac['axes'], 'metrics': jac['metrics']}

    # ------------------------------------------------------------ helpers
    def _set_state(self, state):
        self.state = state
        self.emit({'type': 'status', 'state': state})

    def _fields(self):
        f = dict(DEFAULT_FIELDS, **(self.setup.get('fields') or {}))
        f['delay_s'] = max(float(f['delay_s']), 0.0)
        f['samples'] = max(int(f['samples']), 1)
        f['frames_s'] = min(max(float(f['frames_s']), 0.05), 10.0)
        f['max_evaluations'] = max(int(f['max_evaluations']), 1)
        f['reuse_jacobian'] = bool(f.get('reuse_jacobian'))
        if f['on_abort'] not in ON_ABORT:
            f['on_abort'] = 'best'
        return f

    def _signal_set(self, fields, extend=True):
        return SignalSet(self._devices, [ComSignals(samples=fields['samples']),
                                         PeakSignals(window_s=fields['frames_s']),
                                         ScopePeakSignals(window_s=fields['frames_s'], extend=extend)])

    def _level(self):
        levels = self.setup.get('levels') or []
        if not levels:
            raise ValueError('no alignment level set up')
        if len(levels) > 1:
            raise ValueError('nested alignments (several levels) are not available yet')
        level = levels[0]
        recipe.validate(level)
        return recipe.active(level)          # disabled rows take no part

    def _resolve(self, level, signals, fields):
        """(row values, the start measurement) -- values {row index: float}."""
        ids = recipe.signals_of(level)
        signals.prepare(ids)
        start = signals.measure(ids, fields['delay_s'])
        devices = self._devices()
        values = {}
        for i, r in enumerate(level['rows']):
            spec = r.get('value') or {}
            if r['goal'] in ('max', 'min') and not (spec.get('kind') == 'number'
                                                    and recipe._is_number(spec.get('value'))):
                continue                     # no "good enough" threshold (the box sends a
                                             # blank one as {'kind': 'number'}, no value)
            values[i] = resolve_value(spec, r['signal'], devices, start.metrics)
        return values, start

    @staticmethod
    def _rows_report(level, values, cm):
        out = []
        for i, r in enumerate(level['rows']):
            m = cm.metrics.get(r['signal'])
            value = m.value if m is not None and m.valid else None
            target = values.get(i)
            row = {'row': r.get('_row'), 'signal': r['signal'], 'goal': r['goal'], 'target': _num(target),
                   'value': _num(value), 'spread': _num(m.spread) if m is not None and m.valid else None,
                   'reason': '' if value is not None else (m.reason if m is not None else 'missing'),
                   'miss': None, 'ok': None}
            if value is not None and target is not None:
                if r['goal'] == 'goto':
                    row['miss'] = _num(value - target)
                    row['ok'] = abs(value - target) <= float(r['tolerance'])
                elif r['goal'] == 'ge':
                    row['ok'] = value >= target
                elif r['goal'] == 'le':
                    row['ok'] = value <= target
            out.append(row)
        return out

    # ------------------------------------------------------------- commands
    def command(self, name, args):
        args = args or {}
        if name == 'refresh':
            cat = self.catalog()
            self.emit({'type': 'catalog', 'catalog': cat})
            return {'ok': True, 'catalog': cat}
        if name == 'set_setup':
            if self.state != 'idle':
                raise ValueError('the setup cannot change during a run')
            setup = args.get('setup')
            if not isinstance(setup, dict) or not isinstance(setup.get('levels'), list):
                raise ValueError('setup must be {"levels": [...], "fields": {...}}')
            self.setup = {'levels': setup['levels'] or [{'rows': [], 'controls': []}],
                          'fields': dict(DEFAULT_FIELDS, **(setup.get('fields') or {}))}
            self.emit({'type': 'setup', 'setup': self.setup})
            return {'ok': True}
        if name == 'return_to_start':
            return self._return_to_start()
        if name == 'start_grid':
            return self._start_grid()
        if name == 'record_state':
            return self._record_state()
        if name == 'go_to_state':
            return self._go_to_state(args.get('id'))
        if name == 'delete_state':
            with self._states_lock:
                self.states = [s for s in self.states
                               if args.get('id') is not None and s['id'] != args['id']]
            self.emit({'type': 'states', 'states': list(self.states)})
            return {'ok': True}
        if name == 'dry_run':
            if self.state != 'idle':
                raise ValueError('a run is in progress')
            fields = self._fields()
            level = recipe.active(self.setup['levels'][0])
            if not level['rows']:
                raise ValueError('no enabled signal row')
            for r in level['rows']:
                if not r.get('signal'):
                    raise ValueError(f'row {r["_row"]}: choose a signal')
            values, start = self._resolve(level, self._signal_set(fields), fields)
            rows = self._rows_report(level, values, start)
            self.emit({'type': 'dry_run', 'rows': rows})
            return {'ok': True, 'rows': rows}
        if name == 'start':
            return self._start()
        if name == 'pause':
            if self.state == 'running':
                self._resume.clear()
                self._set_state('paused')
            return {'ok': True}
        if name == 'resume':
            if self.state == 'paused':
                self._resume.set()
                self._set_state('running')
            return {'ok': True}
        if name == 'answer':
            choice = args.get('choice')
            if choice not in ('continue', 'without', 'stop'):
                raise ValueError("choice must be 'continue', 'without' or 'stop'")
            if self.question is None:
                raise ValueError('no question is waiting')
            self._answer = choice
            self._answered.set()
            return {'ok': True}
        if name == 'stop':
            loop = self._loop
            if loop is None:
                return {'ok': True}
            on_abort = args.get('on_abort') or self._fields()['on_abort']
            if on_abort not in ON_ABORT:
                raise ValueError(f'on_abort must be one of {ON_ABORT}')
            loop.on_abort = on_abort
            loop.stop()
            self._set_state('stopping')
            self._resume.set()
            self._answered.set()             # a pending question: stop answers it
            return {'ok': True}
        raise ValueError(f'unknown command {name!r}')

    # ------------------------------------------------------ recorded states
    def _record_state(self):
        axes = self._run_axes
        if axes is None:
            index = self._axis_index()
            controls = (self.setup['levels'][0].get('controls') or []) if self.setup['levels'] else []
            axes = {c['axis']: index[c['axis']][1].axes[c['axis']]
                    for c in controls if c.get('axis') in index}
        positions = {n: a.commanded for n, a in axes.items() if a.commanded is not None}
        if not positions:
            raise ValueError('no state to record: tick the controls in the aligner box')
        with self._states_lock:
            state = {'id': max((s['id'] for s in self.states), default=0) + 1,
                     'time': time.time(), 'positions': positions, 'index': None, 'rows': None}
            last = self.history[-1] if self.history else None
            if last is not None and self._same_place(state, last):
                state['index'], state['rows'] = last['index'], last['rows']
            self.states = self.states + [state]
        self.emit({'type': 'states', 'states': list(self.states), 'new': state['id']})
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        with (self.runs_dir / 'recorded_states.jsonl').open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(state, default=str) + '\n')
        return {'ok': True, 'state': state}

    @staticmethod
    def _same_place(state, event):
        return event['positions'] == {n: _num(p) for n, p in state['positions'].items()}

    def _measured(self, event):
        """Give the states recorded here before this measurement was done (the axes still
        settling, or measuring) its result."""
        with self._states_lock:
            before = self.states
            self.states = [dict(s, index=event['index'], rows=event['rows'])
                           if s['rows'] is None and s['time'] >= self.before_run['time']
                           and self._same_place(s, event) else s for s in before]
            filled = self.states != before
        if filled:
            self.emit({'type': 'states', 'states': list(self.states)})

    def _go_to_state(self, state_id):
        state = next((s for s in self.states if s['id'] == state_id), None)
        if state is None:
            raise ValueError(f'no recorded state {state_id!r}')
        return self._go(state['positions'], f'recorded state {state_id}', fresh_range=True)

    # ------------------------------------------------------ return to start
    def _return_to_start(self):
        if not self.before_run or not self.before_run.get('positions'):
            raise ValueError('no run has started yet: nothing to return to')
        return self._go(self.before_run['positions'], 'the positions before the last run')

    def _go(self, targets, where, fresh_range=False):
        """Move the controls to `targets` on a worker thread. fresh_range: relative axes
        may travel their [min, max] from here, as for a move in the jog box."""
        with self._lock:
            if self.state != 'idle':
                raise ValueError('a run is in progress')
            index = self._axis_index()
            missing = [n for n in targets if n not in index]
            if missing:
                raise ValueError(f'not open in any motion-axes box: {missing}')
            stopped = [n for n in targets if index[n][1].axes[n].estopped]
            if stopped:
                raise ValueError(f'E-stopped: {", ".join(stopped)} (reset in the motion box first)')
            boxes = {index[n][0]: index[n][1] for n in targets}
            claimed = []
            try:
                for box in boxes.values():
                    box.claim(WHO)
                    claimed.append(box)
                if fresh_range:
                    for n, target in targets.items():
                        axis = index[n][1].axes[n]
                        axis.start_run(WHO)
                        axis.check_target(target)
            except Exception:
                for box in claimed:
                    box.release(WHO)
                raise
            self._set_state('returning')
            self._worker = threading.Thread(target=self._return_run, daemon=True,
                                            args=(dict(targets), index, list(boxes.values()), where),
                                            name='aligner return')
            self._worker.start()
        return {'ok': True}

    def _return_run(self, targets, index, boxes, where):
        def log(line):
            self.emit({'type': 'log', 'line': line})
        error = None
        try:
            log(f'going to {where}')
            for name, target in targets.items():
                axis = index[name][1].axes[name]
                here = axis.commanded
                if here is not None and abs(here - target) < 1e-9:
                    continue
                axis.move_to(target, who=WHO)
                for box in boxes:
                    box.notify([name])
                log(f'  {name}: {_num(here)} -> {_num(target)}')
            log(f'at {where}')
        except Exception as e:               # E-stop, driver error
            error = str(e)
            self.emit({'type': 'error', 'message': f'return stopped: {error}'})
        finally:
            for box in boxes:
                box.release(WHO)
            self._set_state('idle')

    # ------------------------------------------------------------------ run
    def _ask(self, question):
        """AlignmentLoop's ask: show the question, hold until it is answered or the run
        is stopped. Returns 'continue' | 'without' | 'stop'."""
        loop = self._loop
        self._answer = None
        self._answered.clear()
        self.question = question
        self._set_state('asking')
        self.emit({'type': 'question', 'question': question})
        while not self._answered.wait(0.2):
            if loop is None or loop._stop.is_set():
                break
        answer = self._answer or 'stop'
        self.question = None
        self.emit({'type': 'question', 'question': None})
        if self.state == 'asking':
            self._set_state('running' if self._resume.is_set() else 'paused')
        return answer

    def _start(self):
        with self._lock:
            if self.state != 'idle':
                raise ValueError('a run is already in progress')
            level = self._level()
            fields = self._fields()
            index = self._axis_index()
            controls = [c for c in level['controls'] if c.get('axis')]
            missing = [c['axis'] for c in controls if c['axis'] not in index]
            if missing:
                raise ValueError(f'controls not open in any motion-axes box: {missing}')
            boxes = {index[c['axis']][0]: index[c['axis']][1] for c in controls}
            stopped = [c['axis'] for c in controls if index[c['axis']][1].axes[c['axis']].estopped]
            if stopped:
                raise ValueError(f'E-stopped: {", ".join(stopped)} (reset in the motion box first)')
            claimed = []
            try:
                for box in boxes.values():
                    box.claim(WHO)
                    claimed.append(box)
                signals = self._signal_set(fields)
                values, start = self._resolve(level, signals, fields)
            except Exception:
                for box in claimed:
                    box.release(WHO)
                raise
            axes = {c['axis']: index[c['axis']][1].axes[c['axis']] for c in controls}
            steps = {c['axis']: float(c['step']) for c in controls if c.get('step')}

            def build(measure, log):
                return AlignmentLoop(axes, measure, recipe.build_objective(level, values, label='aligner'),
                                     tiers=[list(axes)], steps=steps or None,
                                     max_evaluations=fields['max_evaluations'],
                                     on_abort=fields['on_abort'],
                                     log_dir=self.runs_dir / time.strftime('%Y%m%d-%H%M%S'),
                                     who=WHO, print_fn=log,
                                     jacobian=self.jacobian if fields['reuse_jacobian'] else None,
                                     ask=self._ask)
            self._launch(build, level, fields, signals, values, axes, list(boxes.values()))
        return {'ok': True, 'started': True}

    def _start_grid(self):
        with self._lock:
            if self.state != 'idle':
                raise ValueError('a run is already in progress')
            levels = self.setup.get('levels') or [{}]
            level = recipe.active(levels[0])         # not validated: goals play no part
            level['rows'] = [r for r in level['rows'] if r.get('signal')]
            fields = self._fields()
            n = fields.get('grid_n')
            if isinstance(n, bool) or not isinstance(n, (int, float)) or n != n or n < 1 or n % 1:
                raise ValueError('n steps must be a natural number (1, 2, 3, ...)')
            index = self._axis_index()
            controls = [c for c in level.get('controls') or [] if c.get('axis')]
            if not controls:
                raise ValueError('tick at least one control')
            missing = [c['axis'] for c in controls if c['axis'] not in index]
            if missing:
                raise ValueError(f'controls not open in any motion-axes box: {missing}')
            axes = {c['axis']: index[c['axis']][1].axes[c['axis']] for c in controls}
            steps = {c['axis']: float(c['step']) for c in controls if c.get('step')}
            boxes = {index[name][0]: index[name][1] for name in axes}
            # exactly the window asked for: with poor coupling most points have too few
            # usable peaks, and each would otherwise take a scan period longer
            signals = LenientSignals(self._signal_set(fields, extend=False))
            path = self.runs_dir / (time.strftime('%Y%m%d-%H%M%S') + '-grid') / 'evaluations.jsonl'
            claimed = []
            try:
                for box in boxes.values():
                    box.claim(WHO)
                    claimed.append(box)
                scan = GridScan(axes, None, int(n), steps, hold=self._resume.wait, log_path=path,
                                who=WHO)
                scan.check()                         # every point in range, before anything moves
            except Exception:
                for box in claimed:
                    box.release(WHO)
                raise

            def build(measure, log):
                scan.measure, scan.print = measure, log
                scan.prepare = lambda: signals.prepare(recipe.signals_of(level), log)
                return scan
            self._launch(build, level, fields, signals, {}, axes, list(boxes.values()), kind='grid')
        return {'ok': True, 'started': True, 'points': scan.total, 'log': str(path)}

    def _launch(self, build, level, fields, signals, values, axes, boxes, kind=None):
        """Start the run thread; self._lock held, the boxes claimed."""
        positions = {n: float(a.commanded) for n, a in axes.items() if a.commanded is not None}
        self.before_run = {'time': time.time(), 'positions': positions}
        self.emit({'type': 'before_run', 'before_run': self.before_run})
        self.history, self.result = [], None
        self._run_axes = axes
        self._resume.set()
        self._set_state('running')
        self._worker = threading.Thread(
            target=self._run, args=(build, level, fields, signals, values, axes, boxes, kind),
            daemon=True, name='aligner run')
        self._worker.start()

    def _run(self, build, level, fields, signals, values, axes, boxes, kind=None):
        """build(measure, log) -> what runs: an AlignmentLoop or a GridScan."""
        ids = recipe.signals_of(level)
        names = list(axes)
        count = [0]

        def measure():
            if kind != 'grid':               # a grid holds before its moves instead, so that a
                self._resume.wait()          # paused one has measured the point it stands at
            # an E-stopped axis refuses every move, which the loop would take for the edge
            # of its range and carry on: end the run instead
            stopped = [n for n, a in axes.items() if a.estopped]
            if stopped:
                raise RuntimeError(f'E-stop on {", ".join(stopped)}')
            if self.activity is not None:
                self.activity()
            for box in boxes:
                box.notify([n for n in names if n in box.axes])
            cm = signals.measure(ids, fields['delay_s'])
            count[0] += 1
            event = {'type': 'evaluation', 'index': count[0],
                     'positions': {n: _num(getattr(a, 'commanded', None)) for n, a in axes.items()},
                     'rows': self._rows_report(level, values, cm), 'time': time.time()}
            if kind:
                event['kind'] = kind
            self.history.append(event)
            del self.history[:-HISTORY_KEPT]
            self.emit(event)
            self._measured(event)
            return cm

        def log(*parts, **_):
            self.emit({'type': 'log', 'line': ' '.join(str(p) for p in parts)})

        summary, error = None, None
        travel0 = {n: getattr(a, 'travel_used', None) for n, a in axes.items()}
        try:
            loop = build(measure, log)
            self._loop = loop
            summary = loop.run()
            if summary.get('jacobian'):
                self.jacobian = summary['jacobian']
                self.emit({'type': 'jacobian', 'jacobian': self._jacobian_info()})
        except Exception as e:                  # E-stop, driver error, signal lost
            error = str(e)
            self.emit({'type': 'error', 'message': f'run ended: {error}'})
        finally:
            self._loop = None
            self._run_axes = None
            self.question = None
            for box in boxes:
                box.release(WHO)
            last = self.history[-1]['rows'] if self.history else []
            self.result = {'summary': {k: v for k, v in (summary or {}).items()
                                       if k in ('best', 'evaluations', 'target_reached',
                                                'aborted', 'seconds', 'start', 'end_reason',
                                                'tracked', 'jacobian_reused', 'without',
                                                'grid', 'points', 'total')},
                           'error': error, 'rows': last,
                           'steps_used': {n: _num(getattr(a, 'travel_used', 0) - travel0[n])
                                          for n, a in axes.items() if travel0[n] is not None}}
            self.emit({'type': 'result', **self.result})
            self._resume.set()
            self._set_state('idle')
