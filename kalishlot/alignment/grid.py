"""Manual grid scan: walk the controls over a grid while a person watches.

For when the alignment is far from any coupling and there is nothing to
optimize yet: every control visits n positions, one step apart, in every
combination (n ** controls points). Whoever watches decides which point was
good; the scan has no notion of a best one and never goes anywhere by itself
at the end.

- The grid is centred on where the controls stand: offsets -(n // 2) ...
  step by step, so the starting state is always one of its points (for an even
  n the grid holds one more point below the start than above it).
- The order is a snake (boustrophedon): between neighbouring points exactly one
  control moves, by one step. No fly-back, so it is quick, a watched signal
  changes gradually, and an open-loop Picomotor travels as little as possible.
  The first control is the fastest one.
- Everything is range-checked before the first move.
- Paused (hold) or stopped, it stands still at the point it is at: both are
  looked at before the next move, not after it.
"""

import json
import threading
import time
from pathlib import Path

from alignment.loop import _default_step
from alignment.metrics import CaptureMetrics, Metric


def snake(n, dims):
    """Every index tuple of an n^dims grid, neighbours differing by one step in
    one dimension; dimension 0 moves the fastest."""
    if dims == 0:
        yield ()
        return
    forward = True
    for outer in snake(n, dims - 1):
        for i in (range(n) if forward else range(n - 1, -1, -1)):
            yield (i, *outer)
        forward = not forward


class GridScan:
    """run() -> summary. The interface the aligner box uses of AlignmentLoop
    (stop(), on_abort, run()), so that both run the same way there."""

    def __init__(self, axes, measure, n, steps=None, prepare=None, hold=None, log_path=None,
                 who='grid scan', print_fn=print):
        self.axes = {name: a for name, a in axes.items() if not a.frozen}
        self.frozen = [name for name in axes if name not in self.axes]
        if isinstance(n, bool) or int(n) != n or n < 1:
            raise ValueError(f'the number of steps must be a natural number, got {n!r}')
        if not self.axes:
            raise ValueError('every ticked control is frozen')
        self.n = int(n)
        self.steps = {name: float((steps or {}).get(name) or _default_step(a))
                      for name, a in self.axes.items()}
        self.measure = measure           # () -> CaptureMetrics
        self.prepare = prepare           # called once before the first point
        self.hold = hold                 # called before every move: blocks while paused
        self.who = who
        self.print = print_fn
        self.log_path = Path(log_path) if log_path else None
        self.on_abort = 'stay'           # accepted, not used: a grid always stays
        self._stop = threading.Event()
        self.total = self.n ** len(self.axes)
        self.start = {}

    def stop(self):
        self._stop.set()

    def check(self):
        """Raise SafetyError unless every grid point can be reached. Moves nothing."""
        for a in self.axes.values():     # relative axes: travel counts from here
            a.start_run(self.who)
        self.start = {name: a.commanded for name, a in self.axes.items()}
        for name, a in self.axes.items():
            a.check_target(self.start[name])         # known position, not stopped, open
            for i in (0, self.n - 1):
                a.check_target(self._target(name, i))

    def _target(self, name, i):
        # from the start each time, so that rounding does not add up
        return self.start[name] + (i - self.n // 2) * self.steps[name]

    def _record(self, index, cm):
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {'index': index, 'kind': 'grid', 'time': time.time(),
                 'positions': {name: a.commanded for name, a in self.axes.items()},
                 'metrics': {k: (m.value if m.valid else None) for k, m in cm.metrics.items()}}
        with self.log_path.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(entry, default=str) + '\n')

    def run(self):
        t0 = time.time()
        if not self.start:
            self.check()
        names = list(self.axes)
        self.print(f'grid scan: {self.n}^{len(names)} = {self.total} points around the current state, '
                   + ', '.join(f'{name} step {self.steps[name]:g}' for name in names))
        if self.frozen:
            self.print(f'  frozen, left out: {", ".join(self.frozen)}')
        if self.prepare is not None:
            self.prepare()
        done = 0
        for point in snake(self.n, len(names)):
            if self.hold is not None:
                self.hold()
            if self._stop.is_set():
                break
            for name, i in zip(names, point):
                target = self._target(name, i)
                if abs(self.axes[name].commanded - target) > 1e-12:
                    self.axes[name].move_to(target, who=self.who)
            for a in self.axes.values():
                a.wait_until_settled()
            done += 1
            self._record(done, self.measure())
        return {'grid': True, 'points': done, 'total': self.total, 'start': self.start,
                'evaluations': done, 'aborted': done < self.total, 'target_reached': False,
                'end_reason': 'complete' if done == self.total else 'stopped',
                'seconds': time.time() - t0}


class LenientSignals:
    """A SignalSet that never ends the scan. Far from coupling a signal may well
    be unmeasurable (no spot, no fundamental peaks to calibrate on), and the
    person may be watching something else altogether: such a signal is reported
    invalid with its reason and the scan goes on. Without any signal a point
    lasts delay_s."""

    def __init__(self, signals):
        self.signals = signals
        self.failed = {}                 # id -> why it could not be prepared

    def prepare(self, ids, log=print):
        for i in ids:
            try:
                self.signals.prepare([i])
            except Exception as error:
                self.failed[i] = str(error)
                log(f'  {i} is not measured in this scan: {error}')

    def measure(self, ids, delay_s=0.0):
        since = time.time() + float(delay_s)
        metrics = {i: Metric(i, reason=self.failed[i]) for i in ids if i in self.failed}
        wanted = [i for i in ids if i not in self.failed]
        if wanted:
            try:
                metrics.update(self.signals.measure(wanted, delay_s).metrics)
            except Exception as error:   # e.g. its box was closed
                metrics.update({i: Metric(i, reason=str(error)) for i in wanted})
        time.sleep(max(since - time.time(), 0.0))
        return CaptureMetrics(metrics=metrics)
