"""The alignment loop: move axes, measure, keep what helps.

    loop = AlignmentLoop(axes, measure, Objective('intensity'), tiers=[['tx', 'ty'], ['z']])
    summary = loop.run()

`axes`    {name: SafeAxis or VirtualAxis}. Every move goes through them, so the
          safety rules (range, ramps, freeze, E-stop) bind the optimizer too.
`measure` callable() -> alignment.metrics.CaptureMetrics, called only after
          every axis has finished moving AND its vibration settle delay has
          passed (wait_until_settled), because motion shakes the setup.

Design (kalishlot/MECHANICAL_CONTROL.md, section 3):
- Stages follow the tiers: tier 1 alone, then tiers 1+2, ... Frozen axes are
  skipped (and SafeAxis would refuse them anyway).
- Within a stage: coordinate search. Each axis tries +step then -step; an
  improvement is accepted only if it beats the incumbent by
  accept_sigmas x the measured noise floor. Success grows the step (x1.5),
  failure shrinks it (x0.5). After a pass over >= 2 axes the finite-difference
  gradient gives a joint move along a linear combination of the axes.
- Repeatability: no axis is stepped by less than min_step_sigmas x its
  repeatability_sigma (smaller steps are lost in the landing error). The
  metric, not the commanded position, is the truth: the incumbent is
  re-measured every `remeasure_every` evaluations (drift, landing error), and
  the final return to the best point is verified, with one more fine pass if
  it does not reproduce.
- Outliers: a suspiciously large improvement is re-measured before it is
  accepted (confirm_jump), so one bad capture cannot become the incumbent.
- Invalid measurements (no peak, saturated, ...) count as "worse", never as
  zero; an invalid incumbent stops the loop (signal lost).
- stop() aborts between evaluations; the axes then return to the best point
  (or the start, or stay: `on_abort`).
- Every evaluation is logged (JSON lines in log_dir when given).
- Target objectives (alignment/targets.py, e.g. MarkerTarget) have a goal
  rather than an optimum: when a new incumbent satisfies objective.reached(),
  it is measured confirm_repeats more times in place, and if the mean still
  satisfies it the loop stops there (summary['target_reached']).
  When the objective also reports a measured position (objective.position(ev),
  objective.goal), each stage first steers: probe every axis with a step grown
  until its effect clears the position noise, then move straight at the goal
  by least squares, refining the Jacobian with every move (Broyden). The
  coordinate search follows only if steering stalls. Small steps that drown in
  the noise would otherwise make the coordinate search shrink and give up.
- Objective(good_enough=thr) is a target too: "reached" once the metric is past
  thr. A loop started there measures once and stops, so an inner level of
  alignment/nested.py can "keep the mode symmetric" without chasing noise.
- known_noise skips the noise floor (one 'start' capture instead): for warm
  restarts whose noise was measured already (alignment/nested.py).
- Open-loop axes (no position readback, e.g. Picomotors) do not come back to the
  same place when sent back to the same counter value: forward and backward steps
  differ, so every round trip moves the truth (lab, 2026-11-24: 8-14 px per round
  trip on the cameras, against 0.1 px of camera noise). Returning to an incumbent
  and comparing against its remembered score then chases a ghost. With a target
  that reports a position, such axes are TRACKED instead (track='auto': when every
  active axis is open loop): the measurement is the only truth, nothing ever goes
  back. Probe each axis from where the previous probe left off, then move at the
  goal by least squares from wherever the position really is, learning the
  Jacobian from every real move (Broyden), with a trust region that shrinks after
  a move that did not get closer. Ends reached (confirmed in place), stuck (no
  progress for `stall_moves` moves), at the range edge, or on budget; the axes
  stay where they are ('best' = the last position; summary['end_reason']).
  The Jacobian (partial derivatives of the measured vector by the axes) a
  tracking run ends with is summary['jacobian'] (in the metrics' own units, so
  it survives a change of tolerances). Passing it back as jacobian= skips the
  probes of the next run: it starts moving at the goal at once and keeps
  refining the matrix as before. A matrix that does not cover the run's axes
  and metrics is ignored (the run probes, and says so).
- Stuck axes (tracking): a Picomotor at the end of its travel stalls while its
  counter keeps counting, so the signal simply stops responding to it. Broyden
  then shrinks that axis's column. When a column that clearly responded (when
  probed, or at the last check) falls below stuck_fraction of that reference,
  the axis is checked alone: a step forward (the way it was being pushed), then
  one back, each of 4 probe sizes, a response counting above 2x the probe
  threshold (about 6 sigma). A stop blocks one way only:
      forward moves the signal        -> fine: the reference is refreshed
      forward still, back moves it    -> 'edge' (end of travel)
      neither                         -> 'silent' (motor, cable)
  A probe that never clears the noise gets the same back step (a run that
  starts at the edge); silent both ways there is just an axis that does not
  move these signals, and is not asked about. Columns that never responded are
  not watched, so a real zero column costs nothing; a 'silent' axis whose
  response was never 3x the threshold (a lucky probe of such an axis) is set
  aside without asking. For 'edge' and a clearly responsive 'silent' axis the
  loop calls ask(question) and waits for 'continue' (the person checked or
  re-centred it: its column is restored and the position re-measured),
  'without' (carry on without that axis) or 'stop'. With no ask (scripts) the
  run ends with the reason.
"""

import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


# ------------------------------------------------------------------ objective

@dataclass
class Objective:
    metric: str = 'intensity'
    maximize: bool = True
    constraints: tuple = ()          # (metric, '>=' | '<=', threshold), e.g. ('gaussian_overlap', '>=', 0.9)
    good_enough: float | None = None  # stop once the metric is past this (>= when maximized, else <=)
    confirm_repeats: int = 0         # extra captures in place before good_enough is believed

    def evaluate(self, cm):
        """(score, feasible, reason). score is None when the metric is invalid.
        Higher score is always better (minimized metrics are negated)."""
        m = cm.metrics.get(self.metric)
        if m is None or not m.valid:
            return None, False, f'{self.metric} invalid: {m.reason if m else "missing"}'
        score = m.value if self.maximize else -m.value
        for name, op, thr in self.constraints:
            c = cm.metrics.get(name)
            if c is None or not c.valid:
                return score, False, f'constraint {name} invalid'
            ok = c.value >= thr if op == '>=' else c.value <= thr
            if not ok:
                return score, False, f'constraint {name} {op} {thr} violated ({c.value:.4g})'
        return score, True, ''

    def value_of(self, score):
        return score if self.maximize else -score

    def reached(self, evaluations):
        """good_enough: every evaluation feasible and the mean metric past the threshold."""
        if self.good_enough is None or not evaluations or not all(e.feasible for e in evaluations):
            return False
        vals = [e.metrics.get(self.metric) for e in evaluations]
        if any(v is None for v in vals):
            return False
        mean = sum(vals) / len(vals)
        return mean >= self.good_enough if self.maximize else mean <= self.good_enough


@dataclass
class Evaluation:
    index: int
    positions: dict
    score: float | None
    feasible: bool
    reason: str
    metrics: dict
    kind: str                         # 'noise', 'trial', 'remeasure', 'verify', ...
    time: float = field(default_factory=time.time)

    def better_than(self, other, margin):
        """Feasible beats infeasible; then score by more than `margin`."""
        if self.score is None:
            return False
        if other is None or other.score is None:
            return True
        if self.feasible != other.feasible:
            return self.feasible
        return self.score > other.score + margin


# ----------------------------------------------------------------- axis glue

def _pos(axis):
    return axis.position if hasattr(axis, 'components') else axis.commanded


def _sigma(axis):
    if hasattr(axis, 'components'):        # virtual: the worst component, scaled
        return max(abs(c) * a.limits.repeatability_sigma for a, c in axis.components if c)
    return axis.limits.repeatability_sigma


def _check(axis, target):
    """Raise SafetyError (a ValueError) if moving `axis` to `target` would be refused."""
    if hasattr(axis, 'components'):
        axis.check_delta(target - axis.position)
    else:
        axis.check_target(target)


def _open_loop(axis):
    """No position readback: the counter is not where the axis is."""
    if hasattr(axis, 'components'):
        return any(_open_loop(a) for a, c in axis.components if c)
    info = getattr(axis, 'info', None)
    return info is not None and not info.has_readback


def _default_step(axis):
    if hasattr(axis, 'components'):
        return min(a.limits.max_step / max(abs(c), 1e-12) for a, c in axis.components if c)
    return max(axis.limits.max_step, 10 * axis.limits.repeatability_sigma)


class AlignmentLoop:
    def __init__(self, axes, measure, objective=None, tiers=None, steps=None,
                 accept_sigmas=1.0, min_step_sigmas=3.0, noise_repeats=4,
                 remeasure_every=8, max_evaluations=150, on_abort='best', confirm_jump=10.0,
                 log_dir=None, who='alignment loop', print_fn=print, known_noise=None, stall_passes=2,
                 track='auto', stall_moves=6, jacobian=None, ask=None, stuck_fraction=0.4):
        self.axes = dict(axes)
        self.measure_fn = measure
        self.objective = objective or Objective()
        self.tiers = tiers or [list(self.axes)]
        self.steps = {n: (steps or {}).get(n, _default_step(a)) for n, a in self.axes.items()}
        self.min_steps = {n: max(min_step_sigmas * _sigma(a), 1e-12) for n, a in self.axes.items()}
        self.accept_sigmas = accept_sigmas
        self.confirm_jump = confirm_jump
        self.noise_repeats = noise_repeats
        self.remeasure_every = remeasure_every
        self.max_evaluations = max_evaluations
        self.known_noise = known_noise
        self.stall_passes = stall_passes      # passes without improvement before a stage ends
        self.track = track                    # 'auto' | True | False (see the module docstring)
        self.stall_moves = stall_moves        # tracking: moves without getting closer before it ends
        self.tracked = False
        self.end_reason = ''
        self.jacobian_in = jacobian           # a previous run's summary['jacobian'] (tracking)
        self.jacobian = None                  # the matrix this run ends with (tracking)
        self.jacobian_reused = False
        self.ask = ask                        # question dict -> 'continue' | 'without' | 'stop'
        self.stuck_fraction = stuck_fraction  # tracking: column shrink that triggers a stuck check
        self.without = []                     # axes set aside after a stuck check
        self.on_abort = on_abort
        self.who = who
        self.print = print_fn or (lambda *a, **k: None)
        self.history = []
        self.noise = 0.0
        self.best = None
        self.target_reached = False
        self._last_remeasure = 0
        self._stop = threading.Event()
        self._log_path = None
        if log_dir:
            d = Path(log_dir)
            d.mkdir(parents=True, exist_ok=True)
            self._log_path = d / 'evaluations.jsonl'

    # ------------------------------------------------------------ plumbing
    def stop(self):
        self._stop.set()

    def positions(self):
        return {n: _pos(a) for n, a in self.axes.items()}

    def _settle(self):
        for a in self.axes.values():
            a.wait_until_settled()

    def measure(self, kind):
        self._settle()
        cm = self.measure_fn()
        score, feasible, reason = self.objective.evaluate(cm)
        ev = Evaluation(len(self.history), self.positions(), score, feasible, reason,
                        {k: (m.value if m.valid else None) for k, m in cm.metrics.items()}, kind)
        self.history.append(ev)
        if self._log_path:
            with self._log_path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps(ev.__dict__, default=str) + '\n')
        return ev

    def _move_to(self, target_positions):
        for n, target in target_positions.items():
            a = self.axes[n]
            if abs(_pos(a) - target) > 1e-12:
                a.move_to(target, who=self.who)

    def _budget_left(self):
        return (len(self.history) < self.max_evaluations and not self._stop.is_set()
                and not self.target_reached)

    @property
    def margin(self):
        return self.accept_sigmas * self.noise

    # --------------------------------------------------------------- stages
    def _noise_floor(self):
        if self.known_noise is not None:              # warm restart: the noise is known
            ev = self.measure('start')
            if ev.score is None:
                raise RuntimeError(f'signal lost before starting: {ev.reason}')
            self.noise = float(self.known_noise)
            if self.objective.reached([ev]):
                self.target_reached = True
                self.print('target already reached at the start')
            return ev
        evs = [self.measure('noise') for _ in range(self.noise_repeats)]
        scores = [e.score for e in evs if e.score is not None]
        if len(scores) < 2:
            raise RuntimeError('signal lost before starting: '
                               + '; '.join(sorted({e.reason for e in evs if e.reason})))
        mean = sum(scores) / len(scores)
        self.noise = math.sqrt(sum((s - mean) ** 2 for s in scores) / (len(scores) - 1))
        best = max(evs, key=lambda e: (e.feasible, e.score if e.score is not None else -math.inf))
        best.score = mean                      # the incumbent's value is the mean, not a lucky shot
        self.print(f'noise floor: {self.objective.metric} = {mean:.4g} +- {self.noise:.2g}')
        if hasattr(self.objective, 'reached') and self.objective.reached(evs):
            self.target_reached = True
            self.print('target already reached at the start')
        return best

    def _accept(self, ev):
        """Make ev the incumbent; for a target objective, confirm a hit in place."""
        self.best = ev
        if not hasattr(self.objective, 'reached') or not self.objective.reached([ev]):
            return
        repeats = [ev]
        for _ in range(getattr(self.objective, 'confirm_repeats', 2)):
            if not self._budget_left():
                break
            repeats.append(self.measure('confirm target'))
        scores = [e.score for e in repeats if e.score is not None]
        ev.score = sum(scores) / len(scores)          # the incumbent is the mean, not the lucky shot
        if len(repeats) > getattr(self.objective, 'confirm_repeats', 2) and self.objective.reached(repeats):
            self.target_reached = True
            shown = getattr(self.objective, 'value_of', lambda sc: -sc)(ev.score)
            self.print(f'target reached: {self.objective.metric} = {shown:.4g} '
                       f'(mean of {len(repeats)} captures)')

    def _confirmed(self, ev):
        """A suspiciously large improvement (> confirm_jump x noise and > 5% of the
        incumbent) is measured once more in place; the trial then counts with the
        mean of both, so one outlier capture cannot become the incumbent."""
        if (ev.score is None or self.best is None or self.best.score is None
                or not self._budget_left()):
            return ev
        jump = ev.score - self.best.score
        if jump <= max(self.confirm_jump * self.noise, 0.05 * abs(self.best.score)):
            return ev
        again = self.measure('confirm')
        if again.score is None:
            return again
        again.score = (ev.score + again.score) / 2
        again.feasible = ev.feasible and again.feasible
        return again

    def _remeasure_incumbent(self):
        self._last_remeasure = len(self.history)
        ev = self.measure('remeasure')
        if ev.score is None:
            raise RuntimeError(f'signal lost at the incumbent: {ev.reason}')
        self.best = ev

    def _coordinate_pass(self, active):
        """One pass over the active axes; returns (improved, gradient estimates)."""
        improved = False
        grad = {}
        for n in active:
            if not self._budget_left():
                break
            if self.axes[n].frozen or self.steps[n] < self.min_steps[n]:
                continue
            x0 = self.best.positions[n]
            step = self.steps[n]
            results = {}
            accepted = False
            for sign in (+1, -1):
                target = x0 + sign * step
                try:
                    _check(self.axes[n], target)
                except ValueError:
                    continue                    # the edge of the allowed range: try the other side
                self._move_to({n: target})
                ev = self._confirmed(self.measure('trial'))
                results[sign] = ev
                if ev.better_than(self.best, self.margin):
                    self._accept(ev)
                    self.steps[n] *= 1.5
                    improved = accepted = True
                    break
                if not self._budget_left():
                    break
            if not accepted:
                self._move_to({n: x0})
                self.steps[n] *= 0.5
            if len(results) == 2 and all(r.score is not None for r in results.values()):
                grad[n] = (results[1].score - results[-1].score) / (2 * step)
            if len(self.history) - self._last_remeasure >= self.remeasure_every and self._budget_left():
                self._move_to(self.best.positions)
                self._remeasure_incumbent()
        return improved, grad

    def _gradient_step(self, grad):
        """A joint move along the estimated gradient (a linear combination of axes),
        each axis scaled by its own current step."""
        norm = math.sqrt(sum((g * self.steps[n]) ** 2 for n, g in grad.items()))
        if norm == 0 or not self._budget_left():
            return False
        x0 = dict(self.best.positions)
        target = {n: x0[n] + 1.5 * self.steps[n] * (g * self.steps[n]) / norm for n, g in grad.items()}
        try:
            for n, t in target.items():
                _check(self.axes[n], t)
        except ValueError:
            return False
        self._move_to(target)
        ev = self._confirmed(self.measure('gradient'))
        if ev.better_than(self.best, self.margin):
            self._accept(ev)
            return True
        self._move_to(x0)
        return False

    def _position_noise(self):
        """rms scatter (any dimension) of the position over the noise-floor evaluations."""
        pts = [self.objective.position(e) for e in self.history if e.kind == 'noise']
        pts = [tuple(q) for q in pts if q is not None]
        if len(pts) < 2:
            return 0.0, (pts[0] if pts else None)
        mean = tuple(sum(q[i] for q in pts) / len(pts) for i in range(len(pts[0])))
        rms = math.sqrt(sum(sum((a - b) ** 2 for a, b in zip(q, mean)) for q in pts) / (len(pts) - 1))
        return rms, mean

    def _steer_stage(self, active, probe_doublings=4, max_moves=20):
        """Jacobian steering towards objective.goal (see the module docstring)."""
        import numpy as np
        axes = [n for n in active if not self.axes[n].frozen]
        if not axes or self.best is None:
            return
        position = self.objective.position
        noise, mean_at_start = self._position_noise()
        cur = self.best
        c = np.array(position(cur) if len(self.history) > self.noise_repeats or mean_at_start is None
                     else mean_at_start, dtype=float)
        goal = np.array(self.objective.goal, dtype=float)
        J = np.zeros((goal.size, len(axes)))
        probes = {}
        for i, n in enumerate(axes):                    # probe: how does each axis move the position?
            h = self.steps[n]
            for _ in range(probe_doublings + 1):
                if not self._budget_left():
                    return
                target = cur.positions[n] + h
                try:
                    _check(self.axes[n], target)
                except ValueError:
                    h = -h
                    target = cur.positions[n] + h
                    try:
                        _check(self.axes[n], target)
                    except ValueError:
                        break
                self._move_to({n: target})
                q = position(self.measure('probe'))
                if q is None:
                    break
                d = np.array(q) - c
                J[:, i] = d / h
                probes[n] = abs(h)
                if np.linalg.norm(d) > 3 * noise:
                    break
                h *= 2
            self._move_to(cur.positions)
        if not probes or np.linalg.norm(J) == 0:
            self.print('  steering: the axes do not move the position measurably')
            return
        self.print('  steering: probed ' + ' '.join(f'{n} ({h:.3g})' for n, h in probes.items()))
        for _ in range(max_moves):
            if not self._budget_left():
                return
            dp = np.linalg.lstsq(J, goal - c, rcond=None)[0]
            limit = np.array([8 * probes.get(n, self.steps[n]) for n in axes])
            dp *= min(1.0, float(np.min(limit / np.maximum(np.abs(dp), 1e-12))))   # trust region
            moved = False
            for scale in (1.0, 0.5, 0.25):
                target = {n: cur.positions[n] + scale * dp[i] for i, n in enumerate(axes)}
                try:
                    for n, t in target.items():
                        _check(self.axes[n], t)
                except ValueError:
                    continue
                self._move_to(target)
                ev = self.measure('steer')
                q = position(ev)
                if q is None:
                    self._move_to(cur.positions)
                    continue
                step = np.array([target[n] - cur.positions[n] for n in axes])
                if step @ step > 0:                     # Broyden: learn from every move
                    J += np.outer((np.array(q) - c) - J @ step, step) / (step @ step)
                if ev.better_than(self.best, self.margin):
                    self._accept(ev)
                    cur, c, moved = ev, np.array(q, dtype=float), True
                    break
                self._move_to(cur.positions)
            if not moved or self.target_reached:
                return

    def _tracking(self, active):
        if not (hasattr(self.objective, 'position') and hasattr(self.objective, 'goal')):
            return False
        if self.track == 'auto':
            moving = [n for n in active if not self.axes[n].frozen]
            return bool(moving) and all(_open_loop(self.axes[n]) for n in moving)
        return bool(self.track)

    def _scale(self):
        import numpy as np
        n = len(self.objective.goal)
        return np.array(getattr(self.objective, '_scale', None) or (1.0,) * n, dtype=float)

    def _previous_jacobian(self, axes):
        """(J in working units, probe sizes) from jacobian=, or None when it does not fit."""
        import numpy as np
        prev = self.jacobian_in
        if not prev:
            return None
        metrics = list(getattr(self.objective, 'metrics', ()))
        try:
            rows = [prev['metrics'].index(m) for m in metrics]
            cols = [prev['axes'].index(n) for n in axes]
        except (KeyError, ValueError):
            self.print('  previous Jacobian does not cover these signals and controls: probing')
            return None
        J = np.array(prev['J'], dtype=float)[np.ix_(rows, cols)] / self._scale()[:, None]
        if not np.all(np.isfinite(J)) or np.linalg.norm(J) == 0:
            self.print('  previous Jacobian is empty: probing')
            return None
        probes = {n: float((prev.get('probes') or {}).get(n, self.steps[n])) for n in axes}
        return J, probes

    def _keep_jacobian(self, J, axes, probes):
        import numpy as np
        self.jacobian = {'metrics': list(getattr(self.objective, 'metrics', ())), 'axes': list(axes),
                         'J': (np.asarray(J) * self._scale()[:, None]).tolist(),
                         'probes': dict(probes), 'time': time.time()}

    def _track_stage(self, active, probe_doublings=4):
        """Steering for open-loop axes: never go back (see the module docstring)."""
        import numpy as np
        self.tracked = True
        axes = [n for n in active if not self.axes[n].frozen]
        position = self.objective.position
        goal = np.array(self.objective.goal, dtype=float)
        noise, mean_at_start = self._position_noise()
        last = self.history[-1]
        if last.kind == 'noise' and mean_at_start is not None:
            c = np.array(mean_at_start, dtype=float)
        elif position(last) is not None:
            c = np.array(position(last), dtype=float)
        else:
            self.end_reason = 'signal lost'
            return
        threshold = max(3 * noise, 1e-9)

        previous = self._previous_jacobian(axes)
        if previous is not None:
            J, probes = previous
            self.jacobian_reused = True
            self.print('  tracking: using the previous Jacobian, no probes')
            return self._track_moves(axes, J, probes, c, goal, noise)
        J = np.zeros((goal.size, len(axes)))
        probes = {}
        excluded = set()
        for i, n in enumerate(axes):             # probe: from where the previous one left off
            while True:
                res = self._probe_axis(n, c, threshold, probe_doublings)
                if res is None:
                    return
                col, size, c, verdict, sign = res
                J[:, i] = col
                if size is not None:
                    probes[n] = size
                if verdict != 'edge':
                    break
                answer = self._ask_stuck(n, 'edge', sign)
                if answer == 'stop':
                    return
                if answer == 'without':
                    excluded.add(i)
                    break
                ev = self.measure('after question')    # 'continue': it may have been turned by hand
                q = position(ev)
                if q is None:
                    self.end_reason = f'signal lost: {ev.reason}'
                    return
                self.best, c = ev, np.array(q, dtype=float)
        if not probes or np.linalg.norm(J) == 0:
            self.end_reason = 'the axes do not move the position measurably'
            self.print(f'  tracking: {self.end_reason}')
            return
        self.print('  tracking: probed ' + ' '.join(f'{n} ({h:.3g})' for n, h in probes.items()))
        return self._track_moves(axes, J, probes, c, goal, noise, excluded)

    def _probe_axis(self, n, c, threshold, probe_doublings):
        """Grow a step on axis n until its effect clears the threshold.
        Returns (column, probe size or None, c, verdict, sign), verdict 'ok', 'silent'
        or 'edge' (still going `sign`, moves the signal going back), or None when the
        run ends (budget, signal lost)."""
        import numpy as np
        axis = self.axes[n]
        start_c, moved, sign, h, last = c.copy(), 0.0, +1, self.steps[n], 0.0
        col = np.zeros_like(c)
        tries = 0
        while tries <= probe_doublings + 1:
            tries += 1
            if not self._budget_left():
                self.end_reason = self.end_reason or 'budget'
                return None
            target = _pos(axis) + sign * h
            try:
                _check(axis, target)
            except ValueError:
                if moved == 0 and sign > 0:
                    sign = -1                    # the range edge: probe the other way
                    continue
                break
            self._move_to({n: target})
            moved += sign * h
            last = sign * h
            ev = self.measure('probe')
            q = self.objective.position(ev)
            if q is None:
                self.end_reason = f'signal lost while probing {n}: {ev.reason}'
                return None
            self.best = ev                       # the latest measurement is the state
            c = np.array(q, dtype=float)
            col = (c - start_c) / moved
            if np.linalg.norm(c - start_c) > threshold:
                return col, abs(moved), c, 'ok', sign
            h *= 2
        if moved == 0:
            return col, None, c, 'silent', sign
        back = self._step_check(n, -last, c, 2 * threshold)   # a stop blocks one way only
        if back is None:
            return None
        state, c, back_col = back
        if state == 'moves':
            return back_col, abs(last), c, 'edge', sign
        return col, abs(moved), c, 'silent', sign

    def _step_check(self, n, delta, c, threshold):
        """Move axis n alone by delta and measure. Returns (state, c, column), state
        'moves' | 'still' | 'refused' (out of range, nothing moved), or None when the
        run ends."""
        import numpy as np
        axis = self.axes[n]
        before = _pos(axis)
        try:
            _check(axis, before + delta)
        except ValueError:
            return 'refused', c, None
        if not self._budget_left():
            self.end_reason = self.end_reason or 'budget'
            return None
        self._move_to({n: before + delta})
        ev = self.measure('stuck check')
        q = self.objective.position(ev)
        if q is None:
            self.end_reason = f'signal lost while checking {n}: {ev.reason}'
            return None
        self.best = ev
        q = np.array(q, dtype=float)
        moved = _pos(axis) - before
        return ('moves' if np.linalg.norm(q - c) > threshold else 'still'), q, (q - c) / moved

    def _stuck_check(self, n, sign, h, c, threshold):
        """Forward (the way it was pushed) then back. Returns (verdict, c, column),
        verdict 'ok' | 'edge' | 'silent', or None when the run ends."""
        fwd = self._step_check(n, sign * h, c, threshold)
        if fwd is None:
            return None
        f_state, c, f_col = fwd
        back = self._step_check(n, -sign * h, c, threshold)
        if back is None:
            return None
        b_state, c, b_col = back
        if f_state == 'moves':
            return 'ok', c, (f_col + b_col) / 2 if b_state == 'moves' else f_col
        if b_state == 'moves':
            # forward refused = at the run's travel limit, not tested: not an edge
            return ('ok' if f_state == 'refused' else 'edge'), c, b_col
        return 'silent', c, None

    def _ask_stuck(self, n, kind, sign):
        """Ask what to do about a stuck axis. 'continue' | 'without' | 'stop'."""
        way = '+' if sign > 0 else '-'
        if kind == 'edge':
            message = (f'{n} no longer moves the signal going {way}, but does going back: '
                       f'probably the end of its travel. Check it (turn the knob back towards '
                       f'the middle if so), then continue.')
            reason = f'{n} at the end of its travel (going {way})?'
        else:
            message = (f'{n} no longer moves the signal in either direction: check the motor '
                       f'and its cable.')
            reason = f'{n} stopped moving the signal'
        self.print(f'  {message}')
        answer = 'stop'
        if self.ask is not None and not self._stop.is_set():
            answer = self.ask({'axis': n, 'kind': kind, 'direction': way, 'message': message})
        if answer not in ('continue', 'without', 'stop') or self._stop.is_set():
            answer = 'stop'
        if answer == 'stop':
            self.end_reason = reason
        elif answer == 'without':
            self.without.append(n)
        self.print(f'  {n}: ' + {'continue': 'continuing', 'without': 'continuing without it',
                                 'stop': 'stopping'}[answer])
        return answer

    def _track_moves(self, axes, J, probes, c, goal, noise, excluded=None):
        """Move at the goal from the measured position c, refining J after every move."""
        import numpy as np
        position = self.objective.position
        try:
            self._track_loop(axes, J, probes, c, goal, noise, position, np, set(excluded or ()))
        finally:
            self._keep_jacobian(J, axes, probes)

    def _watch_stuck(self, axes, J, ref, probes, pushed, c, threshold, excluded):
        """Check every watched axis whose column collapsed (see the module docstring).
        Returns (c, checked, asked, ended)."""
        import numpy as np
        checked = asked = False
        for i, n in enumerate(axes):
            if i in excluded or pushed[i] == 0:
                continue
            size = probes.get(n, self.steps[n])
            r = float(np.linalg.norm(ref[:, i]))
            if r * size <= threshold:            # never clearly responded: a real zero column
                continue
            if np.linalg.norm(J[:, i]) >= self.stuck_fraction * r:
                continue
            sign = 1.0 if pushed[i] > 0 else -1.0
            self.print(f'  {n}: its effect faded, checking it alone')
            # 4 probe sizes move a responsive axis >= 4x the threshold; counting only
            # > 2x (about 6 sigma) keeps noise from passing for a response
            res = self._stuck_check(n, sign, 4 * size, c, 2 * threshold)
            if res is None:
                return c, True, asked, True
            verdict, c, col = res
            checked, pushed[i] = True, 0.0
            if verdict == 'ok':
                J[:, i] = ref[:, i] = col
                self.print(f'  {n} still moves the signal: carrying on')
                continue
            if verdict == 'silent' and r * size < 3 * threshold:
                # its response was never far above the noise: probably a lucky probe of an
                # axis that does not move these signals, not a dead motor. Set it aside.
                J[:, i] = ref[:, i] = 0.0
                excluded.add(i)
                self.without.append(n)
                self.print(f'  {n} moves the signal neither way: carrying on without it '
                           f'(check the motor and cable if it should)')
                continue
            J[:, i] = ref[:, i]                  # the stall taught J nothing about the axis
            asked = True
            answer = self._ask_stuck(n, verdict, sign)
            if answer == 'stop':
                return c, True, True, True
            if answer == 'without':
                excluded.add(i)
        return c, checked, asked, False

    def _track_loop(self, axes, J, probes, c, goal, noise, position, np, excluded):
        threshold = max(3 * noise, 1e-9)
        ref = J.copy()                           # each column as last confirmed (stuck checks)
        pushed = np.zeros(len(axes))             # commanded travel since then
        radius = 1.0                             # trust region, in units of 8x each probe
        best_d = float(np.linalg.norm(c - goal))
        stall = 0
        if self.objective.reached([self.best]):
            self._accept(self.best)
        while self._budget_left():
            c, checked, asked, ended = self._watch_stuck(axes, J, ref, probes, pushed, c,
                                                         threshold, excluded)
            if ended:
                break
            if asked:                            # it may have been turned by hand meanwhile
                ev = self.measure('after question')
                q = position(ev)
                if q is None:
                    self.end_reason = f'signal lost: {ev.reason}'
                    break
                self.best, c = ev, np.array(q, dtype=float)
                stall, radius = 0, 1.0
            if checked:
                best_d = float(np.linalg.norm(c - goal))
            idx = [i for i in range(len(axes)) if i not in excluded]
            if not idx:
                self.end_reason = 'no controls left'
                break
            dp = np.zeros(len(axes))
            dp[idx] = np.linalg.lstsq(J[:, idx], goal - c, rcond=None)[0]
            limit = np.array([radius * 8 * probes.get(n, self.steps[n]) for n in axes])
            dp *= min(1.0, float(np.min(limit / np.maximum(np.abs(dp), 1e-12))))
            target = None
            for scale in (1.0, 0.5, 0.25):
                t = {n: _pos(self.axes[n]) + scale * dp[i] for i, n in enumerate(axes)}
                try:
                    for n, x in t.items():
                        _check(self.axes[n], x)
                except ValueError:
                    continue
                target = t
                break
            if target is None:
                self.end_reason = 'the next move would leave the allowed range'
                break
            before = {n: _pos(self.axes[n]) for n in axes}
            self._move_to(target)
            ev = self.measure('track')
            q = position(ev)
            if q is None:
                self.end_reason = f'signal lost: {ev.reason}'
                break
            q = np.array(q, dtype=float)
            step = np.array([_pos(self.axes[n]) - before[n] for n in axes])
            pushed += step
            if step @ step > 0:                  # Broyden: learn from every real move
                J += np.outer((q - c) - J @ step, step) / (step @ step)   # in place: kept at the end
            d = float(np.linalg.norm(q - goal))
            if d < best_d - self.accept_sigmas * noise:
                best_d, stall, radius = d, 0, min(radius * 1.5, 1.0)
            else:
                stall, radius = stall + 1, radius * 0.5
            c = q
            self._accept(ev)                     # the latest is the incumbent; confirms a hit in place
            if self.target_reached:
                self.end_reason = 'reached'
                break
            if stall >= self.stall_moves:
                self.end_reason = f'stuck: {stall} moves without getting closer'
                break
        else:
            self.end_reason = self.end_reason or ('stopped' if self._stop.is_set() else 'budget')
        self.print(f'  tracking ended: {self.end_reason}')

    def _optimize_stage(self, active):
        self.print(f'stage: {", ".join(active)}')
        if self._tracking(active):
            self._track_stage(active)
            return
        if hasattr(self.objective, 'position') and hasattr(self.objective, 'goal'):
            self._steer_stage(active)
            if self.target_reached:
                return
        stall = 0
        while self._budget_left() and stall < self.stall_passes:
            if all(self.steps[n] < self.min_steps[n] for n in active if not self.axes[n].frozen):
                break
            improved, grad = self._coordinate_pass(active)
            if len(grad) >= 2:
                improved |= self._gradient_step(grad)
            stall = 0 if improved else stall + 1
            self.print(f'  {len(self.history):3d} evals  best {self.best.score:.4g}  '
                       f'steps ' + ' '.join(f'{n}={self.steps[n]:.3g}' for n in active))

    # ------------------------------------------------------------------ run
    def run(self):
        for axis in self.axes.values():         # relative axes: travel limits count from here
            if hasattr(axis, 'start_run'):
                axis.start_run(self.who)
        start = self.positions()
        t0 = time.time()
        aborted = False
        try:
            self.best = self._noise_floor()
            self._move_to(self.best.positions)
            seen = []
            for tier in self.tiers:
                seen += [n for n in tier if n in self.axes and n not in seen]
                active = [n for n in seen if not self.axes[n].frozen]
                if active:
                    self._optimize_stage(active)
                if self._stop.is_set() or self.target_reached:
                    break
            aborted = self._stop.is_set()
            # a reached target was confirmed in place; tracked open-loop axes cannot go back
            if not aborted and not self.target_reached and not self.tracked:
                self._finish()
        except Exception:
            aborted = True
            raise
        finally:
            if aborted and self.on_abort in ('best', 'start'):
                target = start if self.on_abort == 'start' or self.best is None else self.best.positions
                self._stop.clear()
                try:
                    self._move_to(target)
                except Exception as e:      # never mask the original error
                    self.print(f'return after abort failed: {e}')
        return {'start': start, 'best': self.best.positions if self.best else None,
                'best_score': self.best.score if self.best else None,
                'noise': self.noise, 'evaluations': len(self.history),
                'target_reached': self.target_reached,
                'end_reason': ('reached' if self.target_reached
                               else self.end_reason or ('stopped' if aborted else '')),
                'tracked': self.tracked, 'without': list(self.without),
                'jacobian': self.jacobian, 'jacobian_reused': self.jacobian_reused,
                'aborted': aborted, 'seconds': time.time() - t0}

    def _finish(self):
        """Go to the best point and verify it reproduces; one fine pass if not."""
        self._move_to(self.best.positions)
        recorded = self.best.score
        ev = self.measure('verify')
        if ev.score is not None and ev.score >= recorded - 2 * max(self.noise, 1e-12):
            self.best = ev
            self.print(f'verified best: {ev.score:.4g} (recorded {recorded:.4g})')
            return
        self.print(f'best did not reproduce ({ev.score} vs {recorded:.4g}); fine pass')
        self.best = ev
        for n in self.axes:
            self.steps[n] = max(self.min_steps[n] * 1.01, self.steps[n])
        in_tiers = {n for tier in self.tiers for n in tier}
        active = [n for n in self.axes if n in in_tiers and not self.axes[n].frozen]
        self._coordinate_pass(active)
        self._move_to(self.best.positions)


# ------------------------------------------------------------------ 1D scan

def scan_axis(axis, positions, measure, objective=None, repeats=1, return_to='best',
              who='1D scan'):
    """Measure the objective at each position of one axis (sorted ascending,
    so every point is approached from the same side), after the vibration
    settle delay. Returns a list of dicts and leaves the axis at the best point
    (return_to='best'), back at the start ('start'), or at the last point (None).

    Also the lab's characterization tool: repeat a scan up and down to see the
    hysteresis, or with repeats > 1 at fixed points to see the repeatability."""
    objective = objective or Objective()
    if hasattr(axis, 'start_run'):
        axis.start_run(who)
    start = _pos(axis)
    rows = []
    for x in sorted(float(p) for p in positions):
        _check(axis, x)
        axis.move_to(x, who=who)
        for r in range(repeats):
            axis.wait_until_settled()
            cm = measure()
            score, feasible, reason = objective.evaluate(cm)
            rows.append({'target': x, 'commanded': _pos(axis), 'repeat': r, 'score': score,
                         'feasible': feasible, 'reason': reason,
                         'metrics': {k: (m.value if m.valid else None) for k, m in cm.metrics.items()}})
    if return_to == 'start':
        axis.move_to(start, who=who)
    elif return_to == 'best':
        good = [r for r in rows if r['score'] is not None]
        if good:
            axis.move_to(max(good, key=lambda r: (r['feasible'], r['score']))['target'], who=who)
    return rows
