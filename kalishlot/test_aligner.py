"""Hardware-free tests of the aligner box (adapters/aligner.py).

Two fake cameras (centre of mass + markers) whose spots move linearly with the
four simulated axes of a real MotionAxesAdapter, all in one fake registry.

    python test_aligner.py
"""

import random
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapters.aligner import AlignerAdapter  # noqa: E402
from adapters.motion_axes import MotionAxesAdapter  # noqa: E402
from motion import AxisLimits  # noqa: E402

J = np.array([[0.050, 0.004, 0.030, -0.002],
              [0.003, -0.045, 0.001, 0.028],
              [0.020, 0.001, 0.060, 0.003],
              [-0.002, 0.025, 0.004, 0.055]])
START = np.array([1000.0, 760.0, 1120.0, 790.0])
GOAL = {'basler_camera:1': (1077.1, 705.8), 'ximea_camera:2': (1051.0, 844.6)}


class FakeCamera:
    """What the aligner uses of a camera adapter: com_samples, com_describe,
    lease('com'), describe()['markers']."""

    def __init__(self, device_id, rows, motion, slow_s=0.0):
        self.device_id, self.rows, self.motion = device_id, rows, motion
        self.com = False
        self.slow_s = slow_s
        self.rng = random.Random(hash(device_id) % 1000)

    def describe(self):
        x, y = GOAL[self.device_id]
        return {'markers': [{'id': 'm1', 'label': 'target', 'x': x, 'y': y}]}

    def com_describe(self):
        return {'com': self.com, 'com_cut': 0.2}

    def com_command(self, name, args):
        return None

    def lease(self, feature, seconds=None):
        assert feature == 'com'
        self.com = True

    def command(self, name, args):
        raise AssertionError(f'the aligner sent {name!r}: nothing is switched on in the box')

    def com_samples(self, n=1, since=None, timeout=5.0):
        self.com = True                  # a request is a need (camera_demand.py)
        time.sleep(self.slow_s)
        p = np.array([self.motion.axes[f'p{c}']._raw.true_position for c in range(1, 5)])
        s = START + J @ p
        x, y = s[self.rows[0]], s[self.rows[1]]
        return [{'valid': True, 'clipped': False, 'counts': 1e5, 'frame_time_s': time.time(),
                 'sensor_x': x + self.rng.gauss(0, 0.1), 'sensor_y': y + self.rng.gauss(0, 0.1)}
                for _ in range(n)]


LOGS = Path(tempfile.mkdtemp(prefix='aligner-test-runs-'))   # never the lab's alignment/runs


def make_world(slow_s=0.0, open_loop=False, stops=None):
    """open_loop: Picomotor-like axes (no readback, backward steps 20% short, 10% jitter)."""
    lim = AxisLimits(min=-10000, max=10000, max_step=200, max_slew=1e9, settle_s=0.0,
                     vibration_settle_s=0.0)
    extra = dict(has_readback=False, backward_scale=0.8, step_jitter=0.1) if open_loop else {}
    cfg = {f'p{c}': {'driver': 'simulated', 'address': f'sim:{c}',
                     'options': dict(units='steps', kind='position', start=0.0, seed=c,
                                     stops=(stops or {}).get(f'p{c}'), **extra),
                     'limits': lim}
           for c in range(1, 5)}
    motion = MotionAxesAdapter('simulated', config=cfg)
    motion.open()
    devices = {'motion_axes:simulated': motion,
               'basler_camera:1': FakeCamera('basler_camera:1', (0, 1), motion, slow_s),
               'ximea_camera:2': FakeCamera('ximea_camera:2', (2, 3), motion, slow_s)}
    aligner = AlignerAdapter('main')
    aligner.runs_dir = LOGS
    aligner.registry = lambda: (devices, {})
    events = aligner.add_listener()
    return aligner, motion, devices, events


def setup_rows(tol=0.5):
    rows = []
    for dev in GOAL:
        for q, c in (('com_x', 'x'), ('com_y', 'y')):
            rows.append({'signal': f'{dev}/{q}', 'goal': 'goto', 'tolerance': tol,
                         'value': {'kind': 'marker', 'device_id': dev, 'marker': 'target', 'coord': c}})
    return {'levels': [{'rows': rows, 'controls': [{'axis': f'p{c}', 'step': None} for c in range(1, 5)]}],
            'fields': {'delay_s': 0.0, 'samples': 5, 'max_evaluations': 60}}


def wait_idle(aligner, timeout=30):
    deadline = time.time() + timeout
    while aligner.state != 'idle' or (aligner._worker and aligner._worker.is_alive()):
        assert time.time() < deadline, 'run did not end'
        time.sleep(0.02)


def spots(motion):
    p = np.array([motion.axes[f'p{c}']._raw.true_position for c in range(1, 5)])
    return START + J @ p


def test_catalog_lists_signals_controls_markers():
    aligner, motion, devices, _ = make_world()
    cat = aligner.describe()['catalog']
    ids = {s['id'] for s in cat['signals']}
    assert {'basler_camera:1/com_x', 'ximea_camera:2/com_y'} <= ids
    assert [c['axis'] for c in cat['controls']] == ['p1', 'p2', 'p3', 'p4']
    assert cat['markers']['basler_camera:1'][0]['label'] == 'target'


def test_dry_run_moves_nothing():
    aligner, motion, devices, _ = make_world()
    aligner.command('set_setup', {'setup': setup_rows()})
    rows = aligner.command('dry_run', {})['rows']
    assert np.allclose([r['miss'] for r in rows], [-77.1, 54.2, 69.0, -54.4], atol=1.0), rows
    assert all(r['ok'] is False for r in rows)
    assert all(motion.axes[f'p{c}'].position == 0 for c in range(1, 5))
    assert devices['basler_camera:1'].com          # the centre of mass was asked for


def test_run_reaches_every_marker_within_its_tolerance():
    aligner, motion, devices, events = make_world()
    aligner.command('set_setup', {'setup': setup_rows(tol=0.5)})
    aligner.command('start', {})
    assert motion.owner == 'aligner'
    try:
        motion.command('move_by', {'axis': 'p1', 'delta': 10, 'who': 'jog box'})
    except ValueError as e:
        assert 'in use by aligner' in str(e)
    else:
        raise AssertionError('the jog box moved an axis during a run')
    wait_idle(aligner)
    assert aligner.result['summary']['target_reached'], aligner.result
    miss = spots(motion) - np.array([*GOAL['basler_camera:1'], *GOAL['ximea_camera:2']])
    assert np.all(np.abs(miss) <= 0.5), miss
    assert motion.owner is None
    kinds = set()
    while not events.empty():
        kinds.add(events.get_nowait()['type'])
    assert {'status', 'evaluation', 'result'} <= kinds, kinds


def test_pause_resume_and_stop_returns_to_best():
    aligner, motion, devices, _ = make_world(slow_s=0.05)
    aligner.command('set_setup', {'setup': setup_rows(tol=0.01)})   # tighter than the noise
    aligner.command('start', {})
    while len(aligner.history) < 6:
        time.sleep(0.01)
    aligner.command('pause', {})
    time.sleep(0.3)
    n = len(aligner.history)
    time.sleep(0.3)
    assert len(aligner.history) <= n + 1 and aligner.state == 'paused'
    aligner.command('resume', {})
    while len(aligner.history) < n + 3:
        time.sleep(0.01)
    aligner.command('stop', {'on_abort': 'best'})
    wait_idle(aligner)
    s = aligner.result['summary']
    assert s['aborted'] and not s['target_reached'], s
    best = s['best']
    assert all(abs(motion.axes[a].commanded - best[a]) < 1e-9 for a in best), (best,)
    assert motion.owner is None


def test_estop_ends_the_run():
    aligner, motion, devices, _ = make_world(slow_s=0.05)
    aligner.command('set_setup', {'setup': setup_rows(tol=0.01)})
    aligner.command('start', {})
    while len(aligner.history) < 6:
        time.sleep(0.01)
    motion.command('estop', {'who': 'jog box'})       # always allowed
    wait_idle(aligner)
    assert aligner.result['error'] or aligner.result['summary'].get('aborted'), aligner.result
    assert motion.owner is None
    try:
        aligner.command('start', {})
    except ValueError as e:
        assert 'E-stopped' in str(e)
    else:
        raise AssertionError('started with E-stopped axes')
    assert motion.owner is None


def test_refusals():
    aligner, motion, devices, _ = make_world()
    s = setup_rows()
    s['levels'].append({'rows': [], 'controls': []})
    aligner.command('set_setup', {'setup': s})
    try:
        aligner.command('start', {})
    except ValueError as e:
        assert 'nested' in str(e)
    else:
        raise AssertionError('started a nested run')
    s = setup_rows()
    s['levels'][0]['controls'] = [{'axis': 'nope'}]
    aligner.command('set_setup', {'setup': s})
    try:
        aligner.command('start', {})
    except ValueError as e:
        assert 'not open' in str(e)
    else:
        raise AssertionError('started with a missing control')
    assert motion.owner is None


def test_catalog_follows_boxes_opened_later():
    aligner, motion, devices, events = make_world()
    del devices['motion_axes:simulated']               # the aligner opened first
    aligner.CATALOG_POLL_S = 0.05
    aligner.open()
    try:
        assert aligner.describe()['catalog']['controls'] == []
        devices['motion_axes:simulated'] = motion      # then the motion box
        deadline = time.time() + 2
        cat = None
        while time.time() < deadline and cat is None:
            try:
                e = events.get(timeout=0.1)
            except Exception:
                continue
            if e['type'] == 'catalog':
                cat = e['catalog']
        assert cat and [c['axis'] for c in cat['controls']] == ['p1', 'p2', 'p3', 'p4'], cat
        motion.axes['p1'].move_by(50, who='test')      # a position alone: no new catalog
        time.sleep(0.3)
        assert not any(events.get_nowait()['type'] == 'catalog' for _ in range(events.qsize()))
    finally:
        aligner.close()


def test_disabled_row_is_ignored():
    aligner, motion, devices, _ = make_world()
    s = setup_rows(tol=0.5)
    s['levels'][0]['rows'][3]['enabled'] = False          # ximea y: kept, not used
    aligner.command('set_setup', {'setup': s})
    rows = aligner.command('dry_run', {})['rows']
    assert [r['row'] for r in rows] == [1, 2, 3], rows
    aligner.command('start', {})
    wait_idle(aligner)
    assert aligner.result['summary']['target_reached'], aligner.result
    miss = spots(motion) - np.array([*GOAL['basler_camera:1'], *GOAL['ximea_camera:2']])
    assert np.all(np.abs(miss[:3]) <= 0.5), miss
    assert all(len(ev['rows']) == 3 for ev in aligner.history)
    assert aligner.setup['levels'][0]['rows'][3]['enabled'] is False   # still in the table


def test_steps_used_are_reported():
    aligner, motion, devices, _ = make_world()
    aligner.command('set_setup', {'setup': setup_rows()})
    aligner.command('start', {})
    wait_idle(aligner)
    used = aligner.result['steps_used']
    assert set(used) == {'p1', 'p2', 'p3', 'p4'} and all(v > 0 for v in used.values()), used
    assert all(abs(used[n] - motion.axes[n].travel_used) < 1e-6 for n in used), used
    assert any(LOGS.glob('*/evaluations.jsonl'))       # the log went to the test folder


def test_previous_matrix_skips_the_probes():
    aligner, motion, devices, events = make_world(open_loop=True)
    s = setup_rows(tol=1.0)
    aligner.command('set_setup', {'setup': s})
    aligner.command('start', {})
    wait_idle(aligner)
    first = aligner.result['summary']
    assert first['tracked'] and first['target_reached'] and not first['jacobian_reused'], aligner.result
    assert aligner.jacobian and aligner.describe()['jacobian']['axes'] == ['p1', 'p2', 'p3', 'p4']
    n_first = first['evaluations']
    for a in motion.axes.values():                     # walk the spots away again
        a.move_by(300.0, who='test')
    s['fields']['reuse_jacobian'] = True
    aligner.command('set_setup', {'setup': s})
    aligner.command('start', {})
    wait_idle(aligner)
    second = aligner.result['summary']
    assert second['jacobian_reused'] and second['target_reached'], aligner.result
    assert second['evaluations'] < n_first, (second['evaluations'], n_first)
    other = AlignerAdapter('main')                     # the matrix survives a restart
    other.restore_settings(aligner.settings_snapshot())
    assert other.jacobian == aligner.jacobian


def wait_state(aligner, state, timeout=30):
    deadline = time.time() + timeout
    while aligner.state != state:
        assert time.time() < deadline, f'never {state} (now {aligner.state})'
        time.sleep(0.02)


# reaching the markers takes p1 ~ +2700 steps; its knob ends at +1000
STOPS = {'p1': (-1e9, 1000.0)}


def test_stuck_axis_asks_and_continues_after_the_knob_is_turned():
    aligner, motion, devices, events = make_world(open_loop=True, stops=STOPS)
    aligner.command('set_setup', {'setup': setup_rows(tol=1.0)})
    aligner.command('start', {})
    wait_state(aligner, 'asking')
    q = aligner.describe()['question']
    assert q['axis'] == 'p1' and q['kind'] == 'edge', q
    n = len(aligner.history)
    time.sleep(0.3)
    assert len(aligner.history) == n, 'the run went on while asking'
    motion.axes['p1']._raw.stops = None            # a person turns the knob back
    aligner.command('answer', {'choice': 'continue'})
    wait_idle(aligner)
    s = aligner.result['summary']
    assert s['target_reached'] and aligner.question is None, aligner.result
    seen = [e for e in (events.get_nowait() for _ in range(events.qsize())) if e.get("type") == "question"]
    assert seen[0]['question']['axis'] == 'p1' and seen[-1]['question'] is None, seen


def test_stuck_axis_answers_without_and_stop():
    for choice in ('without', 'stop'):
        aligner, motion, devices, events = make_world(open_loop=True, stops=STOPS)
        aligner.command('set_setup', {'setup': setup_rows(tol=1.0)})
        aligner.command('start', {})
        wait_state(aligner, 'asking')
        aligner.command('answer', {'choice': choice})
        wait_idle(aligner)
        s = aligner.result['summary']
        if choice == 'without':
            assert s['without'] == ['p1'], aligner.result
        else:
            assert 'p1 at the end of its travel' in s['end_reason'], aligner.result
    try:
        aligner.command('answer', {'choice': 'continue'})
    except ValueError:
        pass
    else:
        raise AssertionError('an answer with no question was accepted')


def test_stop_button_while_asking():
    aligner, motion, devices, events = make_world(open_loop=True, stops=STOPS)
    aligner.command('set_setup', {'setup': setup_rows(tol=1.0)})
    aligner.command('start', {})
    wait_state(aligner, 'asking')
    aligner.command('stop', {'on_abort': 'stay'})
    wait_idle(aligner, timeout=10)
    assert aligner.question is None and not aligner.result['summary']['target_reached']


def test_settings_persist():
    aligner, *_ = make_world()
    aligner.command('set_setup', {'setup': setup_rows()})
    snap = aligner.settings_snapshot()
    other = AlignerAdapter('main')
    other.restore_settings(snap)
    assert other.setup['levels'] == setup_rows()['levels']
    assert other.setup['fields']['on_abort'] == 'best'


def test_return_to_before_the_run():
    aligner, motion, devices, events = make_world()
    try:
        aligner.command('return_to_start', {})
    except ValueError as e:
        assert 'nothing to return to' in str(e)
    else:
        raise AssertionError('returned with no run behind')
    for c in range(1, 5):                     # start somewhere other than 0
        motion.axes[f'p{c}'].move_to(10.0 * c, who='test')
    before = {f'p{c}': 10.0 * c for c in range(1, 5)}
    s = setup_rows()
    s['fields']['max_evaluations'] = 25
    aligner.command('set_setup', {'setup': s})
    aligner.command('start', {})
    wait_idle(aligner)
    assert aligner.describe()['before_run']['positions'] == before
    after = {n: motion.axes[n].commanded for n in before}
    assert after != before, 'the run moved nothing'
    # kept with the settings, so it survives a restart
    other = AlignerAdapter('main')
    other.restore_settings(aligner.settings_snapshot())
    assert other.before_run['positions'] == before
    aligner.command('return_to_start', {})
    wait_idle(aligner)
    assert {n: motion.axes[n].commanded for n in before} == before
    assert motion.owner is None, 'the motion box is released'
    assert any(e.get('type') == 'status' and e.get('state') == 'returning'
               for e in drain(events))


def grid_setup(n=3, axes=('p1', 'p2'), step=10.0, rows=None):
    s = setup_rows()
    s['levels'][0]['controls'] = [{'axis': a, 'step': step} for a in axes]
    s['fields']['grid_n'] = n
    if rows is not None:
        s['levels'][0]['rows'] = rows
    return s


def test_grid_scan_visits_every_point_and_stays():
    for n in (1, 3, 4):
        aligner, motion, devices, _ = make_world()
        motion.axes['p1'].move_to(100.0, who='test')
        aligner.command('set_setup', {'setup': grid_setup(n)})
        aligner.command('start_grid', {})
        wait_idle(aligner)
        assert not aligner.result['error'], aligner.result
        seen = [(e['positions']['p1'], e['positions']['p2']) for e in aligner.history]
        offsets = [10.0 * (i - n // 2) for i in range(n)]
        assert len(seen) == n * n and set(seen) == {(100 + a, b) for a in offsets for b in offsets}, seen
        assert all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 10 for a, b in zip(seen, seen[1:])), seen
        assert all(r['value'] is not None for e in aligner.history for r in e['rows'])
        assert (motion.axes['p1'].commanded, motion.axes['p2'].commanded) == seen[-1]
        assert motion.axes['p3'].commanded == 0 and motion.owner is None
        logs = max(LOGS.glob('*-grid/evaluations.jsonl'), key=lambda p: p.stat().st_mtime)
        assert len(logs.read_text().splitlines()) >= n * n
        aligner.command('return_to_start', {})
        wait_idle(aligner)
        assert motion.axes['p1'].commanded == 100 and motion.axes['p2'].commanded == 0


def test_grid_scan_needs_no_measurable_signal():
    gone = [{'signal': 'picoscope:gone/fund_D', 'goal': 'max', 'value': {}}]
    for rows in ([], gone):
        aligner, motion, devices, _ = make_world()
        aligner.command('set_setup', {'setup': grid_setup(2, rows=rows)})
        aligner.command('start_grid', {})
        wait_idle(aligner)
        assert not aligner.result['error'] and len(aligner.history) == 4, aligner.result
        assert all(r['value'] is None and r['reason'] for e in aligner.history for r in e['rows'])


def test_grid_scan_refusals_move_nothing():
    aligner, motion, devices, _ = make_world()
    for bad in (grid_setup(0), grid_setup(2.5), grid_setup(None), grid_setup(axes=()),
                grid_setup(5, step=6000.0)):               # corners at +-12000: out of range
        aligner.command('set_setup', {'setup': bad})
        try:
            aligner.command('start_grid', {})
        except ValueError:
            pass
        else:
            raise AssertionError(f'started {bad["fields"]}')
        assert motion.owner is None and aligner.state == 'idle'
    assert all(a.travel_used == 0 for a in motion.axes.values())


def test_grid_pause_stop_and_recorded_states():
    aligner, motion, devices, events = make_world(slow_s=0.05)
    aligner.command('set_setup', {'setup': grid_setup(5)})
    aligner.command('start_grid', {})
    while len(aligner.history) < 4:
        time.sleep(0.005)
    aligner.command('pause', {})
    time.sleep(0.3)                                # the measurement under way ends
    here = {a: motion.axes[a].commanded for a in ('p1', 'p2')}
    assert aligner.history[-1]['positions'] == here, 'paused: it moved on from the point'
    state = aligner.command('record_state', {})['state']
    assert state['positions'] == here and state['index'] == aligner.history[-1]['index']
    assert state['rows'] == aligner.history[-1]['rows']
    aligner.command('resume', {})
    while {a: motion.axes[a].commanded for a in here} == here:
        time.sleep(0.001)
    second = aligner.command('record_state', {})['state']    # while its point is measured
    while len(aligner.history) < 12:
        time.sleep(0.005)
    assert second['index'] is None                 # known once the measurement is done
    got = aligner.states[1]
    assert got['index'] == state['index'] + 1 and got['rows'], got
    try:
        aligner.command('go_to_state', {'id': 1})
    except ValueError as e:
        assert 'in progress' in str(e)
    else:
        raise AssertionError('moved to a state during a run')
    aligner.command('stop', {'on_abort': 'best'})
    wait_idle(aligner)
    assert aligner.result['summary']['aborted'] and len(aligner.history) < 25
    assert aligner.history[-1]['positions'] == {a: motion.axes[a].commanded for a in here}
    other = AlignerAdapter('main')                 # recorded states survive a restart
    other.restore_settings(aligner.settings_snapshot())
    assert other.states == aligner.states and len(other.states) == 2
    aligner.command('go_to_state', {'id': 1})
    wait_idle(aligner)
    assert {a: motion.axes[a].commanded for a in here} == here and motion.owner is None
    idle = aligner.command('record_state', {})['state']      # with no run: also fine
    assert idle['id'] == 3 and idle['positions'] == here
    aligner.command('delete_state', {'id': 1})
    assert [s['id'] for s in aligner.states] == [2, 3]
    aligner.command('delete_state', {})
    assert aligner.states == []


def test_grid_estop_ends_it():
    aligner, motion, devices, _ = make_world(slow_s=0.05)
    aligner.command('set_setup', {'setup': grid_setup(5)})
    aligner.command('start_grid', {})
    while len(aligner.history) < 3:
        time.sleep(0.005)
    motion.command('estop', {})
    wait_idle(aligner)
    assert 'E-stop' in aligner.result['error'] and motion.owner is None, aligner.result


def drain(queue):
    out = []
    while not queue.empty():
        out.append(queue.get_nowait())
    return out


def main():
    tests = [(k, v) for k, v in globals().items() if k.startswith('test_') and callable(v)]
    for name, fn in tests:
        fn()
        print(f'ok  {name}')
    print(f'{len(tests)} aligner tests passed')


if __name__ == '__main__':
    main()
