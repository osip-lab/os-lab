"""Hardware-free tests of the analysis box (adapters/analysis.py).

A fake camera (fit / CoM events, frames through a frame tap), a fake scope (a sine in a ring) and
a fake motion box, all in one fake registry.

    python test_analysis.py
"""

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapters.analysis import AnalysisAdapter, shown_points  # noqa: E402
from adapters.base import DeviceAdapter  # noqa: E402


class FakeCamera(DeviceAdapter):
    type_name = 'dummy_camera'
    display_name = 'Fake camera'
    PIXEL_SIZE_MM = 0.005

    def __init__(self, address):
        super().__init__(address)
        self.commands = []
        self.holders = {'fit': set(), 'com': set()}
        self._frame_taps = ()

    def fit_command(self, *a): pass
    def com_command(self, *a): pass
    def require(self, feature, holder): self.holders[feature].add(holder)
    def release(self, feature, holder): self.holders[feature].discard(holder)

    # the same frame-tap contract as CameraAdapterBase
    def add_frame_tap(self, callback):
        self._frame_taps = self._frame_taps + (callback,)

    def remove_frame_tap(self, callback):
        self._frame_taps = tuple(t for t in self._frame_taps if t != callback)

    def frame(self, frame):
        for tap in self._frame_taps:
            tap(frame)

    def command(self, name, args):
        self.commands.append(name)
        return {'ok': True}

    def fit(self, w_major, w_minor):
        self.emit({'type': 'fit', 'success': True,
                   'params': {'w_major': w_major, 'w_minor': w_minor, 'x_0': 10.0, 'y_0': 20.0,
                              'major_axis_deg': 5.0, 'amplitude': 100.0}})

    def fit_failed(self):
        self.emit({'type': 'fit', 'success': False, 'reason': 'did not converge'})


class FakeScope:
    """What the analysis reads of PicoScope4000A: a streaming sine on channel A."""

    def __init__(self, rate=1000.0):
        self.sample_rate_hz = rate
        self.stream_generation = 1
        self.channels = {'A': {'enabled': True, 'range_v': 1.0}, 'B': {'enabled': False}}
        self.start = time.time() - 30.0        # 30 s already in the ring

    def samples_written(self, name):
        if not self.channels[name]['enabled']:
            return None
        return int((time.time() - self.start) * self.sample_rate_hz)

    def sample_at_host_time(self, t):
        return (t - self.start) * self.sample_rate_hz

    def read_span(self, name, start, stop):
        i = np.arange(start, stop)
        return (16000 * np.sin(2 * np.pi * i / self.sample_rate_hz)).astype(np.int16)

    def to_volts(self, name, adc):
        return adc.astype(np.float64) / 32767 * self.channels[name]['range_v']


class FakeScopeAdapter(DeviceAdapter):
    type_name = 'picoscope'
    display_name = 'PicoScope'

    def __init__(self, address):
        super().__init__(address)
        self.scope = FakeScope()


class FakeAxis:
    def __init__(self):
        self.position = 1.5

    def describe(self):
        return {'position': self.position, 'units': 'V'}


class FakeMotion(DeviceAdapter):
    type_name = 'motion_axes'
    display_name = 'Motion'

    def __init__(self, address):
        super().__init__(address)
        self.axes = {'x1': FakeAxis()}


def make(devices):
    box = AnalysisAdapter('main')
    box.registry = lambda: (devices, {})
    box.names = lambda: {'dummy_camera:1': 'near camera'}
    devices['analysis:main'] = box
    return box


def wait_for(predicate, what, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError(f'timed out waiting for {what}')


def rows_of(box):
    return {r['id']: r for r in box.traces_event()['rows']}


def test_catalog():
    devices = {'dummy_camera:1': FakeCamera('1'), 'picoscope:S1': FakeScopeAdapter('S1'),
               'motion_axes:m': FakeMotion('m')}
    box = make(devices)
    cat = {b['device_id']: b for b in box.catalog()['boxes']}
    assert set(cat) == {'dummy_camera:1', 'picoscope:S1', 'motion_axes:m'}, cat.keys()
    assert cat['dummy_camera:1']['name'] == 'near camera'
    assert [q['key'] for q in cat['picoscope:S1']['quantities']] == ['ch.A', 'fund.A'], \
        'only enabled channels'
    keys = [q['key'] for q in cat['dummy_camera:1']['quantities']]
    assert 'fit.w_major' in keys and 'fit.ratio' in keys and 'levels.p99' in keys
    print('catalog ok')


def test_camera_rows():
    camera = FakeCamera('1')
    devices = {'dummy_camera:1': camera}
    box = make(devices)
    box.command('set_setup', {'setup': {'rows': [
        {'id': 'a', 'device_id': 'dummy_camera:1', 'quantity': 'fit.w_major'},
        {'id': 'b', 'device_id': 'dummy_camera:1', 'quantity': 'fit.ratio'}], 'window_s': 30}})
    box.open()
    try:
        wait_for(lambda: camera.holders['fit'] == {box}, 'the fit to be required')
        wait_for(lambda: 'dummy_camera:1' in box._camera_listeners, 'the listener')
        camera.fit(200.0, 100.0)
        wait_for(lambda: rows_of(box)['a']['last'] is not None, 'a fit value')
        rows = rows_of(box)
        assert math.isclose(rows['a']['last'], 1000.0), rows['a']      # 200 px * 5 um
        assert rows['a']['unit'] == 'um'
        assert math.isclose(rows['b']['last'], 2.0) and rows['b']['unit'] == 'ratio'
        camera.fit_failed()
        wait_for(lambda: rows_of(box)['a']['v'][-1] is None, 'a gap after a failed fit')
        camera.fit(210.0, 100.0)
        wait_for(lambda: rows_of(box)['a']['v'][-1] is not None, 'the line to resume')
        assert rows_of(box)['a']['v'].count(None) == 1
        # a closed box is a gap and a note; the row keeps its unit
        del devices['dummy_camera:1']
        wait_for(lambda: rows_of(box)['a']['note'] == 'box closed', 'the closed note')
        assert rows_of(box)['a']['unit'] == 'um'
        # reopened: a new adapter object is set up again
        camera2 = FakeCamera('1')
        devices['dummy_camera:1'] = camera2
        wait_for(lambda: camera2.holders['fit'] == {box}, 'the fit required on the reopened camera')
        wait_for(lambda: box._camera_listeners.get('dummy_camera:1', (None,))[0] is camera2, 'the new listener')
        camera2.fit(300.0, 150.0)
        wait_for(lambda: rows_of(box)['a']['last'] == 1500.0, 'values from the reopened camera')
        assert not camera._listeners, 'the old camera listener was removed'
    finally:
        box.close()
    assert not camera2._listeners, 'close removes the listener'
    assert not camera2.holders['fit'], 'close releases the fit'
    assert not camera.commands and not camera2.commands, 'nothing switched on in the camera box'
    print('camera rows ok')


def test_frame_rows():
    """Intensity is measured here from the frames: no camera feature switched on."""
    camera = FakeCamera('1')
    devices = {'dummy_camera:1': camera}
    box = make(devices)
    box.command('set_setup', {'setup': {'rows': [
        {'id': 'p', 'device_id': 'dummy_camera:1', 'quantity': 'levels.p99'},
        {'id': 'm', 'device_id': 'dummy_camera:1', 'quantity': 'levels.median'},
        {'id': 'x', 'device_id': 'dummy_camera:1', 'quantity': 'levels.max'}], 'window_s': 30}})
    box.open()
    try:
        wait_for(lambda: len(camera._frame_taps) == 1, 'one tap for the three rows')
        frame = np.full((100, 100), 100, dtype=np.uint16)
        frame[:5, :5] = 2000          # 25 bright pixels of 10000: above the 99th percentile
        frame[0, 0] = 4095
        camera.frame(frame)
        wait_for(lambda: rows_of(box)['x']['last'] is not None, 'a measured frame')
        rows = rows_of(box)
        assert rows['m']['last'] == 100.0 and rows['x']['last'] == 4095.0, rows
        assert rows['p']['last'] == 100.0, rows['p']         # 0.25% bright: the 99% is background
        assert rows['p']['unit'] == 'counts'
        assert not camera.commands, f'nothing switched on in the camera box: {camera.commands}'
        assert not camera._listeners, 'no listener needed for frame quantities'
        # no new frame, no new point (a paused camera)
        n = len(rows_of(box)['x']['v'])
        time.sleep(0.4)
        assert len(rows_of(box)['x']['v']) == n
        # a new frame size (an ROI) is a gap, then the line goes on
        time.sleep(0.15)
        camera.frame(np.full((50, 50), 300, dtype=np.uint16))
        wait_for(lambda: rows_of(box)['m']['last'] == 300.0, 'the cropped frame measured')
        assert rows_of(box)['m']['v'][-2] is None, rows_of(box)['m']['v']
        # the row removed: the tap goes too
        box.command('set_setup', {'setup': {'rows': [], 'window_s': 30}})
        wait_for(lambda: not camera._frame_taps, 'the tap removed')
    finally:
        box.close()
    print('frame rows ok')


def test_on_demand_with_a_real_camera():
    """The dummy camera computes fit and centre of mass for the analysis box
    while its own checkboxes stay off, and stops when the rows go."""
    from adapters.dummy_camera import DummyCameraAdapter
    camera = DummyCameraAdapter('synthetic-0')
    devices = {'dummy_camera:synthetic-0': camera}
    camera.open()
    box = make(devices)
    try:
        assert not camera.describe()['fit_running'] and not camera.describe()['com_running']
        box.command('set_setup', {'setup': {'rows': [
            {'id': 'w', 'device_id': 'dummy_camera:synthetic-0', 'quantity': 'fit.w_major'},
            {'id': 'c', 'device_id': 'dummy_camera:synthetic-0', 'quantity': 'com.x'}],
            'window_s': 30}})
        box.open()
        wait_for(lambda: rows_of(box)['w']['last'] is not None, 'a fit value', timeout=20)
        wait_for(lambda: rows_of(box)['c']['last'] is not None, 'a centre of mass', timeout=20)
        d = camera.describe()
        assert d['fit_running'] and d['com_running'], d
        assert d['fitting'] is False and d['com'] is False, 'the box checkboxes stay off'
        # the box ticks and unticks its checkbox: the analysis keeps its fit
        camera.command('fit_on', {})
        camera.command('fit_off', {})
        assert camera.describe()['fit_running']
        box.command('set_setup', {'setup': {'rows': [], 'window_s': 30}})
        wait_for(lambda: not camera.describe()['fit_running']
                 and not camera.describe()['com_running'], 'fit and CoM to stop')
    finally:
        box.close()
        camera.close()
    print('on demand with a real camera ok')


def test_scope_and_axis_rows():
    devices = {'picoscope:S1': FakeScopeAdapter('S1'), 'motion_axes:m': FakeMotion('m')}
    box = make(devices)
    box.command('set_setup', {'setup': {'rows': [
        {'id': 's', 'device_id': 'picoscope:S1', 'quantity': 'ch.A'},
        {'id': 'x', 'device_id': 'motion_axes:m', 'quantity': 'axis.x1'}], 'window_s': 10}})
    box.open()
    try:
        wait_for(lambda: len(rows_of(box)['s']['t']) > 100, 'the scope backfill')
        rows = rows_of(box)
        t, v = rows['s']['t'], rows['s']['v']
        assert -10.5 < min(t) < -9.0 and max(t) <= 0.05, (min(t), max(t))
        amplitude = 16000 / 32767
        assert abs(max(v) - amplitude) < 0.01 and abs(min(v) + amplitude) < 0.01, (min(v), max(v))
        assert len(t) <= 1200
        assert rows['s']['unit'] == 'V'
        wait_for(lambda: rows_of(box)['x']['last'] == 1.5, 'the axis position')
        devices['motion_axes:m'].axes['x1'].position = 2.0
        wait_for(lambda: rows_of(box)['x']['last'] == 2.0, 'the new axis position')
        # a new stream: a gap, then data again
        devices['picoscope:S1'].scope.stream_generation += 1
        wait_for(lambda: None in rows_of(box)['s']['v'], 'a gap at the stream restart')
        csv = box.command('export', {})['csv']
        lines = csv.splitlines()
        assert lines[0].startswith('t_unix_s,') and len(lines) > 1000, len(lines)
        box.command('clear', {})
    finally:
        box.close()
    print('scope and axis rows ok')


def test_setup_keeps_history():
    devices = {'motion_axes:m': FakeMotion('m')}
    box = make(devices)
    row = {'id': 'x', 'device_id': 'motion_axes:m', 'quantity': 'axis.x1'}
    box.command('set_setup', {'setup': {'rows': [row]}})
    box.open()
    try:
        wait_for(lambda: len(rows_of(box)['x']['t']) >= 3, 'a few points')
        n = len(box.traces['x'].points)
        box.command('set_setup', {'setup': {'rows': [dict(row, color='#ffffff')], 'window_s': 30}})
        assert len(box.traces['x'].points) >= n, 'a colour change keeps the history'
        box.command('set_setup', {'setup': {'rows': [dict(row, quantity='axis.x2')]}})
        assert not box.traces['x'].points, 'another quantity starts empty'
        assert rows_of(box)['x']['unit'] is None
    finally:
        box.close()
    snap = box.settings_snapshot()
    other = AnalysisAdapter('main')
    other.restore_settings(snap)
    assert other.setup == box.setup
    for bad in ({'rows': [row, row]}, {'window_s': 0}):
        try:
            box.command('set_setup', {'setup': bad})
        except ValueError:
            continue
        raise AssertionError(f'accepted {bad}')
    print('setup ok')


def test_shown_points():
    now = 1000.0
    points = [(now - 10 + i * 1e-3, math.sin(i / 50)) for i in range(10_000)]
    points[5000] = (points[5000][0], None)
    ages, values = shown_points(points, now, 10.0, max_points=1000)
    assert len(ages) <= 1000 and ages == sorted(ages)
    assert max(v for v in values if v is not None) > 0.999
    few = [(now - 1, 1.0), (now - 0.5, None), (now - 0.2, 2.0)]
    assert shown_points(few, now, 10.0) == ([-1.0, -0.5, -0.2], [1.0, None, 2.0])
    print('shown points ok')


def main():
    test_shown_points()
    test_catalog()
    test_setup_keeps_history()
    test_camera_rows()
    test_frame_rows()
    test_on_demand_with_a_real_camera()
    test_scope_and_axis_rows()
    print('all analysis tests passed')


if __name__ == '__main__':
    main()
