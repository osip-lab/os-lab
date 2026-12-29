"""Hardware-free tests of the aligner's brightness signal for a blinking beam
(alignment/signals.py PeakSignals, p99_peak).

A fake camera streams small frames at ~100 Hz in its own thread; the beam is in
one frame of eight (the cavity transmission during a scan), and how bright it
is depends on two simulated axes of a real MotionAxesAdapter (a coupling peak).

    python test_peak_signal.py
"""

import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapters.aligner import AlignerAdapter  # noqa: E402
from adapters.base import DeviceAdapter  # noqa: E402
from adapters.motion_axes import MotionAxesAdapter  # noqa: E402
from alignment.signals import PeakSignals, SignalSet  # noqa: E402
from motion import AxisLimits  # noqa: E402

BACKGROUND = 100.0
PEAK = 3000.0
BEST = (300.0, -200.0)        # axis positions of the best coupling
WIDTH = 500.0                 # of the coupling peak, in axis steps
SHAPE = (200, 200)
SPOT_R = 15                   # px: ~1.8% of the frame, so the 99th percentile is in the spot
BLINK_EVERY = 8


class BlinkingCamera(DeviceAdapter):
    """What PeakSignals uses of a camera: add_frame_tap / remove_frame_tap
    (and com_command, by which it is recognized as a camera)."""
    type_name = 'dummy_camera'

    def __init__(self, address, brightness):
        super().__init__(address)
        self.brightness = brightness          # () -> blink height above background
        self._frame_taps = ()
        self.playing = True
        self._stop = threading.Event()
        yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
        self._spot = (xx - 100) ** 2 + (yy - 100) ** 2 <= SPOT_R ** 2
        self._rng = np.random.default_rng(1)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def com_command(self, *a): return None

    def add_frame_tap(self, callback):
        self._frame_taps = self._frame_taps + (callback,)

    def remove_frame_tap(self, callback):
        self._frame_taps = tuple(t for t in self._frame_taps if t != callback)

    def _run(self):
        n = 0
        while not self._stop.is_set():
            time.sleep(0.01)
            if not self.playing:
                continue
            n += 1
            frame = BACKGROUND + self._rng.normal(0, 10, SHAPE)
            if n % BLINK_EVERY == 0:
                frame[self._spot] += self.brightness()
            frame = np.clip(frame, 0, 4095).astype(np.uint16)
            for tap in self._frame_taps:
                tap(frame)

    def close(self):
        self._stop.set()


def make_world():
    lim = AxisLimits(min=-3000, max=3000, max_step=200, max_slew=1e9, settle_s=0.0,
                     vibration_settle_s=0.0)
    cfg = {f'm{c}': {'driver': 'simulated', 'address': f'sim:{c}',
                     'options': dict(units='steps', kind='position', start=0.0, seed=c),
                     'limits': lim}
           for c in (1, 2)}
    motion = MotionAxesAdapter('simulated', config=cfg)
    motion.open()

    def brightness():
        x = motion.axes['m1']._raw.true_position - BEST[0]
        y = motion.axes['m2']._raw.true_position - BEST[1]
        return PEAK * np.exp(-(x * x + y * y) / (2 * WIDTH ** 2))

    camera = BlinkingCamera('1', brightness)
    devices = {'motion_axes:simulated': motion, 'dummy_camera:1': camera}
    return motion, camera, devices


def test_brightest_frame_not_pooled():
    motion, camera, devices = make_world()
    try:
        signal = 'dummy_camera:1/p99_peak'
        signals = SignalSet(lambda: devices, [PeakSignals(window_s=0.3)])
        assert signal in {s['id'] for s in signals.available()}
        cm = signals.measure([signal])
        m = cm.metrics[signal]
        expected = BACKGROUND + PEAK * np.exp(-(BEST[0] ** 2 + BEST[1] ** 2) / (2 * WIDTH ** 2))
        assert m.valid and m.n >= 15, m
        assert abs(m.value - expected) < 60, (m.value, expected)
        assert not camera._frame_taps, 'the tap is removed after the measurement'

        # why not the 99th percentile of all the window's pixels together: the
        # spot is in 1 frame of 8, so pooled it is 0.2% of the pixels -> background
        frames = []
        tap = lambda f: frames.append(f.copy())  # noqa: E731
        camera.add_frame_tap(tap)
        time.sleep(0.3)
        camera.remove_frame_tap(tap)
        pooled = float(np.percentile(np.stack(frames), 99))
        assert pooled < BACKGROUND + 50, pooled

        # a paused camera: invalid, with a reason
        camera.playing = False
        m = PeakSignals(window_s=0.2, timeout_s=0.3).measure([signal], devices, time.time())[signal]
        assert not m.valid and 'frames' in m.reason, m
    finally:
        camera.close()
        motion.close()
    print('brightest frame, not pooled ok')


def test_aligner_maximizes_the_blinks():
    motion, camera, devices = make_world()
    aligner = AlignerAdapter('main')
    aligner.runs_dir = Path(tempfile.mkdtemp(prefix='peak-test-runs-'))
    aligner.registry = lambda: (devices, {})
    try:
        signal = 'dummy_camera:1/p99_peak'
        assert signal in {s['id'] for s in aligner.describe()['catalog']['signals']}
        aligner.command('set_setup', {'setup': {
            'levels': [{'rows': [{'signal': signal, 'goal': 'max', 'value': {'kind': 'number'}}],
                        'controls': [{'axis': 'm1', 'step': None}, {'axis': 'm2', 'step': None}]}],
            'fields': {'delay_s': 0.0, 'frames_s': 0.2, 'max_evaluations': 45}}})
        start = aligner.command('dry_run', {})['rows'][0]['value']
        aligner.command('start', {})
        deadline = time.time() + 120
        while aligner.state != 'idle' or (aligner._worker and aligner._worker.is_alive()):
            assert time.time() < deadline, 'run did not end'
            time.sleep(0.05)
        end = aligner.command('dry_run', {})['rows'][0]['value']
        at = [motion.axes[a]._raw.true_position for a in ('m1', 'm2')]
        print(f'  brightness {start:.0f} -> {end:.0f} counts, axes at {at[0]:.0f}, {at[1]:.0f} '
              f'(best {BEST[0]:.0f}, {BEST[1]:.0f})')
        assert end > start + 0.5 * (BACKGROUND + PEAK - start), (start, end)
    finally:
        aligner.close()
        camera.close()
        motion.close()
    print('aligner maximizes the blinks ok')


def main():
    test_brightest_frame_not_pooled()
    test_aligner_maximizes_the_blinks()
    print('all peak signal tests passed')


if __name__ == '__main__':
    main()
