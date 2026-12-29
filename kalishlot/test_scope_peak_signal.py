"""Hardware-free tests of the aligner's scope signal: fundamental-mode peaks on a
photodiode (alignment/signals.py ScopePeakSignals, alignment/scope_peaks.py).

A fake scope streams, in its own thread, a temperature scan's monitor on B (a
triangle) and the cavity transmission on D. The laser frequency follows the
drive through a thermal lag (a first-order low-pass), so it stalls some time
after each turn of the monitor, and peaks passed slowly there come out higher.
The fundamental peaks' height depends on where in the scan they are (mode
hops) and on the coupling, set by two simulated axes of a real
MotionAxesAdapter; higher-order modes take what the fundamental loses.

    python test_scope_peak_signal.py
"""

import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from adapters.aligner import AlignerAdapter  # noqa: E402
from adapters.analysis import AnalysisAdapter  # noqa: E402
from adapters.base import DeviceAdapter  # noqa: E402
from adapters.motion_axes import MotionAxesAdapter  # noqa: E402
from alignment import scope_peaks  # noqa: E402
from alignment.signals import ScopePeakSignals, SignalSet  # noqa: E402
from motion import AxisLimits  # noqa: E402

RATE = 10_000.0
PERIOD = 1.0                 # s, of the scan (the lab's is 3.3 s; shorter keeps the tests quick)
TAU = 0.12                   # s, the laser's thermal lag
SWING = 6.0                  # FSRs the drive sweeps either way
LINEWIDTH = 0.02             # FSR, FWHM of a resonance (~8 samples, as in the lab)
PEAK_V = 0.4                 # fundamental peak at full coupling, mid-profile
HOM_AT = 0.37                # FSR after each fundamental: a higher-order mode
BEST = (300.0, -200.0)
WIDTH = 500.0
SIGNAL = 'picoscope:SIM/fund_D_by_B'
PLAIN = 'picoscope:SIM/fund_D'
MAX_ADC = 32767


def profile(f):
    """Mode hops: the fundamental is 25% lower in the upper part of the scan."""
    return np.where(f > 1.5, 0.75, 1.0)


class FakeScope:
    """What ScopePeakSignals uses of pico_scope.ps4000a_scope.PicoScope4000A."""

    def __init__(self, coupling, rate=RATE):
        self.coupling = coupling              # () -> 0..1
        self.sample_rate_hz = rate
        self.stream_generation = 1
        self.channels = {c: {'enabled': c in 'BD', 'coupling': 'DC',
                             'range_v': 2.0 if c == 'B' else 1.0} for c in 'ABCD'}
        n = int(rate * 60)
        self._rings = {'B': np.zeros(n, np.int16), 'D': np.zeros(n, np.int16)}
        self.written = 0
        self._f = 0.0
        self._rng = np.random.default_rng(3)
        self._t0 = time.time()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        dt = 1.0 / self.sample_rate_hz
        n_max = len(self._rings['B'])
        while not self._stop.is_set():
            time.sleep(0.02)
            due = min(int((time.time() - self._t0) * self.sample_rate_hz), n_max)
            if due <= self.written:
                continue
            i = np.arange(self.written, due)
            t = i * dt
            phase = (t / PERIOD) % 1.0
            drive = SWING * (1 - 4 * np.abs(phase - 0.5))          # triangle, -SWING..SWING
            f = np.empty(i.size)
            x = self._f
            a = dt / TAU
            for k, d in enumerate(drive):                          # thermal low-pass
                x += a * (d - x)
                f[k] = x
            self._f = x
            speed = np.abs(np.gradient(f, dt)) if f.size > 1 else np.zeros(1)
            slow = 1 + 0.3 * np.exp(-speed / 8.0)                  # slow passing: higher
            c = self.coupling()
            frac = f - np.round(f)                                 # from the nearest fundamental
            hom = (f - HOM_AT) - np.round(f - HOM_AT)
            g = (LINEWIDTH / 2) ** 2
            d = (PEAK_V * c * profile(f) * slow * g / (frac ** 2 + g)
                 + PEAK_V * 0.6 * (1 - c) * g / (hom ** 2 + g)
                 + 0.003 + self._rng.normal(0, 0.002, i.size))
            b = drive / SWING * 1.0 + self._rng.normal(0, 0.003, i.size)
            for name, v in (('B', b), ('D', d)):
                rng = self.channels[name]['range_v']
                self._rings[name][i] = np.clip(np.round(v / rng * MAX_ADC), -MAX_ADC, MAX_ADC)
            self.written = due

    def samples_written(self, name):
        return self.written if name in self._rings else None

    def read_span(self, name, start, stop):
        if name not in self._rings or start < 0 or stop > self.written:
            return None
        return self._rings[name][start:stop].copy()

    def sample_at_host_time(self, host_time_s):
        return (host_time_s - self._t0) * self.sample_rate_hz

    def to_volts(self, name, adc):
        return adc.astype(np.float64) * self.channels[name]['range_v'] / MAX_ADC

    def close(self):
        self._stop.set()


class FakeScopeAdapter(DeviceAdapter):
    type_name = 'picoscope'

    def __init__(self, coupling, rate=RATE):
        super().__init__('SIM')
        self.scope = FakeScope(coupling, rate)

    def close(self):
        self.scope.close()


def make_world(start=(0.0, 0.0)):
    lim = AxisLimits(min=-3000, max=3000, max_step=200, max_slew=1e9, settle_s=0.0,
                     vibration_settle_s=0.0)
    cfg = {f'm{c}': {'driver': 'simulated', 'address': f'sim:{c}',
                     'options': dict(units='steps', kind='position', start=start[c - 1], seed=c),
                     'limits': lim}
           for c in (1, 2)}
    motion = MotionAxesAdapter('simulated', config=cfg)
    motion.open()

    def coupling():
        x = motion.axes['m1']._raw.true_position - BEST[0]
        y = motion.axes['m2']._raw.true_position - BEST[1]
        return float(np.exp(-(x * x + y * y) / (2 * WIDTH ** 2)))

    scope = FakeScopeAdapter(coupling)
    devices = {'motion_axes:simulated': motion, 'picoscope:SIM': scope}
    return motion, scope, devices, coupling


def wait_history(scope, seconds):
    while scope.scope.written < seconds * RATE:
        time.sleep(0.05)


def test_module_stalls_and_profile():
    """scope_peaks on a recording: the profile is learned, the stalls found."""
    scope = FakeScope(lambda: 1.0)
    try:
        while scope.written < 6 * RATE:
            time.sleep(0.05)
        dt = 1 / RATE
        b = scope.to_volts('B', scope.read_span('B', 0, scope.written))
        d = scope.to_volts('D', scope.read_span('D', 0, scope.written))
        period = scope_peaks.scan_period(b, dt)
        assert abs(period - PERIOD) < 0.01, period
        start = int(RATE)                          # past the low-pass's settling
        prof = scope_peaks.ScanProfile.calibrate(d[start:start + int(3 * RATE)],
                                                 b[start:start + int(3 * RATE)], dt, period)
        info = prof.describe()
        assert info['stall_peaks'] >= 4, info      # 2 stalls a period, peaks either side
        assert info['lowest'] < 0.85 and info['highest'] > 1.1, info   # the 0.75 mode hop
        # every later window agrees whatever part of the scan it covers
        values = []
        for s in range(start + int(3 * RATE), len(d) - int(0.6 * RATE), int(0.5 * RATE)):
            v, _, n, reason = scope_peaks.measure_peaks(d[s:s + int(0.5 * RATE)], dt,
                                                        b[s:s + int(0.5 * RATE)], prof)
            if not reason:
                values.append(v)
        values = np.array(values)
        assert len(values) >= 3, values
        assert values.std() / values.mean() < 0.03, values
        assert abs(values.mean() - prof.reference) < 0.03 * prof.reference, (values, prof.reference)
        # under-sampled: every 20th sample (500 S/s) -> invalid with a reason
        v, _, _, reason = scope_peaks.measure_peaks(d[::20], dt * 20, b[::20], prof)
        assert v is None and 'sample rate' in reason, reason
    finally:
        scope.close()
    print('module: stalls and profile ok')


def test_provider_follows_the_coupling():
    level = [1.0]
    scope = FakeScopeAdapter(lambda: level[0])
    devices = {'picoscope:SIM': scope}
    try:
        provider = ScopePeakSignals(window_s=1.0)
        signals = SignalSet(lambda: devices, [provider])
        ids = {s['id']: s for s in signals.available()}
        assert SIGNAL in ids and PLAIN in ids and 'picoscope:SIM/fund_B_by_D' in ids, list(ids)
        assert ids[SIGNAL]['unit'] == 'V'
        wait_history(scope, 3)                      # a few periods for the scan's period
        tic = time.time()
        signals.prepare([SIGNAL])
        took = time.time() - tic
        assert 2.5 < took < 6, took                 # 3 periods recorded
        full = [signals.measure([SIGNAL, PLAIN]).metrics for _ in range(4)]
        v = np.array([m[SIGNAL].value for m in full])
        assert all(m[SIGNAL].valid and m[PLAIN].valid for m in full), full
        assert v.std() / v.mean() < 0.03, v
        level[0] = 0.8
        lower = np.array([signals.measure([SIGNAL]).metrics[SIGNAL].value for _ in range(3)])
        ratio = lower.mean() / v.mean()
        assert abs(ratio - 0.8) < 0.03, ratio
        print(f'  normalized: {v.mean():.4f} V +- {100 * v.std() / v.mean():.1f}%, '
              f'at 0.8 coupling x{ratio:.3f}')

        # a short window that falls into a stall is lengthened, not invalid
        short = SignalSet(lambda: devices, [ScopePeakSignals(window_s=0.15)])
        short.providers[0].profiles = provider.profiles
        ms = [short.measure([SIGNAL]).metrics[SIGNAL] for _ in range(8)]
        assert all(m.valid and m.n >= scope_peaks.MIN_PEAKS for m in ms), ms

        # the grid scan's: never longer than its window, invalid instead
        fixed = SignalSet(lambda: devices, [ScopePeakSignals(window_s=0.15, extend=False)])
        fixed.providers[0].profiles = provider.profiles
        found = []
        for _ in range(12):
            t0 = time.time()
            found.append(fixed.measure([SIGNAL]).metrics[SIGNAL])
            assert time.time() - t0 < 0.15 + scope_peaks.margin_s() + 0.2, time.time() - t0
        assert not all(m.valid for m in found) and all(m.valid or m.reason for m in found), found
        aligner = AlignerAdapter('main')
        for extend in (True, False):
            peaks = aligner._signal_set(aligner._fields(), extend=extend).providers[-1]
            assert peaks.extend is extend

        # clipped photodiode
        level[0] = 1.0
        scope.scope.channels['D']['range_v'] = 0.2
        m = signals.measure([SIGNAL]).metrics[SIGNAL]
        assert not m.valid and 'clipped' in m.reason, m
        scope.scope.channels['D']['range_v'] = 1.0

        # no scan: calibration refuses with a reason
        fresh = SignalSet(lambda: devices, [ScopePeakSignals(window_s=1.0)])
        scope.scope.channels['B']['enabled'] = False
        try:
            fresh.prepare([SIGNAL])
            raise AssertionError('calibrated without the monitor channel')
        except RuntimeError as error:
            assert 'channel B is off' in str(error), error
        scope.scope.channels['B']['enabled'] = True
    finally:
        scope.close()
    print('provider follows the coupling ok')


def test_aligner_maximizes_the_fundamental():
    motion, scope, devices, coupling = make_world()
    aligner = AlignerAdapter('main')
    aligner.runs_dir = Path(tempfile.mkdtemp(prefix='scope-peak-test-runs-'))
    aligner.registry = lambda: (devices, {})
    try:
        assert SIGNAL in {s['id'] for s in aligner.describe()['catalog']['signals']}
        aligner.command('set_setup', {'setup': {
            'levels': [{'rows': [{'signal': SIGNAL, 'goal': 'max', 'value': {'kind': 'number'}}],
                        'controls': [{'axis': 'm1', 'step': None}, {'axis': 'm2', 'step': None}]}],
            'fields': {'delay_s': 0.0, 'frames_s': 0.5, 'max_evaluations': 40}}})
        wait_history(scope, 3)
        c0 = coupling()
        start = aligner.command('dry_run', {})['rows'][0]['value']
        aligner.command('start', {})
        deadline = time.time() + 180
        while aligner.state != 'idle' or (aligner._worker and aligner._worker.is_alive()):
            assert time.time() < deadline, 'run did not end'
            time.sleep(0.05)
        c1 = coupling()
        at = [motion.axes[a]._raw.true_position for a in ('m1', 'm2')]
        print(f'  coupling {c0:.3f} -> {c1:.3f} (dry run value {start:.3f} V), axes at '
              f'{at[0]:.0f}, {at[1]:.0f} (best {BEST[0]:.0f}, {BEST[1]:.0f})')
        assert c1 > c0 + 0.5 * (1 - c0), (c0, c1)
    finally:
        aligner.close()
        scope.close()
        motion.close()
    print('aligner maximizes the fundamental ok')


def test_analysis_rows():
    """The same measurement as an Analysis box row: calibrated off the
    rings at once, one point per second, following the coupling."""
    level = [1.0]
    scope = FakeScopeAdapter(lambda: level[0])
    devices = {'picoscope:SIM': scope}
    box = AnalysisAdapter('main')
    box.registry = lambda: (devices, {})
    try:
        keys = [q['key'] for q in box.catalog()['boxes'][0]['quantities']]
        assert keys == ['ch.B', 'ch.D', 'fund.B.by.D', 'fund.B', 'fund.D.by.B', 'fund.D'], keys
        wait_history(scope, 4)                      # 3 periods in the rings already
        box.command('set_setup', {'setup': {'rows': [
            {'id': 'n', 'device_id': 'picoscope:SIM', 'quantity': 'fund.D.by.B'},
            {'id': 'p', 'device_id': 'picoscope:SIM', 'quantity': 'fund.D'}], 'window_s': 30}})
        box.open()
        time.sleep(0.5)
        rows = {r['id']: r for r in box.traces_event()['rows']}
        assert rows['n']['note'] == '', rows['n']['note']
        assert box.traces['n'].profile is not None
        backfill = [v for v in rows['n']['v'] if v is not None]
        assert len(backfill) >= 3, rows['n']                 # the rings, filled in
        time.sleep(3)
        v = np.array([p[1] for p in box.traces['n'].points if p[1] is not None])
        assert v.std() / v.mean() < 0.03, v
        plain = [p[1] for p in box.traces['p'].points if p[1] is not None]
        assert len(plain) >= 5, plain
        level[0] = 0.8
        mark = time.time() + 0.5
        time.sleep(4)
        lower = np.array([p[1] for p in box.traces['n'].points if p[0] > mark and p[1] is not None])
        ratio = lower.mean() / v.mean()
        assert len(lower) >= 2 and abs(ratio - 0.8) < 0.03, (ratio, lower)
        # a restarted stream: a gap, then calibrated afresh
        scope.scope.stream_generation += 1
        time.sleep(0.3)
        assert any(p[1] is None for p in box.traces['n'].points)
        print(f'analysis rows ok: {v.mean():.4f} V +-{v.std() / v.mean():.1%}, '
              f'x{ratio:.3f} at 0.8 coupling')
    finally:
        box.close()
        scope.close()


def main():
    test_module_stalls_and_profile()
    test_provider_follows_the_coupling()
    test_analysis_rows()
    test_aligner_maximizes_the_fundamental()
    print('all scope peak signal tests passed')


if __name__ == '__main__':
    main()
