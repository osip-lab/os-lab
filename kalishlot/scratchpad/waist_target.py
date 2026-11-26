"""Where is the beam waist, measured by two cameras, relative to a target z?

Two camera boxes in kalishlot sit at known positions Z_1 and Z_2 with their
Gaussian fit switched on. From the two 1/e^2 radii this solves

    w_i^2 = w_0^2 + (lambda / (pi w_0))^2 (z_i - z_0)^2,     i = 1, 2

for the waist w_0 and its position z_0, and reports how far z_0 is from
Z_TARGET. Squaring gives a quadratic in w_0^2 with two roots (Desktop:
"Gaussian Beam Solutions.pdf"); the one kept is the root whose waist is NOT
between the two cameras — the branch this alignment needs, and the one easy
to verify by eye. Solved separately along the camera x and y axes, so
astigmatism shows up as two different z_0.

    python kalishlot/scratchpad/waist_target.py              # live
    python kalishlot/scratchpad/waist_target.py --selftest   # check the math

Edit the constants below for the setup at hand. Read-only: it never touches
the cameras or the GUI; Ctrl+C to quit.
"""

import math
import sys
import time

from observe import CameraFits, Observer

# ------------------------------------------------------------- the setup
CAMERA_1 = 'ximea'       # substring of the device id or label (see observe.py)
CAMERA_2 = 'basler'
Z_1_MM = 0.0             # camera 1 sensor position along the beam
Z_2_MM = 150.0           # camera 2 sensor position
Z_TARGET_MM = 600.0      # where the waist should be
WAVELENGTH_NM = 1064.0

AVERAGE_FITS = 10        # running average over the newest fits of each camera
MAX_FIT_AGE_S = 3.0      # fits older than this are ignored (fit switched off?)
UPDATE_S = 1.0


def solve_waist(w1, w2, z1, z2, wavelength):
    """Both (w0, z0) solutions for radii w1 at z1 and w2 at z2 (one length
    unit throughout). Empty when the radii are impossible: the beam cannot
    change size that fast over |z2 - z1| (pi w1 w2 / lambda < |z2 - z1|)."""
    a, b, d = w1 ** 2, w2 ** 2, z2 - z1
    L2 = (wavelength / math.pi) ** 2
    # A u^2 - B u + C = 0 for u = w0^2; B^2 - 4AC simplifies to a b - L2 d^2
    A = 1 + (b - a) ** 2 / (4 * L2 * d ** 2)
    B = (a + b) / 2
    disc = a * b - L2 * d ** 2
    if disc < 0:
        return []
    roots = {(B + math.sqrt(disc)) / (2 * A), (B - math.sqrt(disc)) / (2 * A)}
    return [(math.sqrt(u), (z1 + z2) / 2 - (b - a) * u / (2 * L2 * d))
            for u in sorted(roots) if u > 0]


def outside_solution(solutions, z1, z2):
    """The solution with the waist not between the cameras, or None plus a
    reason when there isn't exactly one."""
    low, high = min(z1, z2), max(z1, z2)
    outside = [s for s in solutions if not low <= s[1] <= high]
    if not solutions:
        return None, 'no real solution (radii change faster than diffraction allows - check fits / z)'
    if len(outside) != 1:
        return None, f'{len(outside)} solutions outside the cameras (w1 ~ w2? beam nearly collimated)'
    return outside[0], ''


def report(axis, w1, w2, wavelength_mm):
    solutions = solve_waist(w1, w2, Z_1_MM, Z_2_MM, wavelength_mm)
    chosen, reason = outside_solution(solutions, Z_1_MM, Z_2_MM)
    if chosen is None:
        return f'   {axis}: {reason}'
    w0, z0 = chosen
    z_r = math.pi * w0 ** 2 / wavelength_mm
    return (f'   {axis}: w0 = {w0 * 1e3:7.1f} um   z0 = {z0:9.2f} mm   '
            f'z0 - target = {z0 - Z_TARGET_MM:+9.2f} mm   zR = {z_r:8.2f} mm')


def live():
    observer = Observer()
    cameras = []
    for match in (CAMERA_1, CAMERA_2):
        device = observer.find(match)
        fits = CameraFits(device, keep=AVERAGE_FITS)
        observer.subscribe(device['device_id'], fits.on_event, types={'fit'})
        cameras.append(fits)
    wavelength_mm = WAVELENGTH_NM * 1e-6
    print(f'camera 1: {cameras[0].device_id} at z = {Z_1_MM} mm')
    print(f'camera 2: {cameras[1].device_id} at z = {Z_2_MM} mm')
    print(f'target z = {Z_TARGET_MM} mm, lambda = {WAVELENGTH_NM} nm\n')
    try:
        while True:
            time.sleep(UPDATE_S)
            stats = [{k: c.mean(k, MAX_FIT_AGE_S) for k in ('w_x', 'w_y')}
                     for c in cameras]
            missing = [c.device_id for c, s in zip(cameras, stats)
                       if s['w_x'] is None]
            if missing:
                print(f'{time.strftime("%H:%M:%S")}  waiting for fits from '
                      f'{", ".join(missing)} - is the fit on in its box?')
                continue
            (x1, y1), (x2, y2) = ([s['w_x'], s['w_y']] for s in stats)
            print(f'{time.strftime("%H:%M:%S")}  '
                  f'w1 x/y = {x1[0] * 1e3:.1f}/{y1[0] * 1e3:.1f} um '
                  f'(+-{x1[1] * 1e3:.1f}/{y1[1] * 1e3:.1f}, n={x1[2]})   '
                  f'w2 x/y = {x2[0] * 1e3:.1f}/{y2[0] * 1e3:.1f} um '
                  f'(+-{x2[1] * 1e3:.1f}/{y2[1] * 1e3:.1f}, n={x2[2]})')
            print(report('x', x1[0], x2[0], wavelength_mm))
            print(report('y', y1[0], y2[0], wavelength_mm))
    except KeyboardInterrupt:
        observer.stop()


def selftest():
    """Radii of known beams → the solver must recover the waist, and the
    'outside' branch must be the true one when the true waist is outside."""
    lam = 1064e-6
    for w0, z0, z1, z2 in [(0.2, 600.0, 0.0, 150.0), (0.05, -80.0, 0.0, 40.0),
                           (0.3, 75.0, 0.0, 150.0), (0.5, 900.0, 200.0, 50.0)]:
        z_r = math.pi * w0 ** 2 / lam
        w1, w2 = (w0 * math.sqrt(1 + ((z - z0) / z_r) ** 2) for z in (z1, z2))
        solutions = solve_waist(w1, w2, z1, z2, lam)
        assert any(abs(w - w0) < 1e-9 and abs(z - z0) < 1e-6
                   for w, z in solutions), (w0, z0, solutions)
        chosen, _ = outside_solution(solutions, z1, z2)
        inside_truth = min(z1, z2) <= z0 <= max(z1, z2)
        if not inside_truth:
            assert chosen and abs(chosen[1] - z0) < 1e-6, (w0, z0, chosen)
        print(f'ok  true w0={w0} z0={z0}  solutions='
              + ', '.join(f'({w:.4f}, {z:.2f})' for w, z in solutions))
    assert solve_waist(0.01, 0.01, 0.0, 1000.0, lam) == []  # beyond diffraction
    print('selftest passed')


if __name__ == '__main__':
    selftest() if '--selftest' in sys.argv else live()
