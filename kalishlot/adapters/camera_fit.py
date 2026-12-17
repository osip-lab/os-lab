"""Gaussian-fit support shared by camera adapters.

Mixin adding the fit vocabulary on top of DeviceAdapter: commands fit_on /
fit_off / set_guess / clear_guess, and 'fit' / 'fit_status' / 'guess' events.
The fit runs on demand (camera_demand.py): while the box shows it (fit_on,
the only thing 'fit_status' and describe()['fitting'] report) or while another
consumer needs it (require / lease on the camera base). 'fit' events are sent
whenever it runs; a box with its checkbox off ignores them.
The fitting itself runs in the device layer's FitLoop (newest-frame-only, so
a slow fit skips frames and never lags behind the camera), with
utilities.beam_fit.fit_gaussian_beam as the fitter: it reports the beam along
its own axes (w_minor, w_major, major_axis_deg from +x toward +y, the angle
unbounded), not along the image's.

Coordinates in commands, events and fit parameters are always full-resolution
pixels OF THE FRAME THE CAMERA CURRENTLY DELIVERS — the whole sensor, or the
ROI once one is set (CameraAdapterBase translates the guess across a crop).
The frontend scales them onto the (possibly downsampled) display stream using
describe()['sensor_shape'].
"""

import sys
import threading
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / 'basler_cam'))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from gaussian_fit import FitLoop, beam_brightness  # noqa: E402
from utilities.beam_fit import fit_gaussian_beam  # noqa: E402

from .camera_demand import Demand  # noqa: E402

CROSS_SECTION_STEP = 4  # send every 4th pixel of the row/column cuts
BRIGHTNESS_EMIT_INTERVAL_S = 0.2  # live readout rate for the trigger control


class CameraFitMixin:
    FIT_REBINNING = 4
    # physical pixel pitch for the mm readouts in the box; every camera
    # adapter overrides this with its sensor's value
    PIXEL_SIZE_MM = 1.0 / 1000.0

    def _init_fit(self):
        self._fit_loop = None
        self._fit_demand = Demand()
        self._fit_loop_lock = threading.Lock()   # started from two threads
        self._fit_guess = None  # {'x_0', 'y_0', 'sigma'} in sensor px, or None
        # the frame trigger: counts above background; 0 = every frame passes
        self._fit_threshold = 0.0
        self._last_frame = None  # newest full-resolution frame shown
        self._last_brightness_emit = 0.0

    def _passes_trigger(self, frame, force=False):
        """Whether a frame is bright enough to be shown and fitted.

        The trigger is for a blinking beam (the transmission during a scan):
        a frame dimmer than the threshold is dropped before it reaches the
        display or the fit, so the view holds the last bright frame until the
        next one arrives, and the fit only ever sees what is on screen.
        Checked once, here, per frame - never in the fit loop, which keeps
        only the newest submitted frame and would let a dark frame overwrite
        a bright one before the fit thread wakes.

        The brightness is measured whenever there is a threshold or a fit (it
        is the readout that sets the threshold) and broadcast a few times a
        second, with whether the view is holding. `force` lets a frame
        through regardless - a single frame that was asked for is shown.
        """
        if self._fit_threshold <= 0 and not self._fit_demand.active():
            return True
        brightness = beam_brightness(frame, self._fit_guess)
        passes = (force or self._fit_threshold <= 0
                  or brightness >= self._fit_threshold)
        now = time.monotonic()
        if now - self._last_brightness_emit >= BRIGHTNESS_EMIT_INTERVAL_S:
            self._last_brightness_emit = now
            self.emit({'type': 'brightness', 'value': round(brightness, 1),
                       'held': not passes})
        return passes

    def _store_fit_frame(self, frame):
        """Call from the frame-producing thread with each full-res frame
        that passed the trigger (see _passes_trigger)."""
        self._last_frame = frame
        if self._fit_demand.active():
            self._start_fit_loop().submit(frame)

    def _start_fit_loop(self):
        """The fit thread, started on first need and kept: while nobody needs
        the fit it is only not fed (it idles), so a need that comes and goes
        never waits for a fit in progress to finish."""
        with self._fit_loop_lock:
            if self._fit_loop is None:
                loop = FitLoop(on_result=self._on_fit_result,
                               rebinning=self.FIT_REBINNING,
                               fitter=fit_gaussian_beam)
                loop.guess = self._fit_guess
                loop.start()
                self._fit_loop = loop
            return self._fit_loop

    def fit_describe(self):
        """Merge into describe() so re-attaching viewers restore fit state."""
        return {'fitting': self._fit_demand.display,
                'fit_running': self._fit_demand.active(),
                'guess': self._fit_guess,
                'fit_threshold': self._fit_threshold,
                'pixel_size_mm': self.PIXEL_SIZE_MM}

    def _stop_fit(self):
        self._fit_demand.reset()
        if self._fit_loop is not None:
            self._fit_loop.stop()
            self._fit_loop = None

    def _refit_now(self):
        """Fit the newest frame right away (also when paused)."""
        if self._fit_demand.active() and self._last_frame is not None:
            self._start_fit_loop().submit(self._last_frame)

    def fit_command(self, name, args):
        """Handle a fit command; return None if `name` is not one of them."""
        if name == 'fit_on':
            self._fit_demand.display = True
            self._refit_now()
            self.emit({'type': 'fit_status', 'enabled': True})
            return {'ok': True}
        if name == 'fit_off':
            # only the box stops showing it; another consumer may still need it
            self._fit_demand.display = False
            self.emit({'type': 'fit_status', 'enabled': False})
            return {'ok': True}
        if name == 'set_guess':
            guess = {'x_0': float(args['x_0']), 'y_0': float(args['y_0']),
                     'sigma': max(float(args['sigma']), 1.0)}
            self._fit_guess = guess
            if self._fit_loop is not None:
                self._fit_loop.guess = guess
            self._refit_now()
            self.emit({'type': 'guess', 'guess': guess})
            return {'ok': True}
        if name == 'clear_guess':
            self._fit_guess = None
            if self._fit_loop is not None:
                self._fit_loop.guess = None
            self._refit_now()
            self.emit({'type': 'guess', 'guess': None})
            return {'ok': True}
        if name == 'set_fit_threshold':
            self._fit_threshold = max(float(args['value']), 0.0)
            self.emit({'type': 'fit_threshold', 'value': self._fit_threshold})
            return {'ok': True}
        return None

    # ------------------------------------------------------ FitLoop callback
    def _on_fit_result(self, success, parameters):
        if not self._fit_demand.active():
            return  # result of a frame submitted just before the last need ended
        if not success:
            self.emit({'type': 'fit', 'success': False,
                       'reason': parameters.get('reason', 'did not converge')})
            return
        event = {'type': 'fit', 'success': True,
                 'params': {key: float(value)
                            for key, value in parameters.items()}}
        # row/column cuts through the fit center, for the cross-section plots
        frame = self._last_frame
        if frame is not None:
            height, width = frame.shape
            row = int(np.clip(round(parameters['y_0']), 0, height - 1))
            column = int(np.clip(round(parameters['x_0']), 0, width - 1))
            event['cross'] = {'step': CROSS_SECTION_STEP,
                              'row': frame[row, ::CROSS_SECTION_STEP].tolist(),
                              'col': frame[::CROSS_SECTION_STEP, column].tolist()}
        self.emit(event)
