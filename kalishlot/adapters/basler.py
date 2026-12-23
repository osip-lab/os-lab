"""Basler camera adapter: only the Basler-specific hardware hooks.

Everything camera-generic (commands, describe, fit pipeline, frame plumbing)
lives in CameraAdapterBase — this file wires it to the pure device layer in
basler_cam/basler_cameras.py. The pylon camera object is not thread-safe, so
setting changes are submitted to the streaming thread via
CameraStreamer.submit() and the accepted (clamped) value comes back to the
browser as a 'setting_applied' event. The ROI goes the same way, except that
pylon locks the geometry nodes while grabbing, so StreamerROIMixin applies it
through submit_offline() — see camera_base.py.

The frame rate is not a setting: the camera runs as fast as the exposure, the
ROI and the link throughput limit allow, and the box shows the rate that gives
(pylon's ResultingFrameRate), re-read whenever one of those changes.
"""

import sys
import threading
from pathlib import Path

import numpy as np

# the device layer lives at the repo root, outside kalishlot/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'basler_cam'))
from basler_cameras import BaslerCamera, CameraStreamer  # noqa: E402

from .camera_base import CameraAdapterBase, StreamerROIMixin  # noqa: E402


class BaslerCameraAdapter(StreamerROIMixin, CameraAdapterBase):
    type_name = 'basler_camera'
    display_name = 'Basler camera'

    MAX_LIVE = 2  # USB3 bandwidth: more cameras drop frames
    DISPLAY_DOWNSAMPLE = 2  # 2048x2048 sensor -> 1024x1024 display stream
    LEVELS_MAX = 4095  # Mono12
    PIXEL_SIZE_MM = 5.5 / 1000.0  # acA2040 pixel pitch
    RESTORE_SETTLE_S = 0.5  # settings apply on the streamer thread
    # asked for as the frame rate, so it never caps: the camera clips it to
    # its own ceiling, and the exposure, ROI and link decide the rate
    UNCAPPED_RATE_HZ = 1e6

    _open_serials = set()
    _open_lock = threading.Lock()

    @staticmethod
    def list_available():
        return [{'address': d['serial_number'],
                 'label': f"{d['model']} s/n {d['serial_number']}"}
                for d in BaslerCamera.list_devices()]

    def __init__(self, address):
        super().__init__(address)
        self.camera = BaslerCamera(address)
        self.streamer = None
        self._settings = {}
        self._limits = {}
        self._shape = [2048, 2048]  # uncropped sensor; read at _open()

    def _label(self):
        return f'{self.display_name} — s/n {self.address}'

    # ------------------------------------------------------ hardware hooks
    def _open(self):
        with self._open_lock:
            if len(self._open_serials) >= self.MAX_LIVE:
                raise RuntimeError(
                    f'at most {self.MAX_LIVE} Basler cameras can stream at '
                    f'once (USB3 bandwidth); close another camera box first')
            try:
                self.camera.open()
            except Exception as error:
                raise RuntimeError(
                    f'{error} — if the camera is open in another program '
                    f'(e.g. the pylon Viewer or the desktop GUI), close it '
                    f'there first') from error
            self._open_serials.add(self.address)

        # read settings/limits/shape before streaming starts; afterwards all
        # camera access must go through streamer.submit()
        self._settings = {'exposure': self.camera.exposure_us,
                          'gain': self.camera.gain_db}
        self._limits = {'exposure': self.camera.exposure_limits_us,
                        'gain': self.camera.gain_limits_db}
        # Start uncropped whatever the camera was left set to (the pylon
        # Viewer or an earlier script may have left an ROI behind): 'no ROI'
        # in the box must mean the whole sensor. A stored ROI of our own is
        # re-applied a moment later by restore_settings(). Not guarded: a
        # camera whose geometry cannot be normalised would go on to describe
        # itself as delivering frames it is not, so failing to open (with the
        # reason shown to the user) is the honest outcome.
        self.camera.set_roi_full()
        width, height = self.camera.max_frame_size
        self._shape = [height, width]
        # The device layer opens at a 10 Hz cap; asking for more than the
        # camera can do leaves the exposure and readout to set the rate.
        self.camera.frame_rate_hz = self.UNCAPPED_RATE_HZ
        self._settings['framerate'] = self.camera.resulting_frame_rate
        self.streamer = CameraStreamer(self.camera,
                                       on_frame=self._on_frame,
                                       on_error=self._on_error)
        self.streamer.start()

    def _close(self):
        if self.streamer is not None:
            self.streamer.stop()
            self.streamer = None
        self.camera.close()
        with self._open_lock:
            self._open_serials.discard(self.address)

    def _play(self):
        self.streamer.resume()

    def _pause(self):
        self.streamer.pause()

    def _snap(self):
        self.streamer.snap()

    def _sensor_shape(self):
        return self._shape

    def _settings_schema(self):
        exposure_min, exposure_max = self._limits.get('exposure', (28, 1e7))
        gain_min, gain_max = self._limits.get('gain', (0.0, 23.0))
        return [{'name': 'exposure', 'label': 'exposure', 'unit': 'μs',
                 'min': exposure_min, 'max': exposure_max, 'decimals': 0,
                 'value': self._settings.get('exposure', 0.0)},
                {'name': 'gain', 'label': 'gain', 'unit': 'dB',
                 'min': gain_min, 'max': gain_max, 'decimals': 1,
                 'value': self._settings.get('gain', 0.0)},
                {'name': 'framerate', 'label': 'frame rate', 'unit': 'Hz',
                 'decimals': 1, 'readonly': True,
                 'value': self._settings.get('framerate', 0.0)}]

    def _apply_setting(self, name, value):
        if name not in ('exposure', 'gain'):
            raise ValueError(f'unknown setting {name!r}')

        def apply(camera):
            if name == 'exposure':
                camera.exposure_us = value
                accepted = camera.exposure_us
            else:
                camera.gain_db = value
                accepted = camera.gain_db
            self._settings[name] = accepted
            self.emit({'type': 'setting_applied', 'name': name,
                       'value': accepted})
            if name == 'exposure':
                self._show_frame_rate(camera)

        self.streamer.submit(apply)

    def _after_roi_applied(self, camera):
        # fewer rows to read out: a faster rate at the same exposure
        self._show_frame_rate(camera)

    def _show_frame_rate(self, camera):
        """Re-read the rate the camera now runs at and send it to the box."""
        self._settings['framerate'] = camera.resulting_frame_rate
        self.emit({'type': 'setting_applied', 'name': 'framerate',
                   'value': self._settings['framerate']})

    # ---------------------------------------------- streaming-thread callbacks
    def _on_frame(self, frame):
        small = frame[::self.DISPLAY_DOWNSAMPLE, ::self.DISPLAY_DOWNSAMPLE]
        self._store_camera_frame(frame, (small >> 4).astype(np.uint8))

    def _on_error(self, error):
        self.emit({'type': 'error', 'message': str(error)})
