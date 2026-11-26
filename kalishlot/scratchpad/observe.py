"""Listen to a running kalishlot from a standalone script — the scratchpad helper.

Scratchpad scripts are one-off calculations on data kalishlot already
collects. They run as separate programs next to the GUI, change nothing in it,
and never own hardware: they only listen to the same per-device event streams
the browser boxes listen to (see README.md in this folder).

    from observe import Observer, CameraFits

    obs = Observer()
    cam = obs.find('near')                   # substring of id, label or box name
    fits = CameraFits(cam)                   # newest beam fits, in mm
    obs.subscribe(cam['device_id'], fits.on_event)
    ...                                      # read fits.latest() / fits.mean()

Run this file directly to list the devices kalishlot has open:

    python kalishlot/scratchpad/observe.py
"""

import json
import math
import threading
import time
import urllib.parse
import urllib.request
from collections import deque

from websockets.sync.client import connect

KALISHLOT_URL = 'http://localhost:8090'
RECONNECT_S = 2.0   # wait between attempts when a device is closed / on loan


class Observer:
    """Read-only client of a running kalishlot server."""

    def __init__(self, url=KALISHLOT_URL):
        self.url = url.rstrip('/')
        self._stop = threading.Event()
        self._threads = []

    # ------------------------------------------------------------ REST
    def devices(self):
        """Every open device: its describe() plus 'device_id'."""
        with urllib.request.urlopen(f'{self.url}/api/devices', timeout=10) as r:
            return json.loads(r.read())

    def find(self, match):
        """The one open device whose id, label or box name (the free text
        next to the box title) contains `match`, case-insensitive. Raises if
        none or several match."""
        needle = match.lower()
        found = [d for d in self.devices()
                 if any(needle in d.get(key, '').lower()
                        for key in ('device_id', 'label', 'name'))]
        if len(found) != 1:
            listing = '\n'.join(f'  {describe_line(d)}'
                                for d in self.devices()) or '  (none)'
            what = 'no device matches' if not found else 'several devices match'
            raise LookupError(f'{what} {match!r}; open devices:\n{listing}')
        return found[0]

    # ------------------------------------------------------- event stream
    def subscribe(self, device_id, on_event, types=None):
        """Call on_event(device_id, event) for each JSON event of the device,
        from a background thread. `types` limits it to those event types.
        Survives the device being closed, lent or kalishlot restarting: the
        thread keeps retrying until stop()."""
        thread = threading.Thread(target=self._listen, daemon=True,
                                  args=(device_id, on_event, types),
                                  name=f'observe {device_id}')
        thread.start()
        self._threads.append(thread)

    def stop(self):
        self._stop.set()

    def _listen(self, device_id, on_event, types):
        ws_url = (self.url.replace('http', 'ws', 1) + '/ws/devices/'
                  + urllib.parse.quote(device_id, safe=':/'))
        warned = False
        while not self._stop.is_set():
            try:
                with connect(ws_url, open_timeout=5, max_size=None) as ws:
                    while not self._stop.is_set():
                        try:
                            message = ws.recv(timeout=0.5)
                        except TimeoutError:
                            continue
                        if isinstance(message, bytes):
                            continue      # a JPEG frame; scripts want events
                        event = json.loads(message)
                        if types is None or event.get('type') in types:
                            on_event(device_id, event)
                    return
            except Exception as error:   # closed, on loan, server down
                if not warned:
                    print(f'[observe] {device_id}: not streaming ({error}); '
                          f'retrying every {RECONNECT_S:g} s')
                    warned = True
            self._stop.wait(RECONNECT_S)


class CameraFits:
    """The newest Gaussian-fit results of one camera box, in mm.

    Needs the box's fit switched on. Each kept fit is a dict:
        w_x, w_y        1/e^2 intensity radii along the camera's x and y axes
        w_major/minor   1/e^2 radii along the beam's own principal axes
        x_0, y_0        centre
        t               time.time() when it arrived
    w_x / w_y are the second-moment widths projected on the sensor axes
    (what a knife edge along x or y would measure); they stay meaningful
    across cameras even when the ellipse's major axis flips between them.
    """

    def __init__(self, device, keep=10):
        self.device_id = device['device_id']
        self.pixel_mm = device['pixel_size_mm']
        self._fits = deque(maxlen=keep)
        self._lock = threading.Lock()

    def on_event(self, _device_id, event):
        if event.get('type') != 'fit' or not event.get('success'):
            return
        p, s = event['params'], self.pixel_mm
        c, n = math.cos(p['angle_rad']), math.sin(p['angle_rad'])
        major, minor = p['w_major'] * s, p['w_minor'] * s
        fit = {'w_x': math.sqrt((major * c) ** 2 + (minor * n) ** 2),
               'w_y': math.sqrt((major * n) ** 2 + (minor * c) ** 2),
               'w_major': major, 'w_minor': minor,
               'x_0': p['x_0'] * s, 'y_0': p['y_0'] * s,
               't': time.time()}
        with self._lock:
            self._fits.append(fit)

    def fits(self, max_age_s=None):
        """The kept fits, oldest first; only those newer than max_age_s."""
        with self._lock:
            fits = list(self._fits)
        if max_age_s is not None:
            now = time.time()
            fits = [f for f in fits if now - f['t'] <= max_age_s]
        return fits

    def latest(self):
        fits = self.fits()
        return fits[-1] if fits else None

    def mean(self, key, max_age_s=None):
        """(mean, std, count) of one fit field, or None without fits."""
        values = [f[key] for f in self.fits(max_age_s)]
        if not values:
            return None
        m = sum(values) / len(values)
        std = math.sqrt(sum((v - m) ** 2 for v in values) / len(values))
        return m, std, len(values)


def describe_line(d):
    name = f'   "{d["name"]}"' if d.get('name') else ''
    return f"{d['device_id']:40s} {d.get('label', '')}{name}"


if __name__ == '__main__':
    for d in Observer().devices():
        print(describe_line(d))
