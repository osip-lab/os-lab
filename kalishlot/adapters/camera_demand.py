"""Who needs a camera's computed feature (Gaussian fit, centre of mass) right now.

A feature is computed while anyone needs it, and only once however many need
it. Three kinds of need:
  display  the camera box's checkbox: the box draws the overlay (fit_on /
           fit_off, com_on / com_off). It is the only one the box shows.
  holders  in-process consumers that need it continuously (the analysis box
           while it has a row on it): require(feature, holder) until
           release(feature, holder).
  lease    request-based consumers (the aligner, scripts asking com_samples
           over HTTP): each request keeps the feature computed for LEASE_S
           more, so nothing has to remember to switch it off.
So the camera box needs no checkbox ticked for another box, the aligner or a
script to get fit or centre-of-mass results; ticking it only shows them.
"""

import threading
import time

LEASE_S = 60.0


class Demand:
    def __init__(self):
        self.display = False
        self._holders = set()
        self._lease_until = 0.0
        self._lock = threading.Lock()

    def active(self):
        return (self.display or bool(self._holders)
                or time.monotonic() < self._lease_until)

    def add(self, holder):
        with self._lock:
            self._holders.add(holder)

    def discard(self, holder):
        with self._lock:
            self._holders.discard(holder)

    def extend(self, seconds=LEASE_S):
        with self._lock:
            self._lease_until = max(self._lease_until, time.monotonic() + seconds)

    def reset(self):
        with self._lock:
            self.display = False
            self._holders.clear()
            self._lease_until = 0.0
