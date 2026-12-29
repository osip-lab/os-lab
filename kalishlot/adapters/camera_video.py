"""Video recording to disk, started and stopped from the camera box.

Separate from the in-memory recording in camera_base (start_recording), which
belongs to the alignment loop: this one streams to a file from its own thread,
so its length is not bounded by memory and the two can run at the same time.

Formats:
  mp4   the 8-bit display frames. H.264 at the requested bitrate when
        imageio-ffmpeg is installed; otherwise OpenCV's mp4v, which has no
        bitrate control. Frames are repeated or skipped to keep the requested
        frame rate, so playback runs in real time.
  raw   the full-depth frames, uncompressed, in a .raw file with a .json
        sidecar. Skips frames above the requested rate, never repeats one.

Files go to kalishlot/recordings/ on the server PC.
"""

import json
import queue
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

VIDEO_DIR = Path(__file__).resolve().parents[1] / 'recordings'
VIDEO_MAX_S = 3600.0
VIDEO_QUEUE_FRAMES = 64


class VideoRecorder:
    """One recording: put() from the frame thread, everything else here."""

    def __init__(self, path, fmt, fps, duration_s, bitrate_mbps, on_event):
        self.path, self.fmt = path, fmt
        self.fps, self.duration_s = fps, duration_s
        self.bitrate_mbps = bitrate_mbps
        self.on_event = on_event
        self.n_total = max(1, int(round(fps * duration_s)))
        self.written = 0
        self.dropped = 0
        self.done = False
        self._queue = queue.Queue(maxsize=VIDEO_QUEUE_FRAMES)
        self._stop = threading.Event()
        self._started = time.time()
        self._shape = None
        self._dtype = None
        self._writer = None
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name='video-recorder')
        self._thread.start()

    def put(self, frame, display):
        if self.done or self._stop.is_set():
            return
        source = display if self.fmt == 'mp4' else frame
        try:
            self._queue.put_nowait((time.time(), np.array(source, copy=True)))
        except queue.Full:
            self.dropped += 1   # the disk is slow: never stall the camera

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=10)

    def _open(self, frame):
        self._shape, self._dtype = frame.shape, frame.dtype
        height, width = frame.shape
        if self.fmt == 'raw':
            self._writer = open(self.path, 'wb')
        elif imageio_ffmpeg is not None:
            self._writer = imageio_ffmpeg.write_frames(
                str(self.path), (width - width % 2, height - height % 2),
                fps=self.fps, codec='libx264', bitrate=f'{self.bitrate_mbps}M',
                pix_fmt_in='gray', pix_fmt_out='yuv420p', macro_block_size=1,
                # without a cap, short noisy clips overshoot the estimate
                output_params=['-maxrate', f'{self.bitrate_mbps}M',
                               '-bufsize', f'{self.bitrate_mbps / 2}M'])
            self._writer.send(None)
        else:
            import cv2
            self._writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*'mp4v'), self.fps,
                (width - width % 2, height - height % 2), False)
            if not self._writer.isOpened():
                raise RuntimeError('OpenCV could not open the video file')

    def _write(self, t, frame):
        # how many video frames are due by the time this camera frame arrived
        due = min(int((t - self._started) * self.fps) + 1, self.n_total)
        count = due - self.written
        if count <= 0:
            return
        if self.fmt == 'raw':
            self._writer.write(frame.tobytes())
            self.written += 1
            return
        height, width = frame.shape
        data = np.ascontiguousarray(frame[:height - height % 2, :width - width % 2])
        for _ in range(count):
            if imageio_ffmpeg is not None:
                self._writer.send(data.tobytes())
            else:
                self._writer.write(data)
            self.written += 1

    def _close(self):
        if self._writer is None:
            return
        if self.fmt == 'mp4' and imageio_ffmpeg is None:
            self._writer.release()
        else:
            self._writer.close()

    def _loop(self):
        message = ''
        last_report = 0.0
        try:
            while True:
                now = time.time()
                # by time as well as by count: a paused camera sends nothing
                if (self.written >= self.n_total
                        or now - self._started > self.duration_s + 1.0):
                    break
                if self._stop.is_set() and self._queue.empty():
                    message = 'stopped'
                    break
                if now - last_report > 0.5:
                    last_report = now
                    self.on_event(self.status())
                try:
                    t, frame = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if t - self._started > self.duration_s:
                    break
                if self._writer is None:
                    self._open(frame)
                elif frame.shape != self._shape:
                    message = 'stopped: the ROI changed'
                    break
                self._write(t, frame)
        except Exception as error:
            message = f'failed: {error}'
        try:
            self._close()
            if self.fmt == 'raw' and self._shape is not None:
                self.path.with_suffix('.json').write_text(json.dumps(
                    {'frames': self.written, 'height': self._shape[0],
                     'width': self._shape[1], 'dtype': str(self._dtype),
                     'requested_fps': self.fps,
                     'elapsed_s': min(time.time() - self._started, self.duration_s)},
                    indent=1))
        except Exception as error:
            message = f'failed: {error}'
        if not self.written and not message:
            message = 'failed: the camera delivered no frames'
        self.done = True
        self.on_event(self.status(message))

    def status(self, message=''):
        return {'type': 'video', 'recording': not self.done,
                'elapsed_s': min(time.time() - self._started, self.duration_s),
                'duration_s': self.duration_s, 'frames': self.written,
                'dropped': self.dropped, 'path': str(self.path),
                'size_bytes': self.path.stat().st_size if self.path.exists() else 0,
                'message': message}


class CameraVideoMixin:
    """Commands video_start / video_stop and the 'video' event."""

    def _init_video(self):
        self._video = None

    def _video_frame(self, frame, display):
        video = self._video
        if video is not None:
            video.put(frame, display)

    def _stop_video(self):
        if self._video is not None:
            self._video.stop()

    def video_describe(self):
        VIDEO_DIR.mkdir(exist_ok=True)
        return {'video': self._video.status() if self._video else None,
                'video_bitrate': imageio_ffmpeg is not None,
                'video_free_bytes': shutil.disk_usage(VIDEO_DIR).free}

    def video_command(self, name, args):
        """Return None if the command isn't a video one."""
        if name == 'video_stop':
            self._stop_video()
            return {'ok': True}
        if name != 'video_start':
            return None
        if self._video is not None and not self._video.done:
            raise ValueError('a video is already being recorded')
        if not self._playing:
            raise ValueError('the camera is paused: press play first')
        fmt = args.get('format', 'mp4')
        if fmt not in ('mp4', 'raw'):
            raise ValueError(f'unknown video format {fmt!r}')
        fps = float(args['fps'])
        duration_s = float(args['duration_s'])
        bitrate = float(args.get('bitrate_mbps', 20.0))
        if not (0 < fps <= 1000 and 0 < duration_s <= VIDEO_MAX_S and 0 < bitrate <= 1000):
            raise ValueError(f'fps up to 1000, length up to {VIDEO_MAX_S:g} s, '
                             f'bitrate up to 1000 Mbit/s')
        VIDEO_DIR.mkdir(exist_ok=True)
        safe = ''.join(c if c.isalnum() or c in '-_' else '-' for c in self.address)
        path = VIDEO_DIR / f'{safe}_{datetime.now():%Y%m%d_%H%M%S}.{fmt}'
        self._video = VideoRecorder(path, fmt, fps, duration_s, bitrate, self.emit)
        return {'ok': True, 'path': str(path)}
