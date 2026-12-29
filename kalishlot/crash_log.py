"""Crash forensics: a log that survives a Windows blue screen.

The lab PC has been rebooting with blue screens (kernel bugchecks), and the
question is whether kalishlot - or rather one of the vendor drivers its devices
drive (camera, scope, motion) - is what sets them off. A blue screen kills the
whole machine, so nothing can be written at the moment of the crash. Instead
this module keeps a record that is always up to date on disk:

* every device operation (open, close, lend, return, command, failure) is
  appended to logs/crash_log.txt the moment it happens, and
* a heartbeat line every HEARTBEAT_S seconds lists the open devices and the
  process' and system's resource use,

each line flushed and fsync'ed, so after a crash the tail of the file says what
kalishlot was doing in its last seconds.

On the next start it looks back: if the previous session never shut down
cleanly, it says so, and it reads from the Windows System log every crash
(Kernel-Power event 41, which carries the bugcheck code) since the previous
session began, marking each as happening while kalishlot was running or not.
Over a few crashes that answers the question with data:

    findstr /C:"WINDOWS CRASH" kalishlot\\logs\\crash_log.txt

Python-level native crashes (a vendor DLL killing the interpreter, not the
machine) are caught separately by faulthandler, into logs/faulthandler.txt.

Pure Python, no GUI; the server calls start() from its __main__ block only, so
importing the app (smoke test, scripts) does not touch the logs.
"""

import faulthandler
import json
import os
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

try:
    import psutil
except ImportError:  # the heartbeat then carries less, nothing breaks
    psutil = None

LOG_DIR = Path(__file__).parent / 'logs'
LOG_PATH = LOG_DIR / 'crash_log.txt'
OLD_LOG_PATH = LOG_DIR / 'crash_log.1.txt'
MARKER_PATH = LOG_DIR / 'session.json'
FAULTHANDLER_PATH = LOG_DIR / 'faulthandler.txt'
HEARTBEAT_S = 10.0
MAX_LOG_BYTES = 5_000_000  # then rotated to crash_log.1.txt (one generation)

# the bugchecks this PC has actually shown, and a few more common ones
BUGCHECK_NAMES = {
    0x0: 'no bugcheck recorded (hard reset, power loss or total hang)',
    0x1: 'APC_INDEX_MISMATCH',
    0xA: 'IRQL_NOT_LESS_OR_EQUAL',
    0x1A: 'MEMORY_MANAGEMENT',
    0x1E: 'KMODE_EXCEPTION_NOT_HANDLED',
    0x34: 'CACHE_MANAGER',
    0x3B: 'SYSTEM_SERVICE_EXCEPTION',
    0x4A: 'IRQL_GT_ZERO_AT_SYSTEM_SERVICE',
    0x50: 'PAGE_FAULT_IN_NONPAGED_AREA',
    0x7E: 'SYSTEM_THREAD_EXCEPTION_NOT_HANDLED',
    0x7F: 'UNEXPECTED_KERNEL_MODE_TRAP',
    0x9F: 'DRIVER_POWER_STATE_FAILURE',
    0xBE: 'ATTEMPTED_WRITE_TO_READONLY_MEMORY',
    0xC4: 'DRIVER_VERIFIER_DETECTED_VIOLATION',
    0xD1: 'DRIVER_IRQL_NOT_LESS_OR_EQUAL',
    0xEF: 'CRITICAL_PROCESS_DIED',
    0xF7: 'DRIVER_OVERRAN_STACK_BUFFER',
    0xFC: 'ATTEMPTED_EXECUTE_OF_NOEXECUTE_MEMORY',
    0x116: 'VIDEO_TDR_FAILURE',
    0x124: 'WHEA_UNCORRECTABLE_ERROR (hardware)',
    0x133: 'DPC_WATCHDOG_VIOLATION',
    0x139: 'KERNEL_SECURITY_CHECK_FAILURE',
    0x162: 'KERNEL_AUTO_BOOST_INVALID_LOCK_RELEASE',
    0x192: 'KERNEL_AUTO_BOOST_LOCK_ACQUISITION_WITH_RAISED_IRQL',
}

_lock = threading.Lock()
_started = False
_session = {}            # what MARKER_PATH holds for the running session
_devices_snapshot = None  # callable -> (open device ids, loaned device ids)
_faulthandler_file = None


def _now():
    return datetime.now().isoformat(sep=' ', timespec='milliseconds')


def _append(line):
    """Append one line and force it to disk. Never raises: forensics must not
    break device control."""
    try:
        with open(LOG_PATH, 'a', encoding='utf-8') as file:
            file.write(f'{_now()}  {line}\n')
            file.flush()
            os.fsync(file.fileno())
    except Exception:
        pass


def _write_marker():
    try:
        temporary = MARKER_PATH.with_suffix('.tmp')
        with open(temporary, 'w', encoding='utf-8') as file:
            json.dump(_session, file, indent=1)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, MARKER_PATH)
    except Exception:
        pass


def event(message):
    """Record one thing kalishlot did. A no-op until start() ran."""
    if _started:
        with _lock:
            _append(message)


# ----------------------------------------------------------------- heartbeat
def _resources():
    if psutil is None:
        return ''
    try:
        process = psutil.Process()
        with process.oneshot():
            rss_mb = process.memory_info().rss / 2**20
            threads = process.num_threads()
            handles = process.num_handles() if hasattr(process, 'num_handles') else -1
        memory = psutil.virtual_memory()
        cpu = psutil.cpu_percent(interval=None)  # since the previous heartbeat
        children = len(process.children(recursive=True))
        return (f' | rss {rss_mb:.0f} MB, threads {threads}, handles {handles}, '
                f'children {children} | system: cpu {cpu:.0f}%, '
                f'ram {memory.percent:.0f}% used, {memory.available / 2**30:.1f} GB free')
    except Exception as error:
        return f' | resources unavailable: {error}'


def _heartbeat_loop():
    while True:
        time.sleep(HEARTBEAT_S)
        try:
            open_ids, loaned_ids = _devices_snapshot() if _devices_snapshot else ([], [])
        except Exception:
            open_ids, loaned_ids = ['?'], []
        line = f'heartbeat | open: {", ".join(open_ids) or "-"}'
        if loaned_ids:
            line += f' | on loan: {", ".join(loaned_ids)}'
        line += _resources()
        with _lock:
            _rotate_if_big()
            _append(line)
            _session['last_heartbeat'] = _now()
            _write_marker()


def _rotate_if_big():
    try:
        if LOG_PATH.stat().st_size > MAX_LOG_BYTES:
            os.replace(LOG_PATH, OLD_LOG_PATH)
    except Exception:
        pass


# --------------------------------------------------- previous-session review
def _windows_crashes_since(since):
    """Kernel-Power event 41 (unexpected reboot) records since `since` (a
    local naive datetime): [(reboot time, bugcheck code, (p1..p4))]. Empty
    off Windows or when the log cannot be read."""
    if sys.platform != 'win32':
        return []
    since_utc = since.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.000Z')
    query = ("*[System[Provider[@Name='Microsoft-Windows-Kernel-Power'] and "
             f"EventID=41 and TimeCreated[@SystemTime>='{since_utc}']]]")
    try:
        output = subprocess.run(
            ['wevtutil', 'qe', 'System', f'/q:{query}', '/f:xml'],
            capture_output=True, text=True, timeout=30,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout
    except Exception:
        return []
    namespace = {'e': 'http://schemas.microsoft.com/win/2004/08/events/event'}
    crashes = []
    # wevtutil prints one <Event> element after another, no root element
    for chunk in output.split('</Event>'):
        if '<Event' not in chunk:
            continue
        try:
            root = ET.fromstring(chunk[chunk.index('<Event'):] + '</Event>')
            stamp = root.find('e:System/e:TimeCreated', namespace).get('SystemTime')
            when = datetime.fromisoformat(stamp[:26].rstrip('Z') + '+00:00').astimezone()
            data = {d.get('Name'): (d.text or '0')
                    for d in root.findall('e:EventData/e:Data', namespace)}
            code = int(data.get('BugcheckCode', '0'))
            params = tuple(int(data.get(f'BugcheckParameter{i}', '0'), 0) & (2**64 - 1)
                           for i in range(1, 5))
            crashes.append((when.replace(tzinfo=None), code, params))
        except Exception:
            continue
    return sorted(crashes)


def _review_previous_session(previous):
    if not previous:
        _append('no previous session on record')
        return
    try:
        started = datetime.fromisoformat(previous['started'])
    except Exception:
        return
    clean = previous.get('clean_exit')
    last_seen = previous.get('clean_exit') or previous.get('last_heartbeat') or previous['started']
    if clean:
        _append(f'previous session (pid {previous.get("pid")}, started {previous["started"]}) '
                f'shut down cleanly at {clean}')
    else:
        _append(f'PREVIOUS SESSION ENDED UNCLEANLY (pid {previous.get("pid")}, started '
                f'{previous["started"]}); last heartbeat {last_seen} - see the lines '
                f'just before this start for what it was doing')
    last_seen_time = datetime.fromisoformat(last_seen)
    crashes = _windows_crashes_since(started)
    blamed = False
    for when, code, params in crashes:
        name = BUGCHECK_NAMES.get(code, 'unknown')
        params_text = ', '.join(f'0x{p:X}' for p in params)
        # the reboot after the crash that ended an unclean session is the
        # first one after its last heartbeat; every other one happened while
        # kalishlot was not running (or after a clean exit)
        running = not clean and not blamed and when > last_seen_time
        blamed = blamed or running
        where = ('while kalishlot WAS running (last heartbeat '
                 f'{last_seen}, reboot {(when - last_seen_time).total_seconds() / 60:.0f} '
                 'min later)') if running else 'while kalishlot was NOT running'
        _append(f'WINDOWS CRASH (reboot at {when.isoformat(sep=" ", timespec="seconds")}): '
                f'bugcheck 0x{code:X} {name} ({params_text}) {where}')
    if not clean and not blamed:
        _append('no Windows crash recorded after the previous session: it was killed '
                '(terminal closed, Task Manager, a Python-level crash - see '
                f'{FAULTHANDLER_PATH.name}) rather than taken down with the machine')


# --------------------------------------------------------------- start/stop
def start(devices_snapshot=None):
    """Begin logging for this server process. `devices_snapshot` returns
    (open device ids, loaned device ids) for the heartbeat."""
    global _started, _devices_snapshot, _faulthandler_file, _session
    if _started:
        return
    try:
        LOG_DIR.mkdir(exist_ok=True)
    except Exception:
        return
    _devices_snapshot = devices_snapshot
    try:
        previous = json.loads(MARKER_PATH.read_text(encoding='utf-8'))
    except Exception:
        previous = None
    _rotate_if_big()
    _session = {'pid': os.getpid(), 'started': _now(), 'last_heartbeat': None,
                'clean_exit': None}
    _write_marker()
    _started = True
    boot = ''
    if psutil is not None:
        try:
            boot = f', windows booted {datetime.fromtimestamp(psutil.boot_time()):%Y-%m-%d %H:%M:%S}'
        except Exception:
            pass
    with _lock:
        _append('=' * 70)
        _append(f'kalishlot START pid {os.getpid()}, python {sys.version.split()[0]}{boot}')
    # the event-log query takes a moment; it must not hold up the server
    threading.Thread(target=lambda: _locked(_review_previous_session, previous),
                     name='crash-log-review', daemon=True).start()
    threading.Thread(target=_heartbeat_loop, name='crash-log-heartbeat',
                     daemon=True).start()
    try:
        _faulthandler_file = open(FAULTHANDLER_PATH, 'a', encoding='utf-8')
        _faulthandler_file.write(f'\n=== kalishlot pid {os.getpid()} started {_now()}\n')
        _faulthandler_file.flush()
        faulthandler.enable(_faulthandler_file, all_threads=True)
    except Exception:
        pass
    if psutil is not None:
        psutil.cpu_percent(interval=None)  # prime: the first call returns 0


def _locked(function, *args):
    with _lock:
        function(*args)


def stop():
    """Mark a clean shutdown - the next start then knows this session did not
    end in a crash. A no-op when start() never ran."""
    if not _started:
        return
    with _lock:
        _append('kalishlot clean shutdown')
        _session['clean_exit'] = _now()
        _write_marker()
