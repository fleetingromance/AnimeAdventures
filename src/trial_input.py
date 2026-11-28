"""Foreground-only Windows input for an explicitly armed one-placement trial."""
import ctypes as ct
from ctypes import wintypes as w
from contextlib import contextmanager
from threading import Event, Lock, Thread
import time

from .capture import FocusUnavailable, Unavailable, stop_pressed


class TrialStopped(RuntimeError):
    pass


class Guard:
    focus_grace_seconds = .25

    def __init__(self, windows, client, stop=stop_pressed):
        self.windows, self.client, self.stop = windows, client, stop
        self.reason = None
        self.focus_events = []
        self._lock = Lock()
        self._focus_since = None
        self._last_focus_sample = None
        last_process = getattr(windows, "last_process", None)
        self._expected_pid = last_process[1] if last_process and last_process[0] == client.hwnd else None

    def _identity(self, hwnd):
        describe = getattr(self.windows, "window_identity", None)
        if describe is None:
            return {"hwnd": hwnd or None, "pid": None, "title": None, "exists": bool(hwnd)}
        return describe(hwnd)

    def _log_focus(self, phase, hwnd, detail):
        expected = self._identity(self.client.hwnd)
        foreground = self._identity(hwnd)
        foreground_pid = foreground["pid"]
        if not expected["exists"] or (self._expected_pid is not None and expected["pid"] != self._expected_pid):
            status = "expected-handle-stale-or-unverified"
        elif not hwnd:
            status = "null-foreground"
        elif hwnd != self.client.hwnd:
            status = "different-handle-same-process" if foreground_pid and foreground_pid == self._expected_pid else "other-handle"
        else:
            status = "expected-handle"
        self.focus_events.append({"at": time.time(), "phase": phase, "status": status, "detail": detail,
                                  "foreground": foreground, "expected": expected, "expected_pid": self._expected_pid})
        del self.focus_events[:-100]

    def _pause(self, hwnd, detail):
        now = time.monotonic()
        sample = hwnd, detail
        if self._focus_since is None:
            self._focus_since = now
            self._log_focus("paused", hwnd, detail)
        elif self._last_focus_sample != sample:
            self._log_focus("rechecking", hwnd, detail)
        self._last_focus_sample = sample
        if now-self._focus_since >= self.focus_grace_seconds:
            self.reason = "Roblox focus, bounds or visibility changed"
            self._log_focus("terminated", hwnd, detail)

    def _verify(self):
        try:
            actual = self.windows.foreground()
        except Unavailable as error:
            return getattr(error, "hwnd", None), str(error)
        hwnd = getattr(actual, "hwnd", None)
        if actual != self.client:
            return hwnd, "Foreground window or client geometry differs"
        if self._expected_pid is not None and self.windows.window_pid(hwnd) != self._expected_pid:
            return hwnd, "Expected Roblox process could not be confirmed"
        if not self.windows.unobscured(self.client):
            return hwnd, "Roblox client is obscured"
        raw = getattr(getattr(self.windows, "user", None), "GetForegroundWindow", None)
        if raw is not None:
            latest = raw()
            if latest != hwnd:
                return latest, "Foreground changed during guard verification"
        return hwnd, None

    def check(self):
        while True:
            with self._lock:
                if self.stop():
                    self.reason = "F8 emergency stop"
                if self.reason:
                    raise TrialStopped(self.reason)
                hwnd, detail = self._verify()
                if detail is None:
                    if self._last_focus_sample is not None:
                        self._log_focus("resumed", hwnd, "Original Roblox client reverified")
                        self._focus_since = self._last_focus_sample = None
                    return
                self._pause(hwnd, detail)
                if self.reason:
                    raise TrialStopped(self.reason)
                remaining = self.focus_grace_seconds-(time.monotonic()-self._focus_since)
            time.sleep(max(0, min(.012, remaining)))

    def retry_capture(self, error):
        with self._lock:
            if not self.reason:
                self._pause(error.hwnd, str(error))
        self.check()

    def dispatch(self, operation, *, release):
        if release:
            # Cleanup after F8 is safe only while the original Roblox client still verifies.
            with self._lock:
                hwnd, detail = self._verify()
                if detail is not None:
                    self._log_focus("release-withheld", hwnd, detail)
                    return 0
                return operation()
        while True:
            with self._lock:
                if self.stop():
                    self.reason = "F8 emergency stop"
                if self.reason:
                    raise TrialStopped(self.reason)
                hwnd = self.windows.user.GetForegroundWindow()
                if hwnd == self.client.hwnd and self._last_focus_sample is None:
                    return operation()
                if hwnd != self.client.hwnd:
                    self._pause(hwnd, "Foreground changed before input dispatch")
            self.check()

    def wait(self, seconds):
        deadline = time.monotonic()+seconds
        while True:
            self.check()
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(.025, remaining))

    @contextmanager
    def monitor(self):
        """Latch a short stop or focus change while vision code is processing."""
        done = Event()

        def watch():
            foreground = self.windows.user.GetForegroundWindow
            while not done.wait(.012):
                with self._lock:
                    if self.reason:
                        return
                    if self.stop():
                        self.reason = "F8 emergency stop"
                        return
                    hwnd = foreground()
                    if hwnd != self.client.hwnd:
                        self._pause(hwnd, "Background foreground sample differed")
                    elif self._last_focus_sample is not None and self._last_focus_sample[0] != self.client.hwnd:
                        # A brief raw recovery ends the mismatch timer. Inputs
                        # still wait for the full foreground check on the input thread.
                        self._focus_since = None

        worker = Thread(target=watch, daemon=True)
        worker.start()
        try:
            yield
        finally:
            done.set()
            worker.join()


class Mouse(ct.Structure):
    _fields_ = [("x", w.LONG), ("y", w.LONG), ("data", w.DWORD), ("flags", w.DWORD),
                ("time", w.DWORD), ("extra", ct.c_size_t)]


class Key(ct.Structure):
    _fields_ = [("vk", w.WORD), ("scan", w.WORD), ("flags", w.DWORD), ("time", w.DWORD),
                ("extra", ct.c_size_t)]


class InputData(ct.Union):
    _fields_ = [("mouse", Mouse), ("key", Key)]


class Input(ct.Structure):
    _fields_ = [("kind", w.DWORD), ("data", InputData)]


def mouse(flags, x=0, y=0, data=0):
    return Input(0, InputData(mouse=Mouse(x, y, data & 0xffffffff, flags, 0, 0)))


def keyboard(key, flags=0):
    return Input(1, InputData(key=Key(ord(key), 0, flags, 0, 0)))


class TrialInput:
    def __init__(self, guard, *, armed=False):
        if not armed:
            raise TrialStopped("Live trial requires explicit arming")
        self.guard = guard
        user = guard.windows.user
        self.send_input = user.SendInput
        self.send_input.argtypes = [w.UINT, ct.POINTER(Input), ct.c_int]
        self.send_input.restype = w.UINT
        self.clicked = False
        self.selected = False

    def _send(self, events):
        release_only = all((event.kind == 1 and event.data.key.flags & 2)
                           or (event.kind == 0 and event.data.mouse.flags in {0x0004, 0x0010})
                           for event in events)
        group = (Input*len(events))(*events)
        return self.guard.dispatch(lambda: self.send_input(len(group), group, ct.sizeof(Input)), release=release_only)

    def send(self, events, release=None):
        self.guard.check()
        if self._send(events) != len(events):
            self.guard.reason = "Windows did not deliver every input"
            if release is not None:
                self._send([release])
            raise TrialStopped(self.guard.reason)

    def move(self, point):
        client = self.guard.client
        x, y = point
        if not (0 < x < client.width-1 and 0 < y < client.height-1):
            raise TrialStopped("Point outside the Roblox client")
        desktop = self.guard.windows.virtual_monitor()
        if min(desktop["width"], desktop["height"]) < 2:
            raise TrialStopped("Windows could not resolve the input desktop")
        dx = round((client.x+x-desktop["left"])*65535/(desktop["width"]-1))
        dy = round((client.y+y-desktop["top"])*65535/(desktop["height"]-1))
        if not (0 <= dx <= 65535 and 0 <= dy <= 65535):
            raise TrialStopped("Point outside the virtual desktop")
        self.send([mouse(0x8000|0x4000|0x0001, x=dx, y=dy)])

    def zoom_out(self):
        self.send([mouse(0x0800, data=-120)])

    def pitch(self, pixels):
        if abs(pixels) > 48:
            raise TrialStopped("Pitch action exceeds trial bound")
        # Down and up are split so Roblox can see a held orbit button for a frame.
        self.send([mouse(0x0008)], mouse(0x0010))
        try:
            self.guard.wait(.055)
            self.send([mouse(0x0001|0x2000, y=pixels)])
            self.guard.wait(.065)
        finally:
            if self._send([mouse(0x0010)]) != 1:
                self.guard.reason = self.guard.reason or "Windows could not release the right mouse button"
                raise TrialStopped(self.guard.reason)

    def slot_one(self):
        if self.selected or self.clicked:
            raise TrialStopped("The trial permits one hotbar selection")
        self.selected = True
        client = self.guard.client
        point = (round(.346*client.width), round(.913*client.height))
        self.move(point)
        self.guard.wait(.05)
        self._click_here(point)

    def cancel_preview(self):
        self.send([keyboard("Q"), keyboard("Q", 2)], keyboard("Q", 2))

    def place_once(self, point):
        if self.clicked or not self.selected:
            raise TrialStopped("The trial permits only one placement click")
        self.clicked = True
        self._click_here(point)

    def _click_here(self, point):
        self.guard.check()
        actual = self.guard.windows.cursor(self.guard.client)
        if actual is None:
            raise TrialStopped("Cursor left the Roblox client")
        px = (actual[0]*self.guard.client.width, actual[1]*self.guard.client.height)
        if max(abs(a-b) for a, b in zip(point, px)) > 3:
            raise TrialStopped("Cursor moved after preview verification")
        release = mouse(0x0004)
        self.send([mouse(0x0002)], release)
        try:
            self.guard.wait(.055)
        finally:
            if self._send([release]) != 1:
                self.guard.reason = self.guard.reason or "Windows could not release the left mouse button"
                raise TrialStopped(self.guard.reason)

