"""Visible Roblox client capture. Run with python -m src.capture."""
import argparse
import ctypes as ct
from ctypes import wintypes as w
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import PureWindowsPath
import time

import cv2
from mss import MSS
from mss.exception import ScreenShotError
import numpy as np

from .images import ROOT, save_image


class Unavailable(RuntimeError):
    pass


class FocusUnavailable(Unavailable):
    def __init__(self, message, hwnd):
        super().__init__(message)
        self.hwnd = hwnd


def stop_pressed():
    return bool(ct.windll.user32.GetAsyncKeyState(0x77) & 0x8000)


@dataclass(frozen=True)
class Client:
    hwnd: int
    x: int
    y: int
    width: int
    height: int
    dpi: int

    def position(self, x, y):
        dx, dy = x - self.x, y - self.y
        if 0 <= dx < self.width and 0 <= dy < self.height:
            return (dx / self.width, dy / self.height)


class Windows:
    def __init__(self):
        self.user = ct.WinDLL("user32", use_last_error=True)
        self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        self.callback = ct.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)
        signatures = [
            (self.user, "GetForegroundWindow", [], w.HWND),
            (self.user, "GetClientRect", [w.HWND, ct.POINTER(w.RECT)], w.BOOL),
            (self.user, "ClientToScreen", [w.HWND, ct.POINTER(w.POINT)], w.BOOL),
            (self.user, "GetWindowThreadProcessId", [w.HWND, ct.POINTER(w.DWORD)], w.DWORD),
            (self.user, "GetWindowTextW", [w.HWND, w.LPWSTR, ct.c_int], ct.c_int),
            (self.user, "IsWindow", [w.HWND], w.BOOL),
            (self.user, "GetSystemMetrics", [ct.c_int], ct.c_int),
            (self.user, "GetDpiForWindow", [w.HWND], w.UINT),
            (self.user, "GetTopWindow", [w.HWND], w.HWND),
            (self.user, "GetWindow", [w.HWND, w.UINT], w.HWND),
            (self.user, "IsWindowVisible", [w.HWND], w.BOOL),
            (self.user, "IsIconic", [w.HWND], w.BOOL),
            (self.user, "GetWindowLongW", [w.HWND, ct.c_int], w.LONG),
            (self.user, "GetClassNameW", [w.HWND, w.LPWSTR, ct.c_int], ct.c_int),
            (self.user, "GetWindowRect", [w.HWND, ct.POINTER(w.RECT)], w.BOOL),
            (self.user, "GetCursorPos", [ct.POINTER(w.POINT)], w.BOOL),
            (self.user, "SetThreadDpiAwarenessContext", [ct.c_void_p], ct.c_void_p),
            (self.kernel, "OpenProcess", [w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
            (self.kernel, "CloseHandle", [w.HANDLE], w.BOOL),
            (self.kernel, "QueryFullProcessImageNameW",
             [w.HANDLE, w.DWORD, w.LPWSTR, ct.POINTER(w.DWORD)], w.BOOL),
        ]
        for library, name, args, result in signatures:
            function = getattr(library, name)
            function.argtypes, function.restype = args, result
        if not self.user.SetThreadDpiAwarenessContext(-4):
            raise Unavailable("Cannot select per-monitor DPI coordinates")
        self.last_process = None

    def window_pid(self, hwnd):
        pid = w.DWORD()
        if hwnd and self.user.GetWindowThreadProcessId(hwnd, ct.byref(pid)):
            return pid.value or None

    def window_identity(self, hwnd):
        title = ct.create_unicode_buffer(256)
        exists = bool(hwnd and self.user.IsWindow(hwnd))
        if exists:
            self.user.GetWindowTextW(hwnd, title, len(title))
        return {"hwnd": hwnd or None, "pid": self.window_pid(hwnd), "title": title.value or None,
                "exists": exists}

    def foreground(self):
        hwnd = self.user.GetForegroundWindow()
        if not hwnd or self.user.IsIconic(hwnd):
            raise FocusUnavailable("Bring the Roblox Player window to the foreground", hwnd)
        pid = self.window_pid(hwnd)
        if not pid:
            raise FocusUnavailable("Cannot identify foreground window", hwnd)
        if self.last_process != (hwnd, pid):
            handle = self.kernel.OpenProcess(0x1000, False, pid)
            if not handle:
                raise FocusUnavailable("Cannot identify foreground window", hwnd)
            try:
                path = ct.create_unicode_buffer(32768)
                size = w.DWORD(len(path))
                if not self.kernel.QueryFullProcessImageNameW(handle, 0, path, ct.byref(size)):
                    raise FocusUnavailable("Cannot identify foreground executable", hwnd)
                if PureWindowsPath(path.value).name.lower() != "robloxplayerbeta.exe":
                    raise FocusUnavailable("Bring the Roblox Player window to the foreground", hwnd)
                self.last_process = (hwnd, pid)
            finally:
                self.kernel.CloseHandle(handle)

        rect, origin = w.RECT(), w.POINT()
        if not (self.user.GetClientRect(hwnd, ct.byref(rect))
                and self.user.ClientToScreen(hwnd, ct.byref(origin))):
            raise FocusUnavailable("Roblox client area disappeared", hwnd)
        if min(rect.right, rect.bottom) < 100:
            raise FocusUnavailable("Roblox client area is too small", hwnd)
        return Client(hwnd, origin.x, origin.y, rect.right, rect.bottom,
                      self.user.GetDpiForWindow(hwnd))

    def unobscured(self, client):
        other = self.user.GetTopWindow(None)
        seen = set()
        dwm = ct.windll.dwmapi
        while other and other != client.hwnd and other not in seen:
            seen.add(other)
            rect, cloaked = w.RECT(), w.DWORD()
            dwm.DwmGetWindowAttribute(w.HWND(other), 14, ct.byref(cloaked), ct.sizeof(cloaked))
            if (not cloaked.value and self.user.IsWindowVisible(other)
                    and not self.user.IsIconic(other)
                    and self.user.GetWindowRect(other, ct.byref(rect))
                    and intersects(client, (rect.left, rect.top, rect.right, rect.bottom))
                    and not self.pointer_overlay(other)):
                return False
            other = self.user.GetWindow(other, 2)
        return other == client.hwnd

    def pointer_overlay(self, hwnd):
        # The translucent, click-through diagnostics cursor is neither an application nor input UI.
        style = self.user.GetWindowLongW(hwnd, -20)
        required = 0x08080020  # NOACTIVATE | LAYERED | TRANSPARENT
        name = ct.create_unicode_buffer(128)
        return ((style & required) == required
                and self.user.GetClassNameW(hwnd, name, len(name))
                and name.value == "CodexComputerUseCursorOverlay")

    def virtual_monitor(self):
        return dict(zip(("left", "top", "width", "height"),
                        (self.user.GetSystemMetrics(metric) for metric in (76, 77, 78, 79))))

    def cursor(self, client):
        point = w.POINT()
        if self.user.GetCursorPos(ct.byref(point)):
            return client.position(point.x, point.y)


def intersects(client, rect):
    left, top, right, bottom = rect
    return (left < client.x + client.width and right > client.x
            and top < client.y + client.height and bottom > client.y)


class Capture:
    def __init__(self, windows=None, screen=None, freeze_seconds=3):
        self.virtual_monitor = windows is None
        self.windows = windows if windows is not None else Windows()
        self.screen = screen if screen is not None else MSS()
        self.freeze_seconds = freeze_seconds
        self.last_signature = None
        self.changed = 0

    def close(self):
        self.screen.close()

    def grab(self):
        client = self.windows.foreground()
        monitor = self.windows.virtual_monitor() if self.virtual_monitor else self.screen.monitors[0]
        if (client.x < monitor["left"] or client.y < monitor["top"]
                or client.x + client.width > monitor["left"] + monitor["width"]
                or client.y + client.height > monitor["top"] + monitor["height"]):
            raise Unavailable("Roblox client area must be fully on screen")
        if not self.windows.unobscured(client):
            raise Unavailable("Another window overlaps Roblox")
        raw = self.screen.grab(dict(left=client.x, top=client.y,
                                    width=client.width, height=client.height))
        current = self.windows.foreground()
        if current != client:
            raise FocusUnavailable("Roblox focus or bounds changed while capturing", current.hwnd)
        if not self.windows.unobscured(client):
            raise Unavailable("Roblox visibility changed while capturing")
        frame = cv2.cvtColor(np.asarray(raw), cv2.COLOR_BGRA2BGR)
        now = time.monotonic()
        signature = (client, hashlib.blake2s(frame[::8, ::8].tobytes()).digest())
        if self.last_signature != signature:
            self.last_signature, self.changed = signature, now
        if now - self.changed >= self.freeze_seconds:
            raise Unavailable("Roblox frame is unchanged or frozen")
        return frame, client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--redact-chat", action="store_true")
    args = parser.parse_args()
    if min(args.interval, args.seconds) <= 0:
        parser.error("interval and seconds must be positive")
    target = ROOT / "diagnostics" / time.strftime("capture-%Y%m%d-%H%M%S")
    target.mkdir(parents=True, exist_ok=True)
    from .recording import redact
    capture = Capture()
    start = time.monotonic()
    previous = None
    saved = 0
    try:
        with (target / "capture.jsonl").open("w", encoding="utf-8") as log:
            while time.monotonic() - start < args.seconds and not stop_pressed():
                try:
                    frame, client = capture.grab()
                    name = f"{time.time_ns()}.png"
                    save_image(target / name, redact(frame) if args.redact_chat else frame)
                    log.write(json.dumps({"image": name, "client": asdict(client)}) + "\n")
                    saved += 1
                    if not args.watch:
                        break
                except (Unavailable, OSError) as error:
                    if str(error) != previous:
                        print(error)
                        log.write(json.dumps({"error": str(error), "timestamp": time.time()}) + "\n")
                        previous = str(error)
                log.flush()
                time.sleep(args.interval)
    finally:
        capture.close()
    print(f"Saved {saved} Roblox frame(s) to {target}")
    return 0 if saved else 1


if __name__ == "__main__":
    raise SystemExit(main())
