from types import SimpleNamespace

import numpy as np
import pytest

from src.capture import Capture, Client, Unavailable, intersects
from src.images import normalized, pixels


class Screen:
    monitors = [{"left": -1000, "top": 0, "width": 2200, "height": 900}]

    def grab(self, rect):
        self.rect = rect
        return np.zeros((rect["height"], rect["width"], 4), np.uint8)


def test_physical_client_bounds_and_dpi():
    client = Client(1, -800, 40, 650, 480, 144)
    screen = Screen()
    windows = SimpleNamespace(foreground=lambda: client, unobscured=lambda _: True)
    frame, actual = Capture(windows, screen).grab()
    assert actual == client and frame.shape == (480, 650, 3)
    assert screen.rect == dict(left=-800, top=40, width=650, height=480)
    assert client.position(-475, 280) == (.5, .5)
    assert client.position(-801, 280) is None
    assert not intersects(client, (-150, 40, 0, 300))


def test_focus_change_and_freeze_fail_closed():
    a = Client(1, 40, 40, 320, 240, 96)
    b = Client(1, 41, 40, 320, 240, 96)
    states = iter((a, b))
    windows = SimpleNamespace(foreground=lambda: next(states), unobscured=lambda _: True)
    with pytest.raises(Unavailable, match="changed"):
        Capture(windows, Screen()).grab()
    windows.foreground = lambda: a
    with pytest.raises(Unavailable, match="frozen"):
        Capture(windows, Screen(), freeze_seconds=0).grab()
    windows.unobscured = lambda _: False
    with pytest.raises(Unavailable, match="overlaps"):
        Capture(windows, Screen()).grab()


def test_normalized_box_round_trip_and_resize():
    box = normalized((40, 100, 200, 400), (500, 400))
    assert pixels(box, (1000, 800)) == (80, 200, 400, 800)
