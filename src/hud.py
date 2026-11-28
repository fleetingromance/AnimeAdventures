"""Fast HUD glyph matching for the recorded game HUD font."""
from collections import defaultdict

import cv2
import numpy as np

from .images import ROOT, crop, read_image

GOLD = (.45, .818, .564, .851)
WAVE_DIGITS = (.316, .067, .368, .112)
HEALTH_BAR = (.551, .053, .714, .069)
HEALTH_CAP = (.713, .048, .744, .076)
ASSETS = ROOT/"references"/"live-hud"


def components(mask, min_height, min_area):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    items = []
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if h >= min_height and area >= min_area and w >= 3:
            shape = (labels[y:y+h, x:x+w] == index).astype(np.uint8)
            items.append((int(x), int(y), int(w), int(h), shape))
    return sorted(items, key=lambda item: item[0])


def glyph(mask):
    return cv2.resize(mask.astype(np.float32), (18, 24), interpolation=cv2.INTER_AREA) >= .5


class MatchHUD:
    def __init__(self):
        self.atlas = defaultdict(list)
        for file in sorted(ASSETS.glob("*.png")):
            kind, _, label = file.stem.partition("-")
            if kind in {"gold", "wave"} and (label.isdigit() or label == "Y"):
                self.atlas[kind].append((label, glyph(read_image(file)[:, :, 0] > 127)))

    def read_glyph(self, shape, kind):
        sample = glyph(shape)
        scores = sorted(((np.count_nonzero(sample & template) /
                          max(1, np.count_nonzero(sample | template)), char)
                         for char, template in self.atlas[kind]), reverse=True)
        if scores and scores[0][0] >= .72 and (len(scores) == 1 or scores[0][0]-scores[1][0] >= .065):
            return scores[0][1]

    def currency(self, frame):
        patch = crop(frame, GOLD)
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (14, 120, 155), (42, 255, 255))
        s = frame.shape[0]/1080
        parts = components(mask, max(5, round(11*s)), max(18, round(55*s*s)))
        for j, (x, y, width, height, shape) in enumerate(parts):
            if not 12*s <= height <= 20*s or self.read_glyph(shape, "gold") != "Y":
                continue
            right, chars = x, []
            for x1, y1, w, h, digit in reversed(parts[:j]):
                if right-(x1+w) > 9*s or not 20*s <= h <= 30*s or abs(y1+h-y-height) > 4*s:
                    break
                label = self.read_glyph(digit, "gold")
                if label is None or not label.isdigit():
                    return None
                chars.append(label)
                right = x1
            if chars:
                return int("".join(reversed(chars)))

    def wave(self, frame):
        # Confirm the dedicated HP bar geometry. The old recording mask obscures the W in Wave.
        bar = cv2.cvtColor(crop(frame, HEALTH_BAR), cv2.COLOR_BGR2HSV)
        cap = cv2.cvtColor(crop(frame, HEALTH_CAP), cv2.COLOR_BGR2HSV)
        green = cv2.inRange(bar, (36, 135, 105), (91, 255, 255))
        if (green != 0).mean() < .19 or (cv2.inRange(cap, (36, 135, 105), (91, 255, 255)) != 0).mean() < .09:
            return None
        patch = crop(frame, WAVE_DIGITS)
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 190), (179, 90, 255))
        red = (cv2.inRange(hsv, (0, 60, 150), (13, 255, 255))
               | cv2.inRange(hsv, (170, 60, 150), (179, 255, 255)))
        s = frame.shape[0]/1080
        parts = components(white | red, max(8, round(19*s)), max(26, round(86*s*s)))
        value, right = [], 0
        for x, y, width, height, shape in parts:
            if x-right > (8 if value else 13)*s or not 21*s <= height <= 41*s:
                break
            label = self.read_glyph(shape, "wave")
            if label is None:
                return None
            right = x+width
            value.append(label)
        if value:
            return int("".join(value))

