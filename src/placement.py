"""Diagnostics for a manually initiated placement, with no input side effects."""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .images import normalized


@dataclass
class Preview:
    indication: str
    bbox: tuple
    red_pixels: int
    cyan_pixels: int
    minimum_pixels: int = 0
    cyan_arc_sectors: int = 0
    red_arc_sectors: int = 0
    cyan_run: int = 0
    red_run: int = 0
    overhead_cyan: int = 0
    overhead_red: int = 0


def contextual_validity(preview, place, red_place):
    # The normal Place artwork can be present over restricted terrain. It
    # confirms placement mode, while the arc determines validity.
    if (max(place, red_place) >= .65 and preview.cyan_run >= 5
            and preview.red_run <= 3 and preview.cyan_run-preview.red_run >= 2):
        return "valid", "coherent-cyan-ground-arc"
    if red_place >= .65 and red_place-place >= .15:
        # The tooltip background can inherit nearby effects. Require stronger
        # arc evidence when it disagrees with the Place variant.
        if preview.cyan_arc_sectors >= 5 and preview.cyan_arc_sectors-preview.red_arc_sectors >= 2:
            return "valid", "cyan-ground-arc-overrides-tinted-place"
        return "invalid", "red-place-control"
    if preview.red_arc_sectors >= 5 and preview.cyan_arc_sectors <= 2:
        return "invalid", "red-ground-arc"
    if place >= .65 and place-red_place >= .15 and preview.cyan_arc_sectors >= 4:
        return "valid", "normal-place-with-cyan-arc"
    return "unknown", "context-or-arc-inconclusive"


@lru_cache(maxsize=8)
def ellipse_offsets(radius):
    angle = np.arange(72)*np.pi/36
    sizes = np.arange(13, radius-4, 2)
    rings = np.tile(sizes, 3)[:, None] + np.array([-5, 0, 5])[None, :]
    return (rings[..., None]*np.cos(angle),
            np.repeat((-4, -1, 2), len(sizes))[:, None, None]+rings[..., None]*.53*np.sin(angle))


def ellipse_support(mask, center, radius):
    """Count neighboring sectors of a thin, cursor-centered ground ellipse."""
    dx, dy = ellipse_offsets(radius)
    x, y = (np.rint(delta+offset).astype(int) for delta, offset in zip((dx, dy), center))
    inside = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    samples = np.zeros(x.shape, bool)
    samples[inside] = mask[y[inside], x[inside]]
    hits = samples[:, 1] & ~(samples[:, 0] & samples[:, 2])
    sectors = hits.reshape(-1, 12, 6).sum(axis=2) >= 3
    adjacent = (sectors & np.roll(sectors, 1, axis=1)).any(axis=1)
    return int(sectors[adjacent].sum(axis=1).max(initial=0))


@lru_cache(maxsize=8)
def flexible_ellipse_offsets(radius):
    x, y, size, aspect = np.array([(x, y, r, aspect) for x in (-3, 0, 3) for y in (-6, -2, 2, 6)
                                  for r in range(11, radius-3, 2) for aspect in (.40, .53, .66)]).T
    angle = np.arange(72)*np.pi/36
    rings = (size[:, None]+np.array([-4, 0, 4]))[:, :, None]
    return (np.rint(x[:, None, None]+rings*np.cos(angle)).astype(np.int16),
            np.rint(y[:, None, None]+rings*aspect[:, None, None]*np.sin(angle)).astype(np.int16))


def coherent_ellipse_support(mask, center, radius):
    if radius < 16:
        return 0
    dx, dy = flexible_ellipse_offsets(radius)
    x, y = dx+center[0], dy+center[1]
    inside = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    samples = mask[np.clip(y, 0, mask.shape[0]-1), np.clip(x, 0, mask.shape[1]-1)] & inside
    hits = samples[:, 1] & ~(samples[:, 0] & samples[:, 2])
    sectors = hits.reshape(-1, 12, 6).sum(axis=2) >= 3
    run = sectors.copy()
    length = 0
    while run.any() and length < 12:
        length += 1
        run &= np.roll(sectors, length, axis=1)
    return length


@lru_cache(maxsize=1)
def overhead_ring_offsets():
    x, y, radius, aspect = np.array([(x, y, r, a) for x in (-2, 0, 2) for y in (-3, 0, 3)
                                     for r in range(9, 21) for a in (.84, .97, 1.10)]).T
    angles = np.arange(72)*np.pi/36
    radii = (radius[:, None]+np.array([-3, 0, 3]))[:, :, None]
    return (np.rint(x[:, None, None]+radii*np.cos(angles)).astype(np.int16),
            np.rint(y[:, None, None]+radii*aspect[:, None, None]*np.sin(angles)).astype(np.int16))


def overhead_ring_support(mask, center):
    dx, dy = overhead_ring_offsets()
    x, y = dx+center[0], dy+center[1]
    inside = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
    samples = mask[np.clip(y, 0, mask.shape[0]-1), np.clip(x, 0, mask.shape[1]-1)] & inside
    hits = samples[:, 1] & ~(samples[:, 0] & samples[:, 2])
    sectors = hits.reshape(-1, 12, 6).sum(axis=2) >= 3
    distributed = sectors.reshape(-1, 4, 3).any(axis=2).sum(axis=1) >= 3
    return int(sectors[distributed].sum(axis=1).max(initial=0))


def preview_delta(before, during, point, radius=36, *, ring=False, inspect_arc=False, overhead=False):
    """Measure newly visible color around a known cursor in two registered frames."""
    if before.shape != during.shape or radius < 3:
        raise ValueError("Matching screenshots and a positive cursor radius are required")
    height, width = during.shape[:2]
    x, y = round(point[0] * width), round(point[1] * height)
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Cursor lies outside the client")
    left, top, right, bottom = max(0, x-radius), max(0, y-radius), min(width, x+radius+1), min(height, y+radius+1)
    initial = before[top:bottom, left:right]
    current = during[top:bottom, left:right]
    difference = cv2.absdiff(initial, current).max(axis=2) >= 22
    region = cv2.cvtColor(current, cv2.COLOR_BGR2HSV)
    rows, columns = np.ogrid[top:bottom, left:right]
    nearby = ((rows-y)**2+(columns-x)**2 <= radius**2) & difference
    red = cv2.inRange(region, (0, 150, 130), (10, 255, 255)) | cv2.inRange(
        region, (173, 150, 130), (179, 255, 255))
    cyan = cv2.inRange(region, (78, 150, 130), (103, 255, 255))
    if ring:
        # A ground circle appears as an ellipse. Ignore its center, distant terrain,
        # and the help text below and to the right of the pointer.
        distance = ((columns-x)/radius)**2 + ((rows-y)/(radius*.63))**2
        nearby &= (distance >= .14) & (distance <= 1) & (rows-y <= radius*.40)
        red = (cv2.inRange(region, (0, 55, 160), (12, 238, 255))
               | cv2.inRange(region, (170, 55, 160), (179, 238, 255)))
        cyan = cv2.inRange(region, (78, 92, 190), (102, 255, 255))
    red_count, cyan_count = int(np.count_nonzero(red & nearby)), int(np.count_nonzero(cyan & nearby))
    minimum = max(12, round(radius**2*(.015 if ring else .056)))
    indication = "unknown"
    if red_count >= minimum and red_count >= cyan_count*2:
        indication = "red"
    elif cyan_count >= minimum and cyan_count >= red_count*2:
        indication = "cyan"
    center = (x-left, y-top)
    overhead_cyan = overhead_red = 0
    if overhead:
        cyan_ring = cv2.inRange(region, (78, 92, 165), (110, 255, 255))
        red_ring = cv2.inRange(region, (0, 75, 165), (13, 255, 255)) | cv2.inRange(
            region, (168, 75, 165), (179, 255, 255))
        overhead_cyan = overhead_ring_support((cyan_ring != 0) & difference, center)
        overhead_red = overhead_ring_support((red_ring != 0) & difference, center)
        if (overhead_cyan >= 5 and overhead_cyan-overhead_red >= 2) or (overhead_red >= 5 and overhead_cyan <= 2):
            inspect_arc = False
    cyan_arc = ellipse_support((cyan != 0) & difference, center, radius) if inspect_arc and cyan_count >= minimum else 0
    red_arc = ellipse_support((red != 0) & difference, center, radius) if inspect_arc and red_count >= minimum else 0
    cyan_run = red_run = 0
    if inspect_arc and cyan_count >= minimum and (cyan_arc < 5 or cyan_arc-red_arc < 2):
        cyan_run = coherent_ellipse_support((cyan != 0) & difference, center, radius)
        if cyan_run >= 5:
            red_run = coherent_ellipse_support((red != 0) & difference, center, radius)
    return Preview(indication, normalized((left, top, right, bottom), during.shape), red_count, cyan_count,
                   minimum, cyan_arc, red_arc, cyan_run, red_run, overhead_cyan, overhead_red)


def placement_evidence(before, after, expected_cost):
    """Return independent observations. Currency or a minimap blob alone is ambiguous."""
    changes = []
    if (expected_cost > 0 and before.get("currency") is not None and after.get("currency") is not None
            and before["currency"]-after["currency"] == expected_cost):
        changes.append("currency decreased by the expected cost")
    for key, label in (("placement_count", "observed placement count increased"),
                       ("unit_markers", "cyan marker count increased")):
        if key in before and key in after and after[key] == before[key]+1:
            changes.append(label)
    if not before.get("upgrade_visible") and after.get("upgrade_visible"):
        changes.append("upgrade menu appeared")
    return tuple(changes)
