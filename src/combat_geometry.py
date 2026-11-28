"""Evidence for stationary views and conservative attack-path eligibility."""

from functools import lru_cache
import json

import cv2
import numpy as np

from .images import ROOT, read_image
from .perception import scaled
from .registration import project, scene_mask


def static_landmarks(reference, current, *, match_transition=False):
    first, second = scaled(reference), scaled(current)
    before, after = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (first, second)]
    if match_transition:
        mask = scene_mask(first)
        # The vote, centered avatar, enemy counter and wave banner can obscure terrain.
        h, w = mask.shape
        for x1, y1, x2, y2 in ((.39, .045, .60, .31), (.44, .34, .56, .70),
                               (.79, .20, 1., .38), (0., .73, 1., 1.)):
            mask[round(y1*h):round(y2*h), round(x1*w):round(x2*w)] = 0
        for frame in (first, second):
            arrows = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (76, 100, 185), (106, 255, 255))
            mask[(arrows != 0) | np.all(frame == 0, axis=2)] = 0
        # Keep the entire landmark patch outside masked pixels in both frames.
        mask = cv2.erode(mask, np.ones((29, 29), np.uint8))
        features = cv2.goodFeaturesToTrack(before, 110, .010, 22, mask=mask)
    else:
        mask = np.zeros_like(before)
        mask[83:370, 295:896] = 255
        mask[289:407, 110:440] = 255
        mask[153:359, 442:517] = 0  # avatar and nametag
        mask[cv2.dilate((before == 0).astype(np.uint8), np.ones((29, 29), np.uint8)) != 0] = 0
        features = cv2.goodFeaturesToTrack(before, 95, .012, 24, mask=mask)
    matches = []
    for x, y in np.rint(features[:, 0]).astype(int) if features is not None else ():
        patch = before[y-12:y+13, x-12:x+13]
        search = after[y-23:y+24, x-23:x+24]
        _, score, _, (u, v) = cv2.minMaxLoc(cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED))
        if score >= .87:
            matches.append((x, y, u-11, v-11))
    stationary = [match for match in matches if max(abs(match[2]), abs(match[3])) <= 2]
    spread = np.ptp(np.asarray(stationary)[:, :2], axis=0) if stationary else (0, 0)
    verified = (len(stationary) >= 8 and len(stationary) >= .8*len(matches)
                and spread[0] >= 240 and spread[1] >= 45)
    return {"verified": bool(verified), "matches": len(matches), "stationary": len(stationary),
            "spread_px_at_960": list(map(int, spread))}


@lru_cache(maxsize=2)
def archived_coverage(camera_profile="angled"):
    if camera_profile not in {"angled", "overhead"}:
        raise ValueError("Unknown coverage profile")
    path = ROOT/"profiles"/f"planet-greenie-{camera_profile}-coverage.json"
    if not path.is_file():
        return None
    profile = json.loads(path.read_text(encoding="utf-8"))
    source = ROOT/profile["reference"]
    if not source.is_file():
        return None
    pairs = np.asarray(profile["pairs"], dtype=np.float32)
    if profile.get("model") == "affine":
        design = np.c_[pairs[:, 0], np.ones(len(pairs))]
        fit, _, rank, _ = np.linalg.lstsq(design, pairs[:, 1], rcond=None)
        matrix = np.vstack((fit.T, [0., 0., 1.])) if rank == 3 else None
    else:
        matrix, _ = cv2.findHomography(pairs[:, 0], pairs[:, 1], method=0)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    reference = read_image(source)
    hull = cv2.convexHull(np.ascontiguousarray(pairs[:, 0]))
    return reference, matrix, hull, profile["uncertainty_map_px"]


def coverage_distance(point, path, projection, *, support_margin=4):
    """Nearest route-centerline distance in 256-square minimap pixels."""
    if projection is None or path is None or len(path) < 2:
        return None
    matrix, hull = projection[:2]
    if cv2.pointPolygonTest(hull, tuple(map(float, point)), True) < support_margin:
        return None
    position = project(matrix, [point])[0]
    if not np.isfinite(position).all():
        return None
    route = np.asarray(path, dtype=float)
    starts, segments = route[:-1], np.diff(route, axis=0)
    length_squared = np.maximum(np.sum(segments*segments, axis=1), 1e-9)
    along = np.clip(np.sum((position-starts)*segments, axis=1)/length_squared, 0, 1)
    return float(np.min(np.linalg.norm(position-starts-along[:, None]*segments, axis=1)))


def preview_range_ellipse(frame, point, *, overhead):
    """Measure the solid native range rim, ignoring the dashed outer guide."""
    h, w = frame.shape[:2]
    scale = h/1080
    x, y = point
    max_radius = 620 if overhead else 394
    bound = round((max_radius+8)*scale)
    left, top, right, bottom = max(0, x-bound), max(0, y-bound), min(w, x+bound+1), min(h, y+bound+1)
    hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (83, 115, 155), (111, 255, 255))
    angles = np.linspace(0, 2*np.pi, 96, endpoint=False)
    radii = np.arange(64, max_radius+1, 2, dtype=np.float32)[:, None]*scale
    u = (x-left+radii*np.cos(angles)).astype(np.float32)
    vertical = radii*np.sin(angles)
    ratios = (.82, .90, .96, 1., 1.06) if overhead else (.36, .44, .52, .60, .70, .80, .90, 1.)
    best = None
    for ratio in ratios:
        v = (y-top+ratio*vertical).astype(np.float32)
        hits = cv2.remap(mask, u, v, cv2.INTER_NEAREST)
        band = cv2.dilate(hits, np.ones((5, 1), np.uint8)) > 0
        counts = band.sum(axis=1)
        for index in np.flatnonzero(counts >= 32):
            around = band[index]
            radius = float(radii[index, 0])
            arc = (np.tile(around, 2).astype(np.uint8)+48).tobytes()
            run = max(map(len, arc.split(b"0")))
            # The visibly dashed guide helps identify an occluded solid rim,
            # but the guide's radius itself never counts toward road reach.
            start = max(index+1, round((1.22*radius/scale-64)/2))
            stop = min(len(counts), round((1.35*radius/scale-64)/2)+1)
            paired = int(counts[start:stop].max(initial=0)) >= 30
            quadrant_hits = around.reshape(4, -1).sum(axis=1)
            sectors = np.count_nonzero(quadrant_hits >= 7)
            if sectors < 2 or run < 17 or (not paired and (run < 32 or counts[index] < 55 or sectors < 3)):
                continue
            score = paired, int(counts[index])+min(run, 96)//2, int(quadrant_hits.min()), -radius
            if best is None or score > best[0]:
                best = score, (radius, radius*ratio)
    return best[1] if best is not None else None


def reference_screen_range(fit, radius_map_px):
    """Convert a map-pixel radius using the reference fit's local derivative."""
    midpoint_map = np.array([.45, .50])*255
    local_map = np.array([midpoint_map, midpoint_map+[1., 0.]])
    screen = fit.project(local_map)*fit.viewport
    return float(np.linalg.norm(screen[1]-screen[0])*1080/fit.viewport[1]*radius_map_px)
