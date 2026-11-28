"""Bounded Stage 1.5 planning, scoring and preview verification."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .placement import placement_evidence
from .planning import candidates
from .registration import compose_minimap, project, register_ground, road_mask, select_ground_registration


@dataclass
class Plan:
    point: tuple
    strategy: str
    coverage: float
    corrections: list
    registration_failure: str | None = None


def ground_image(frame):
    road = road_mask(frame)
    # Blue floor is only a proposal filter. Cliff tops can share its color,
    # so the in-game preview decides validity.
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    floor = cv2.inRange(hsv, (100, 155, 55), (126, 255, 193))
    floor = cv2.erode(floor, np.ones((5, 5), np.uint8))
    h, w = road.shape
    guard = np.zeros_like(road)
    guard[round(.30*h):round(.79*h), round(.22*w):round(.78*w)] = 255
    guard[round(.37*h):round(.73*h), round(.463*w):round(.544*w)] = 0
    buffer = cv2.dilate(road, np.ones((9, 9), np.uint8))
    return road, floor & guard & cv2.bitwise_not(buffer)


def direct_bends(road):
    """Propose visible path-edge junctions using only the current screenshot."""
    if cv2.countNonZero(road) == 0:
        return np.empty((0, 2))
    scale = road.shape[0]/1080
    smooth = cv2.GaussianBlur(road, (0, 0), max(1., 2*scale))
    bends = cv2.goodFeaturesToTrack(smooth, 48, .07, max(12., 35*scale), blockSize=11)
    return bends.reshape(-1, 2) if bends is not None else np.empty((0, 2))


def framing_quality(frame):
    road, terrain = ground_image(frame)
    y, x = np.where(road[::3, ::3] > 0)
    h, w = road.shape
    if len(x) < 25:
        return {"score": 0., "road_cells": 0, "ground_fraction": 0., "bend_proposals": 0}
    cells = len(set(zip(x*18//w, y*15//h)))
    hull = cv2.convexHull(np.float32(np.column_stack((x*3, y*3))))
    spread = cv2.contourArea(hull)/(w*h)
    ground = float(np.count_nonzero(terrain)/(w*h))
    bends = len(direct_bends(road))
    score = 2.7*spread + min(cells, 15)*.025 + min(bends, 14)*.009 + .3*ground
    return {"score": score, "road_cells": cells, "ground_fraction": ground, "bend_proposals": bends}


def improve_framing(observer, turn, *, minimum_gain=.035):
    """Bounded pitch exploration. Abort via observer/turn, never yaw or move avatar."""
    best = observer()
    for step in (42, -42):
        turn(step)
        proposal = observer()
        if proposal["score"] >= best["score"]+minimum_gain:
            return proposal
        turn(-step)
        restored = observer()
        # Relative controls can be lossy. Avoid accumulating unmeasured drift.
        if abs(restored["score"]-best["score"]) > minimum_gain:
            return restored
        best = restored
    return best


def local_samples(center, step, limit=13):
    x, y = map(round, center)
    points = [(x, y)]
    for radius in (1, 2):
        for direction in range(8):
            angle = direction*math.pi/4
            points.append((x+round(step*radius*math.cos(angle)), y+round(step*radius*math.sin(angle))))
    return points[:limit]


def _available(point, floor):
    x, y = point
    return 0 <= x < floor.shape[1] and 0 <= y < floor.shape[0] and bool(floor[y, x])


def _corrections(center, floor, evaluate, coverage, allowed):
    approved = []
    for point in local_samples(center, max(6, round(14*floor.shape[0]/1080))):
        if _available(point, floor) and allowed(point) and evaluate(point) >= .78*coverage:
            approved.append(point)
    return approved


def _coverage(path, point, radius):
    distance = np.linalg.norm(path-point, axis=1)
    return float(np.sum(distance <= radius))


def placement_plan(frame, reference, calibration, geometry, radius=25, units=(), *,
                   occupied=(), avoid_hud=False, rejected=(), registration=None, restricted=None):
    road, floor = ground_image(frame)
    h, w = road.shape
    if avoid_hud:
        floor[:round(.54*h), :round(.31*w)] = 0
        floor[round(.74*h):] = 0
    if restricted is not None:
        floor[restricted != 0] = 0
    for point in occupied:
        cv2.circle(floor, tuple(map(int, point)), max(1, round(55*h/1080)), 0, -1)
    for point in rejected:
        cv2.circle(floor, tuple(map(int, point)), max(1, round(115*h/1080)), 0, -1)
    if registration is None:
        route = calibration.project(geometry.corners)*calibration.viewport
        matches = register_ground(reference, frame, route)
        registration = select_ground_registration(matches, frame.shape)
    failure = registration.reason
    if registration.accepted:
        matrix = np.diag([w, h, 1.]) @ compose_minimap(calibration, registration, frame.shape)
        try:
            reverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            reverse = None
        if reverse is not None:
            hull = cv2.convexHull(registration.current_points.astype(np.float32))
            margin = max(4., 7*h/1080)
            def supported(point):
                return cv2.pointPolygonTest(hull, tuple(map(float, point)), True) >= margin
            path = np.asarray(geometry.path)
            def score(point):
                return _coverage(path, project(reverse, [point])[0]*255, radius)
            for item in candidates(geometry.path, radius, units=units, limit=90):
                proposal = project(matrix, [np.asarray(item.position)/255])[0]
                if not np.isfinite(proposal).all() or not supported(proposal):
                    continue
                position = tuple(map(round, proposal))
                coverage = score(position)
                search = _corrections(position, floor, score, coverage, supported)
                if search:
                    return Plan(position, "registered-minimap", coverage, search)
        failure = "no candidate with safe ground support and nearby terrain"
    fallback = direct_plan(road, floor, restricted=restricted is not None)
    if fallback:
        fallback.registration_failure = failure
    return fallback


def direct_plan(road, floor, *, restricted=False):
    h, w = road.shape
    y, x = np.where(road[::5, ::5])
    path = np.column_stack((x*5, y*5))
    if len(path) < 30:
        return None
    reach = 115*h/1080
    score = lambda point: _coverage(path, point, reach)
    proposals = []
    step, limit = (45, 17) if restricted else (30, 9)
    for bend in direct_bends(road):
        for point in local_samples(bend, round(step*h/1080), limit=limit)[1:]:
            if _available(point, floor):
                proposals.append((score(point), point))
    coverage, best = max(proposals, default=(0, None))
    if restricted and coverage < 12:
        # The occupied footprints can eliminate every bend offset while leaving
        # a usable strip of floor nearby. Score the same clearance-filtered floor.
        stride = max(6, round(16*h/1080))
        y, x = np.where(floor[::stride, ::stride])
        coverage, best = max(((score((int(px), int(py))), (int(px), int(py)))
                              for px, py in zip(x*stride, y*stride)), default=(0, None))
        if coverage < 12:
            reach *= 1.25
            coverage, best = max(((score((int(px), int(py))), (int(px), int(py)))
                                  for px, py in zip(x*stride, y*stride)), default=(0, None))
    if coverage < (6 if restricted else 12):
        return None
    return Plan(best, "screen-road-bend", coverage,
                _corrections(best, floor, score, coverage, lambda _: True))


def choose_preview(plan, inspect):
    """Reject ambiguous previews. Both consecutive readings must agree before one click."""
    attempts = []
    for point in plan.corrections:
        reading = inspect(point)
        attempts.append((point, reading))
        if reading == "valid":
            reading = inspect(point)
            attempts.append((point, reading))
            if reading == "valid":
                return point, attempts
    return None, attempts


def verify_placement(before, after, cost):
    evidence = placement_evidence(before, after, cost)
    unit_cue = after.get("upgrade_visible") and not before.get("upgrade_visible")
    count_cue = (before.get("placement_count") is not None and after.get("placement_count") is not None
                 and after["placement_count"] == before["placement_count"]+1)
    return bool(len(evidence) >= 2 and (unit_cue or count_cue)), evidence

