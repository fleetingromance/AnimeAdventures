"""Offline ground-plane registration. Pixel-space transforms map reference to current."""
from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np


METHODS = ("sift", "akaze", "orb")


@dataclass
class Registration:
    matrix: np.ndarray | None = None
    matches: int = 0
    inliers: int = 0
    inlier_rmse_px: float | None = None
    support: float = 0.
    road_agreement: float | None = None
    correspondence: str = "keypoints"
    reason: str | None = None
    reference_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.float32))
    current_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.float32))

    @property
    def accepted(self):
        return self.matrix is not None and self.reason is None


def project(matrix, points):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    homogeneous = np.c_[points, np.ones(len(points))] @ np.asarray(matrix).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return homogeneous[:, :2]/homogeneous[:, 2:]


def compose_minimap(fit, registration, current_shape):
    """Return the minimap-unit to current-normalized homography, like Calibration.matrix."""
    if not registration.accepted:
        raise ValueError(registration.reason or "Registration unavailable")
    h, w = current_shape[:2]
    scale_a = np.diag([*fit.viewport, 1.])
    normalize_b = np.diag([1./w, 1./h, 1.])
    return normalize_b @ registration.matrix @ scale_a @ np.asarray(fit.matrix)


def _rect(mask, box, value):
    h, w = mask.shape
    x1, y1, x2, y2 = (round(coord*size) for coord, size in zip(box, (w, h, w, h)))
    mask[y1:y2, x1:x2] = value


def scene_mask(image):
    """Exclude the captured HUD, center-follow camera avatar and common popups."""
    mask = np.zeros(image.shape[:2], np.uint8)
    _rect(mask, (.09, .22, .91, .82), 255)
    for box in ((.461, .325, .545, .75), (.405, .19, .59, .294), (.795, .21, 1., .36),
                (.438, .745, .565, .84)):
        _rect(mask, box, 0)
    return mask


def _kernel(shape, pixels):
    size = max(1, round(pixels*shape[0]/1080)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def road_mask(image):
    """Planet Greenie road-color prior. Small islands and thin fences are discarded."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    road = cv2.inRange(hsv, (82, 3, 42), (179, 138, 187))
    allowed = np.zeros(road.shape, np.uint8)
    _rect(allowed, (.22, .245, .80, .83), 255)
    _rect(allowed, (.438, .745, .565, .84), 0)
    road = cv2.morphologyEx(road & allowed, cv2.MORPH_OPEN, _kernel(road.shape, 7))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(road)
    minimum_area = image.shape[0]*image.shape[1]*.00065
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= minimum_area
    return keep[labels].astype(np.uint8)*255


def _ground_features(image, road):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    vivid = (cv2.inRange(hsv, (0, 145, 150), (24, 255, 255))
             | cv2.inRange(hsv, (76, 138, 187), (104, 255, 255))
             | cv2.inRange(hsv, (158, 145, 160), (179, 255, 255)))
    bright = cv2.inRange(hsv, (0, 0, 207), (179, 255, 255))
    dynamic = cv2.dilate(vivid | bright, _kernel(road.shape, 11))
    near_road = cv2.dilate(road, _kernel(road.shape, 43))
    return near_road & scene_mask(image) & cv2.bitwise_not(dynamic)


def _mutual_matches(first, second, norm):
    matcher = cv2.BFMatcher(norm)
    directions = []
    for a, b in ((first, second), (second, first)):
        pairs = matcher.knnMatch(a, b, k=2)
        directions.append({pair[0].queryIdx: pair[0].trainIdx for pair in pairs
                           if len(pair) == 2 and pair[0].distance < .78*pair[1].distance})
    forward, backward = directions
    return [(a, b) for a, b in forward.items() if backward.get(b) == a]


def _features(image, mask, method):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if method == "sift":
        detector = cv2.SIFT_create(nfeatures=2600, contrastThreshold=.015)
        norm = cv2.NORM_L2
    elif method == "akaze":
        if not hasattr(cv2, "AKAZE_create"):
            raise NotImplementedError("AKAZE is unavailable in the installed OpenCV build")
        detector = cv2.AKAZE_create(threshold=.00045)
        norm = cv2.NORM_HAMMING
    elif method == "orb":
        detector = cv2.ORB_create(nfeatures=3200, fastThreshold=9)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError(f"Unsupported feature method: {method}")
    points, descriptions = detector.detectAndCompute(gray, mask)
    return np.asarray([p.pt for p in points], np.float32).reshape(-1, 2), descriptions, norm


def _estimate(source, target, shape_a, shape_b, *, minimum=10, threshold_px=3.0):
    result = Registration(matches=len(source))
    if len(source) < 4:
        result.reason = "too few correspondences"
        return result
    h, w = shape_b[:2]
    matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, threshold_px*h/1080,
                                      maxIters=3500, confidence=.997)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        result.reason = "no finite homography"
        return result
    valid = mask.ravel() != 0
    a, b = source[valid], target[valid]
    result.matrix, result.inliers = matrix, len(a)
    result.reference_points, result.current_points = a, b
    result.inlier_rmse_px = float(np.sqrt(np.mean(np.sum((project(matrix, a)-b)**2, axis=1))))
    result.support = min(float(cv2.contourArea(cv2.convexHull(points)))/(shape[0]*shape[1])
                         for points, shape in ((a, shape_a), (b, shape_b)))
    normalized = np.diag([1/w, 1/h, 1.]) @ matrix @ np.diag([shape_a[1], shape_a[0], 1.])
    hull = cv2.convexHull(a.astype(np.float32)).reshape(-1, 2)
    denominator = np.c_[hull, np.ones(len(hull))] @ matrix[2]
    if len(a) < minimum or len(a)/len(source) < .42:
        result.reason = "insufficient inlier support"
    elif result.support < .012:
        result.reason = "inliers cover too little two-dimensional ground"
    elif (np.linalg.cond(normalized) > 130 or np.min(denominator)*np.max(denominator) <= 0
          or np.sign(cv2.contourArea(hull, oriented=True)) !=
          np.sign(cv2.contourArea(project(matrix, hull).astype(np.float32), oriented=True))):
        result.reason = "unstable or reflected homography"
    return result


def _road_gate(result, a, b):
    if not result.accepted:
        return
    h, w = b.shape
    warped = cv2.warpPerspective(a, result.matrix, (w, h), flags=cv2.INTER_NEAREST)
    # Score both directions in common visible space. Tolerance allows small edge
    # variation, and only the already selected ground region contributes.
    visible = np.zeros(a.shape, np.uint8)
    _rect(visible, (.24, .29, .78, .79), 255)
    shared = cv2.warpPerspective(visible, result.matrix, (w, h), flags=cv2.INTER_NEAREST)
    nearby = np.zeros(b.shape, np.uint8)
    _rect(nearby, (.24, .29, .78, .79), 255)
    common = (shared & nearby) != 0
    either = (warped != 0) & common, (b != 0) & common
    kernel = _kernel(b.shape, 19)
    a_score = np.count_nonzero(either[0] & (cv2.dilate(b, kernel) != 0))/max(1, np.count_nonzero(either[0]))
    b_score = np.count_nonzero(either[1] & (cv2.dilate(warped, kernel) != 0))/max(1, np.count_nonzero(either[1]))
    result.road_agreement = float(min(a_score, b_score))
    if result.road_agreement < .48:
        result.reason = "warped road masks disagree"


def _register(reference, current, method, mask_mode, roads=None):
    if mask_mode == "ground":
        masks = tuple(_ground_features(frame, road) for frame, road in zip((reference, current), roads))
    elif mask_mode == "hud":
        masks = scene_mask(reference), scene_mask(current)
    elif mask_mode == "all":
        masks = None, None
    else:
        raise ValueError(f"Unsupported mask mode: {mask_mode}")
    a, da, norm = _features(reference, masks[0], method)
    b, db, _ = _features(current, masks[1], method)
    pairs = _mutual_matches(da, db, norm) if da is not None and db is not None else []
    left = np.asarray([a[i] for i, _ in pairs], np.float32).reshape(-1, 2)
    right = np.asarray([b[j] for _, j in pairs], np.float32).reshape(-1, 2)
    result = _estimate(left, right, reference.shape, current.shape)
    if mask_mode == "ground":
        _road_gate(result, *roads)
    return result


def register(reference, current, method="sift", mask_mode="ground"):
    roads = (road_mask(reference), road_mask(current)) if mask_mode == "ground" else None
    return _register(reference, current, method, mask_mode, roads)


def _segment_line(mask, start, end):
    delta = end-start
    length = np.linalg.norm(delta)
    scale = mask.shape[0]/1080
    if length < 20*scale:
        return None
    direction = delta/length
    normal = np.array([-direction[1], direction[0]])
    offsets = np.arange(-round(65*scale), round(65*scale)+1)
    samples = []
    for fraction in np.linspace(.17, .83, 13):
        center = start+fraction*delta
        line = np.rint(center + offsets[:, None]*normal).astype(int)
        x, y = line.T
        inside = (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
        hits = np.zeros(len(x), bool)
        hits[inside] = mask[y[inside], x[inside]] != 0
        starts, stops = np.flatnonzero(np.diff(np.r_[False, hits, False])).reshape(-1, 2).T
        runs = [(offsets[i], offsets[j-1]) for i, j in zip(starts, stops)
                if i > 0 and j < len(offsets) and 5*scale <= j-i <= 87*scale]
        if runs:
            low, high = min(runs, key=lambda span: abs(sum(span)))
            offset = (low+high)/2
            if abs(offset) <= 27*scale:
                samples.append((fraction, offset, high-low))
    if len(samples) < 5:
        return None
    sample = np.asarray(samples)
    width = np.median(sample[:, 2])
    sample = sample[np.abs(sample[:, 2]-width) <= max(4*scale, width*.42)]
    if len(sample) < 5 or np.ptp(sample[:, 0]) < .23:
        return None
    positions = start+sample[:, :1]*delta+sample[:, 1:2]*normal
    vx, vy, x, y = cv2.fitLine(positions.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
    axis = np.array([vx, vy])
    anchor = np.array([x, y])
    residual = np.abs((positions-anchor) @ np.array([-vy, vx]))
    if abs(axis @ direction) < .96 or np.median(residual) > 2.2*scale:
        return None
    return anchor, axis


def road_bends(road, predicted_route):
    """Find ground bends at intersections of observed road centerlines."""
    points = np.asarray(predicted_route, dtype=float).reshape(-1, 2)
    lines = [_segment_line(road, a, b) if np.isfinite([a, b]).all() else None
             for a, b in zip(points, points[1:])]
    bends = {}
    for index, (left, right) in enumerate(zip(lines, lines[1:]), 1):
        if left is None or right is None:
            continue
        origin_a, vector_a = left
        origin_b, vector_b = right
        system = np.column_stack((vector_a, -vector_b))
        if abs(np.linalg.det(system)) < .34:
            continue
        distance = np.linalg.solve(system, origin_b-origin_a)[0]
        point = origin_a+distance*vector_a
        if np.linalg.norm(point-points[index]) <= 36*road.shape[0]/1080:
            bends[index] = point
    return bends


def _line_registration(roads, route_a, route_b):
    """Fit a homography from matched road segments, including isolated straight legs."""
    scale_a = np.array(roads[0].shape[::-1])
    scale_b = np.array(roads[1].shape[::-1])
    samples, lines, centers = [], [], []
    for a1, a2, b1, b2 in zip(route_a, route_a[1:], route_b, route_b[1:]):
        if not np.isfinite([a1, a2, b1, b2]).all():
            continue
        left = _segment_line(roads[0], a1, a2)
        right = _segment_line(roads[1], b1, b2)
        if left is None or right is None:
            continue
        ca, va = left
        cb, vb = right
        span = np.linalg.norm(a2-a1)*.28
        samples.append((ca+np.array([-span, span])[:, None]*va)/scale_a)
        # Keep both the raw target line (for residuals) and its normalized form.
        normal = np.array([-vb[1], vb[0]])
        lines.append(np.r_[normal, -normal @ cb])
        centers.append(cb)
    result = Registration(matches=len(samples), correspondence="road segments")
    if len(samples) < 5:
        result.reason = "fewer than five observable road segments"
        return result
    points = np.asarray(samples)
    lines = np.asarray(lines)
    target_lines = lines*np.r_[scale_b, 1]
    target_lines /= np.linalg.norm(target_lines[:, :2], axis=1, keepdims=True)
    homogeneous = np.concatenate((points, np.ones((*points.shape[:2], 1))), axis=2)
    system = np.einsum("ni,nsj->nsij", target_lines, homogeneous).reshape(-1, 2, 9)

    def fit(indices):
        _, singular, vectors = np.linalg.svd(system[indices].reshape(-1, 9))
        if singular[7] < 1e-4:
            return None
        matrix = vectors[-1].reshape(3, 3)
        if np.linalg.cond(matrix) > 65:
            return None
        return matrix

    def errors(matrix):
        projected = project(matrix, points).reshape(-1, 2, 2)*scale_b
        distance = np.einsum("nsi,ni->ns", projected, lines[:, :2])+lines[:, 2:]
        return np.sqrt(np.mean(distance**2, axis=1))

    best = None
    threshold = 3.5*scale_b[1]/1080
    for subset in combinations(range(len(points)), 4):
        matrix = fit(list(subset))
        if matrix is None:
            continue
        distance = errors(matrix)
        inliers = np.flatnonzero(distance <= threshold)
        if len(inliers) >= 5:
            score = (len(inliers), -float(np.mean(distance[inliers]**2)))
            if best is None or score > best[0]:
                best = score, inliers
    if best is None or len(best[1])/len(points) < .65:
        result.reason = "road segments have no coherent planar fit"
        return result
    indices = best[1]
    matrix = fit(indices)
    if matrix is None:
        result.reason = "degenerate road-segment fit"
        return result
    verified = np.flatnonzero(errors(matrix) <= threshold)
    if len(verified) < 5 or len(verified)/len(points) < .65:
        result.reason = "road-segment fit lost consensus after refinement"
        return result
    source_cloud = (points[verified].reshape(-1, 2)*scale_a).astype(np.float32)
    result.support = cv2.contourArea(cv2.convexHull(source_cloud))/float(np.prod(scale_a))
    result.inliers = len(verified)
    result.inlier_rmse_px = float(np.sqrt(np.mean(errors(matrix)[verified]**2)))
    if result.support < .012:
        result.reason = "road segments cover too little two-dimensional ground"
        return result
    result.reference_points = source_cloud
    result.matrix = np.diag([*scale_b, 1.]) @ matrix @ np.diag([*(1/scale_a), 1.])
    result.current_points = project(result.matrix, source_cloud)
    outline = cv2.convexHull(source_cloud).reshape(-1, 2)
    w = np.c_[outline, np.ones(len(outline))] @ result.matrix[2]
    if np.min(w)*np.max(w) <= 0 or (np.sign(cv2.contourArea(outline, oriented=True)) !=
            np.sign(cv2.contourArea(project(result.matrix, outline).astype(np.float32), oriented=True))):
        result.reason = "unstable or reflected road-segment homography"
    return result


def _geometry_from_seed(seed, roads, reference_route, reference_shape, current_shape):
    current_route = project(seed.matrix, reference_route)
    first = road_bends(roads[0], reference_route)
    second = road_bends(roads[1], current_route)
    common = sorted(first.keys() & second.keys())
    a = np.asarray([first[i] for i in common], np.float32).reshape(-1, 2)
    b = np.asarray([second[i] for i in common], np.float32).reshape(-1, 2)
    refined = _estimate(a, b, reference_shape, current_shape, minimum=5, threshold_px=4)
    refined.correspondence = "road corners"
    _road_gate(refined, *roads)
    segments = _line_registration(roads, reference_route, current_route)
    _road_gate(segments, *roads)
    return refined, segments


def _mask_translation(roads):
    a, b = roads
    result = Registration(correspondence="road mask")
    if a.shape != b.shape or min(cv2.countNonZero(a), cv2.countNonZero(b)) < a.size*.006:
        result.reason = "road-only initialization needs two comparable visible road masks"
        return result
    blur = [cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 6*a.shape[0]/1080) for mask in roads]
    shift, response = cv2.phaseCorrelate(*blur)
    if response < .045 or any(abs(delta) > .18*length for delta, length in zip(shift, a.shape[::-1])):
        result.reason = "no plausible similar-view road-mask translation"
        return result
    result.matrix = np.eye(3)
    result.matrix[:2, 2] = shift
    _road_gate(result, *roads)
    return result


def register_ground(reference, current, reference_route):
    """Compare road-constrained fits for two frames of the same chapter."""
    roads = road_mask(reference), road_mask(current)
    reference_route = np.asarray(reference_route, dtype=float).reshape(-1, 2)
    seed = _register(reference, current, "orb", "hud")
    _road_gate(seed, *roads)
    if seed.accepted:
        corners, segments = _geometry_from_seed(seed, roads, reference_route, reference.shape, current.shape)
    else:
        corners = Registration(correspondence="road corners", reason="no road-validated feature seed")
        segments = Registration(correspondence="road segments", reason="no road-validated feature seed")
    translation = _mask_translation(roads)
    if translation.accepted:
        path_only = _line_registration(roads, reference_route, project(translation.matrix, reference_route))
        _road_gate(path_only, *roads)
    else:
        path_only = Registration(correspondence="road segments", reason=translation.reason)
    return {"orb_road_checked": seed, "path_corners": corners,
            "path_segments": segments, "path_only": path_only}


def select_ground_registration(results, current_shape):
    """Choose a measured road fit, withhold feature-only or conflicting estimates."""
    feature_seeded, path_only = results["path_segments"], results["path_only"]
    if feature_seeded.accepted and path_only.accepted:
        hull_a = cv2.convexHull(feature_seeded.reference_points)
        hull_b = cv2.convexHull(path_only.reference_points)
        _, common = cv2.intersectConvexConvex(hull_a, hull_b)
        if common is not None:
            points = common.reshape(-1, 2)
            disagreement = np.linalg.norm(project(feature_seeded.matrix, points)-
                                          project(path_only.matrix, points), axis=1)
            if len(points) >= 3 and np.max(disagreement) <= 12*current_shape[0]/1080:
                return feature_seeded
        return Registration(reason="independent road fits disagree on shared ground")
    for result in (feature_seeded, path_only):
        if (result.accepted and result.inliers >= 7 and result.inliers/result.matches >= .8
                and result.road_agreement >= .85):
            return result
    return Registration(reason="no independently corroborated or strongly supported road fit")

