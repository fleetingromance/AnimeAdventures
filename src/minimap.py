"""Extract chapter geometry from the minimap in a 256 px coordinate space."""
from dataclasses import dataclass, field, replace
import heapq
from math import hypot

import cv2
import numpy as np

from .images import ROOT, crop, normalized, pixels, read_image

SIDE = 256
SEARCH = (.77, .63, 1., 1.)
PRE_MATCH_MAP = (.851, .744, .995, .997)
HOPS = [(dx, dy, hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


@dataclass
class Map:
    box: tuple
    image: np.ndarray
    masks: dict
    markers: dict
    path: list = field(default_factory=list)
    distance: list = field(default_factory=list)
    corners: list = field(default_factory=list)
    gaps: list = field(default_factory=list)
    ordered: bool = False
    cached: bool = False

    def geometry(self):
        return {k: getattr(self, k) for k in ("path", "distance", "corners", "gaps", "markers", "ordered")}


def locate_minimap(frame):
    roi = crop(frame, SEARCH)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    border = cv2.inRange(hsv, (70, 80, 145), (102, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(border)
    height, width = frame.shape[:2]
    first_x, first_y, _, _ = pixels(SEARCH, frame.shape)
    candidates = [(x, y, w, h, count) for x, y, w, h, count in stats[1:]
                  if .095 < w / width < .20 and .16 < h / height < .34
                  and .66 < w / h < 1.35 and .004 < count / (w*h) < .21
                  and first_x+x+w > .95*width and first_y+y+h > .93*height]
    if not candidates:
        return None
    x, y, w, h, _ = max(candidates, key=lambda item: item[2]*item[3])
    return normalized((first_x+x, first_y+y, first_x+x+w, first_y+y+h), frame.shape)


def thin(mask):
    # Zhang-Suen two-pass thinning preserves foreground connectivity.
    image = np.pad((mask != 0).astype(np.uint8), 1)
    center = image[1:-1, 1:-1]
    while True:
        changed = False
        for first in (True, False):
            p = (image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:], image[2:, 2:],
                 image[2:, 1:-1], image[2:, :-2], image[1:-1, :-2], image[:-2, :-2])
            count = sum(p)
            crossings = sum((a == 0) & (b == 1) for a, b in zip(p, p[1:] + p[:1]))
            north, east, south, west = p[0], p[2], p[4], p[6]
            keep_a = (north*east*south if first else north*east*west) == 0
            keep_b = (east*south*west if first else north*south*west) == 0
            remove = (center == 1) & (count >= 2) & (count <= 6) & (crossings == 1) & keep_a & keep_b
            if remove.any():
                center[remove] = 0
                changed = True
        if not changed:
            return center.copy() * 255


def separation(a, b):
    return hypot(a[0]-b[0], a[1]-b[1])


def build_graph(skeleton, max_gap):
    points = {(int(x), int(y)) for y, x in np.argwhere(skeleton != 0)}
    graph = {}
    for x, y in points:
        links = {}
        for dx, dy, cost in HOPS:
            target = x+dx, y+dy
            if target in points and (dx == 0 or dy == 0
                                     or ((x+dx, y) not in points and (x, y+dy) not in points)):
                links[target] = cost
        graph[x, y] = links
    labels = cv2.connectedComponents(skeleton, connectivity=8)[1]
    links = []
    endpoints = sorted(point for point, neighbors in graph.items() if len(neighbors) == 1)
    for i, a in enumerate(endpoints):
        for b in endpoints[i+1:]:
            cost = separation(a, b)
            if cost <= max_gap and labels[a[1], a[0]] != labels[b[1], b[0]]:
                links.append((cost, a, b))
    bridged = set()
    for cost, a, b in sorted(links):
        if a not in bridged and b not in bridged:
            graph[a][b] = graph[b][a] = cost * 1.5
            bridged.update((a, b))
    return graph


def route(skeleton, spawn=None, base=None, max_gap=27):
    graph = build_graph(skeleton, max_gap)
    if len(graph) < 2:
        return [], [], [], [], False
    endpoints = sorted(point for point, neighbors in graph.items() if len(neighbors) <= 1)
    choices = endpoints or sorted(graph)
    start = min(choices, key=lambda p: separation(p, spawn)) if spawn is not None else choices[0]
    costs = {start: 0}
    predecessors = {}
    queue = [(0, start)]
    while queue:
        cost, point = heapq.heappop(queue)
        if cost != costs[point]:
            continue
        for target, step in graph[point].items():
            distance = cost + step
            if distance < costs.get(target, float("inf")):
                costs[target] = distance
                predecessors[target] = point
                heapq.heappush(queue, (distance, target))
    reachable = [p for p in choices if p in costs and p != start]
    if not reachable:
        reachable = [p for p in costs if p != start]
    if not reachable:
        return [], [], [], [], False
    end = (min(reachable, key=lambda p: separation(p, base)) if base is not None
           else max(reachable, key=costs.get))
    ordered = (spawn is not None and base is not None and separation(start, spawn) <= 23
               and separation(end, base) <= 23)
    path = [end]
    while path[-1] != start:
        path.append(predecessors[path[-1]])
    path.reverse()
    cumulative = [0.]
    gaps = []
    for a, b in zip(path, path[1:]):
        distance = separation(a, b)
        cumulative.append(round(cumulative[-1]+distance, 3))
        if distance > 1.42:
            gaps.append((a, b))
    corners = cv2.approxPolyDP(np.asarray(path, np.int32).reshape(-1, 1, 2), 2.2, False)
    return path, cumulative, corners.reshape(-1, 2).tolist(), gaps, ordered


def marker_instances(mask, minimum, maximum):
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return [tuple(round(v) for v in center) for row, center in zip(stats[1:], centers[1:])
            if minimum <= row[-1] <= maximum]


class Minimap:
    def __init__(self):
        seed = crop(read_image(ROOT/"references/betterroundstartui.png"), PRE_MATCH_MAP)
        seed = cv2.resize(seed, (SIDE, SIDE))
        self.spawn = seed[191:208, 61:77]
        self.base = seed[51:68, 220:241]

    @staticmethod
    def match_marker(image, marker, threshold):
        canvas = cv2.copyMakeBorder(image, 9, 9, 9, 9, cv2.BORDER_REPLICATE)
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(canvas, marker, cv2.TM_CCOEFF_NORMED))
        if score >= threshold:
            return tuple(max(0, min(SIDE-1, pos)) for pos in
                         (x+marker.shape[1]//2-9, y+marker.shape[0]//2-9))

    def observe(self, frame, geometry=None):
        """Read current markers without attempting to find a path."""
        box = locate_minimap(frame)
        if box is None:
            return None
        if geometry is not None:
            left, top, right, bottom = geometry.box
            tolerance = np.asarray((right-left, bottom-top)*2) * (4/SIDE)
            if np.all(np.abs(np.subtract(box, geometry.box)) <= tolerance):
                box = geometry.box
            else:
                geometry = None
        raw = cv2.resize(crop(frame, box), (SIDE, SIDE))
        hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
        borderless = np.full((SIDE, SIDE), 255, np.uint8)
        borderless[:9] = borderless[-9:] = borderless[:, :9] = borderless[:, -5:] = 0
        cyan = cv2.inRange(hsv, (79, 165, 150), (103, 255, 255)) & borderless
        red = (cv2.inRange(hsv, (0, 140, 140), (9, 255, 255))
               | cv2.inRange(hsv, (173, 140, 140), (179, 255, 255))) & borderless
        markers = {"spawn": None, "base": None, "units": marker_instances(cyan, 9, 125),
                   "enemies": marker_instances(red, 12, 170)}
        masks = {"cyan": cyan, "red": red}
        if geometry is not None:
            markers.update({key: geometry.markers[key] for key in ("spawn", "base")})
            return replace(geometry, image=raw, markers=markers, masks={**geometry.masks, **masks}, cached=True)
        return Map(box, raw, masks, markers)

    def analyze(self, frame):
        observed = self.observe(frame)
        if observed is None:
            return None
        raw, markers = observed.image, observed.markers
        markers.update(spawn=self.match_marker(raw, self.spawn, .43),
                       base=self.match_marker(raw, self.base, .43))
        hsv = cv2.cvtColor(raw, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (37, 190, 115), (67, 255, 255))
        green[:9] = green[-9:] = green[:, :9] = green[:, -5:] = 0
        path_mask = green.copy()
        if markers["spawn"] is not None:
            cv2.circle(path_mask, markers["spawn"], 9, 0, -1)
        clean = cv2.morphologyEx(path_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
        for index in range(1, count):
            if stats[index, cv2.CC_STAT_AREA] < 10:
                clean[labels == index] = 0
        skeleton = thin(clean)
        path, distance, corners, gaps, ordered = route(skeleton, markers["spawn"], markers["base"])
        observed.masks.update(green=green, path=path_mask, clean=clean, skeleton=skeleton)
        return replace(observed, path=path, distance=distance, corners=corners, gaps=gaps, ordered=ordered)


def draw_map(minimap, candidates=()):
    image = minimap.image.copy()
    if minimap.path:
        cv2.polylines(image, [np.asarray(minimap.path, np.int32)], False, (255, 225, 80), 2)
    for a, b in minimap.gaps:
        cv2.line(image, a, b, (0, 160, 255), 2)
    for key, color in (("spawn", (80, 255, 120)), ("base", (255, 255, 255)),
                       ("units", (255, 255, 30)), ("enemies", (60, 60, 255))):
        points = minimap.markers[key]
        if key in ("spawn", "base"):
            points = [points] if points is not None else []
        for point in points:
            cv2.circle(image, tuple(point), 5, color, 1)
    for number, candidate in enumerate(candidates[:12], 1):
        point = candidate.position
        cv2.circle(image, point, 3, (255, 90, 255), -1)
        cv2.putText(image, str(number), (point[0]+3, point[1]-3),
                    cv2.FONT_HERSHEY_SIMPLEX, .30, (235, 220, 255), 1, cv2.LINE_AA)
    return image
