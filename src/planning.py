"""Score theoretical minimap positions. The radius is in minimap pixels."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Candidate:
    position: tuple
    score: float
    coverage: float
    regions: int
    feasibility: float | None
    fallback: bool


DEFAULT_WEIGHTS = (.45, .25, .15, .10, .05)


def candidates(path, radius, units=(), weights=DEFAULT_WEIGHTS, feasibility=None, limit=40):
    if len(path) < 2:
        return []
    if radius <= 0 or len(weights) != 5 or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError("Positive minimap radius and five nonnegative weights required")
    route = np.asarray(path, dtype=float)
    delta = np.diff(route, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    distance = np.r_[0, np.cumsum(lengths)]
    if distance[-1] <= 0:
        return []
    sample_at = np.linspace(0, distance[-1], int(np.ceil(distance[-1]))+1)
    route = np.column_stack([np.interp(sample_at, distance, route[:, axis]) for axis in (0, 1)])
    step = sample_at[1] - sample_at[0]
    weights = np.asarray(weights) / sum(weights)
    scored = []
    for y in range(13, 247, 8):
        for x in range(13, 247, 8):
            point = (x, y)
            separation = np.linalg.norm(route-point, axis=1)
            closest = int(np.argmin(separation))
            if separation[closest] < 5 or separation[closest] >= radius:
                continue
            inside = separation <= radius
            covered = float(np.sum(inside[:-1] & inside[1:]) * step)
            regions = int(inside[0]) + int(np.sum(inside[1:] & ~inside[:-1]))
            progress = sample_at[closest] / distance[-1]
            spacing = min((float(np.linalg.norm(np.subtract(unit, point))) for unit in units),
                          default=radius)
            terrain = feasibility(point) if feasibility is not None else None
            terms = (min(1, covered/(radius*3)), 1-progress, min(1, (regions-1)/2),
                     .5 if terrain is None else np.clip(terrain, 0, 1), min(1, spacing/radius))
            scored.append(Candidate(point, round(float(weights @ terms), 4), round(covered, 2),
                                    regions, terrain, bool(progress >= .65)))
    ranked = sorted(scored, key=lambda item: item.score, reverse=True)
    selected = []
    for item in ranked:
        if len(selected) >= limit:
            break
        if all(np.hypot(item.position[0]-old.position[0], item.position[1]-old.position[1]) >= 11
               for old in selected):
            selected.append(item)
    return selected
