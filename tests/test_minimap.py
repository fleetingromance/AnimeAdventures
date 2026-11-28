import cv2
import numpy as np
from types import SimpleNamespace

from src.gui import Pipeline
from src.images import ROOT, read_image
from src.minimap import Minimap, route, thin
from src.planning import candidates


def test_graph_orders_and_bridges_short_obstruction():
    mask = np.zeros((100, 100), np.uint8)
    cv2.line(mask, (15, 80), (45, 80), 255, 4)
    cv2.line(mask, (45, 80), (45, 60), 255, 4)
    cv2.line(mask, (45, 48), (45, 25), 255, 4)
    cv2.line(mask, (45, 25), (80, 25), 255, 4)
    path, cumulative, corners, gaps, ordered = route(thin(mask), (15, 80), (80, 25))
    assert ordered and len(gaps) == 1 and len(corners) >= 4
    assert all(b > a for a, b in zip(cumulative, cumulative[1:]))
    assert cumulative[-1] > 110
    assert path[0][0] < 21 and path[-1][0] > 74


def test_reference_map_and_candidates():
    frame = read_image(ROOT/"references/betterroundstartui.png")
    minimap = Minimap().analyze(frame)
    assert minimap is not None and .85 < minimap.box[0] < .90
    assert minimap.ordered
    assert len(minimap.path) >= 250 and len(minimap.corners) >= 6
    assert minimap.markers["spawn"][1] > minimap.markers["base"][1]
    ranked = candidates(minimap.path, 24)
    assert len(ranked) == 40 and ranked[0].score >= ranked[-1].score
    assert ranked[0].feasibility is None and ranked[0].coverage > 20


def test_blank_frame_and_missing_markers():
    assert Minimap().analyze(np.zeros((540, 960, 3), np.uint8)) is None
    assert route(np.zeros((20, 20), np.uint8)) == ([], [], [], [], False)


def test_cached_geometry_survives_occlusion_and_clears_at_match_boundary(monkeypatch):
    frame = read_image(ROOT/"references/betterroundstartui.png")
    pipeline = Pipeline({"minimap_interval_seconds": 1, "candidate_radius_minimap_px": 24,
                         "candidate_weights": [1, 1, 1, 1, 1]})
    state = SimpleNamespace(name="PRE_MATCH_START")
    monkeypatch.setattr(pipeline.detector, "detect", lambda *_args, **_kwargs: SimpleNamespace(state=state))
    _, geometry, _ = pipeline.process(frame, 0)
    assert geometry.ordered and not geometry.cached

    def unexpected_reconstruction(_frame):
        raise AssertionError("combat must reuse pre-match geometry")

    monkeypatch.setattr(pipeline.minimap, "analyze", unexpected_reconstruction)
    # Remove most path pixels while leaving the border and add a current red marker.
    damaged = frame.copy()
    from src.images import pixels
    x1, y1, x2, y2 = pixels(geometry.box, frame.shape)
    damaged[y1+22:y2-22, x1+22:x2-22] = 0
    cv2.circle(damaged, (x1+80, y1+80), 5, (0, 0, 255), -1)
    for timestamp, phase in enumerate(("UNKNOWN", "MATCH_LOADING", "ACTIVE_MATCH"), 1):
        state.name = phase
        _, observed, _ = pipeline.process(damaged, timestamp)
    assert observed.ordered and observed.cached and observed.path == geometry.path
    assert observed.markers["enemies"] and not geometry.markers["enemies"]

    state.name = "LOBBY"
    pipeline.process(frame, 4)
    state.name = "ACTIVE_MATCH"
    _, markers_only, _ = pipeline.process(damaged, 5)
    assert not markers_only.ordered and not markers_only.path and markers_only.markers["enemies"]
