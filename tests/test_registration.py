import json

import numpy as np
import pytest

from src.calibration import Calibration
from src.images import ROOT, read_image
from src.minimap import Minimap
from src.registration import (Registration, compose_minimap, project, register_ground,
                              select_ground_registration)


def test_compose_accounts_for_reference_and_current_viewports():
    fit = Calibration("homography", [[.4,0,.2],[0,.5,.3],[0,0,1]],
                      (1000, 800), 0, 0, 0, [], [], 0, "test")
    transform = Registration(matrix=np.array([[1.2,0,20],[0,.75,-10],[0,0,1.]]))
    points = np.array([[0, 0], [90, 125], [255, 255]], float)
    viewport = np.array([1600, 900])
    actual = project(compose_minimap(fit, transform, (900, 1600)), points/255)*viewport
    assert np.allclose(actual, project(transform.matrix, fit.project(points)*fit.viewport))
    with pytest.raises(ValueError, match="unverified"):
        compose_minimap(fit, Registration(reason="unverified"), (900, 1600))


def test_blank_current_frame_and_feature_only_fit_are_rejected():
    frame = np.zeros((540, 960, 3), np.uint8)
    results = register_ground(frame, frame, [(300, 300),(500, 300),(500, 350)])
    results["orb_road_checked"] = Registration(matrix=np.eye(3), matches=200, inliers=99)
    outcome = select_ground_registration(results, frame.shape)
    assert not outcome.accepted
    assert outcome.reason == "no independently corroborated or strongly supported road fit"


def test_saved_live_pair_corrects_pose_without_current_landmark_labels():
    measurements = json.loads((ROOT/"stage_1_evidence/camera-clean-baseline.json").read_text())
    paths = measurements["captures"]
    try:
        ref, current, pre = (read_image(paths[key]) for key in ("a_max_o", "b_max_o", "b_default"))
    except OSError:
        pytest.skip("Local Roblox calibration screenshots are unavailable")
    fit = Calibration(**measurements["homography"]["fit_a"])
    route = fit.project(Minimap().analyze(pre).corners)*fit.viewport
    pure_results = register_ground(ref, current, route)
    chosen = select_ground_registration(pure_results, current.shape)
    assert chosen.accepted and chosen.inliers >= 5
    held = np.asarray(fit.pairs[fit.training_count:])[:, 0]
    truth = np.asarray(measurements["homography"]["fit_b"]["pairs"][fit.training_count:])[:, 1]
    prediction = project(compose_minimap(fit, chosen, current.shape), held/255.)
    error = np.linalg.norm((prediction-truth)*fit.viewport, axis=1)
    assert np.max(error) < 10
    assert np.sqrt(np.mean(error**2)) < 7

    # A strong feature match alone is insufficient when the road is obstructed.
    hidden = current.copy()
    hidden[285:705, 480:1110] = 0
    assert not select_ground_registration(register_ground(ref, hidden, route), hidden.shape).accepted
