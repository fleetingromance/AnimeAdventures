import numpy as np
import pytest

from src.calibration import calibrate, check_saved_camera
from src.profiles import get_calibration, load_profile, save_profile


SOURCE = np.array([(20, 20), (190, 25), (26, 205), (190, 190), (70, 40), (85, 160)], dtype=float)


def make_pairs(matrix):
    raw = np.c_[SOURCE / 255, np.ones(6)] @ np.asarray(matrix).T
    return list(zip(SOURCE.tolist(), (raw[:,:2]/raw[:,2:]).tolist()))


@pytest.mark.parametrize("model, matrix", [
    ("affine", [[.60,.07,.16],[.05,.74,.12],[0,0,1]]),
    ("homography", [[.60,.07,.16],[.05,.74,.12],[.18,.08,1]]),
])
def test_held_out_reprojection_and_profile(tmp_path, model, matrix):
    pairs = make_pairs(matrix)
    fit = calibrate(pairs, 4, (1920, 1080), model, "overhead west")
    assert fit.holdout_rmse_px < .01
    assert fit.compatible((1080, 1920, 3))
    assert not fit.compatible((720, 1280, 3))
    path = tmp_path/"greenie.json"
    save_profile(path, "Planet Greenie", None, fit=fit)
    restored = get_calibration(load_profile(path), "overhead west")
    assert restored.holdout_rmse_px == fit.holdout_rmse_px


def test_reject_collinear_duplicate_and_no_holdout():
    collinear = [((i*10, i*10), (i/10, i/10)) for i in range(1, 7)]
    for pairs, count in [(collinear, 4), (collinear[:5]+collinear[:1], 4), (collinear, 5)]:
        with pytest.raises(ValueError):
            calibrate(pairs, count, (1920, 1080), "homography", "test")


def test_nonzero_error_when_validation_points_shift():
    pairs = make_pairs([[.60,.07,.16],[.05,.74,.12],[0,0,1]])
    source, (x, y) = pairs[-1]
    pairs[-1] = (source, (x+.02, y))
    fit = calibrate(pairs, 4, (1000, 1000), "affine", "test")
    assert fit.holdout_max_px == pytest.approx(20)
    assert fit.train_rmse_px < .01


def test_cross_match_uses_only_new_held_out_screen_clicks():
    pairs = make_pairs([[.60,.07,.16],[.05,.74,.12],[0,0,1]])
    fit = calibrate(pairs, 4, (1000, 1000), "affine", "match-a")
    targets = [pair[1] for pair in pairs[4:]]
    assert check_saved_camera(fit, targets, (1000, 1000))["rmse_px"] < .01
    moved = [targets[0], [targets[1][0]+.02, targets[1][1]]]
    assert check_saved_camera(fit, moved, (1000, 1000))["max_px"] == pytest.approx(20)
    with pytest.raises(ValueError, match="resolution"):
        check_saved_camera(fit, targets, (1920, 1080))
