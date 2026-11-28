"""Fit planar mappings from minimap pixels to normalized client coordinates."""
from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np


@dataclass
class Calibration:
    model: str
    matrix: list
    viewport: tuple
    train_rmse_px: float
    holdout_rmse_px: float
    holdout_max_px: float
    holdout_errors_px: list
    pairs: list
    training_count: int
    camera: str

    def project(self, points):
        array = np.asarray(points, dtype=float).reshape(-1, 2)
        homogeneous = np.c_[array / 255., np.ones(len(array))]
        result = homogeneous @ np.asarray(self.matrix).T
        with np.errstate(divide="ignore", invalid="ignore"):
            return result[:, :2] / result[:, 2:3]

    def compatible(self, shape):
        return tuple(self.viewport) == (shape[1], shape[0])


def check_geometry(points):
    area = abs(cv2.contourArea(cv2.convexHull(points.astype(np.float32))))
    if (len(np.unique(points, axis=0)) != len(points) or area < .002
            or np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[-1] < .025):
        raise ValueError("Training points must be distinct and spread across a two-dimensional area")


def calibrate(pairs, training_count, viewport, model, camera):
    if model not in ("affine", "homography"):
        raise ValueError("Choose affine or homography")
    minimum = 3 if model == "affine" else 4
    if training_count < minimum or len(pairs)-training_count < 2:
        raise ValueError(f"{model} needs {minimum} training points and at least two held-out points")
    if len(viewport) != 2 or min(viewport) <= 0 or not camera.strip():
        raise ValueError("A camera label and positive viewport dimensions are required")
    data = np.asarray(pairs, dtype=float).reshape(-1, 2, 2)
    source = data[:, 0] / 255.
    target = data[:, 1]
    if (len(np.unique(source, axis=0)) != len(source) or len(np.unique(target, axis=0)) != len(target)
            or not np.isfinite(data).all() or np.any((source < 0) | (source > 1))
            or np.any((target < 0) | (target > 1))):
        raise ValueError("Correspondences must be unique finite points inside both images")
    x, y = source[:training_count], target[:training_count]
    check_geometry(x)
    check_geometry(y)
    if model == "affine":
        coefficients, _, rank, _ = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)
        if rank != 3:
            raise ValueError("Affine design matrix has deficient rank")
        matrix = np.vstack((coefficients.T, [0, 0, 1]))
    else:
        origin = np.c_[x, np.ones(len(x))]
        zeros = np.zeros_like(origin)
        system = np.vstack((np.c_[origin, zeros, -x*y[:, :1], -y[:, :1]],
                            np.c_[zeros, origin, -x*y[:, 1:], -y[:, 1:]]))
        spectrum = np.linalg.svd(system, compute_uv=False)
        if len(spectrum) < 8 or spectrum[7] < 1e-4:
            raise ValueError("Homography design matrix has deficient rank")
        matrix, _ = cv2.findHomography(x, y, method=0)
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e7:
        raise ValueError("Unstable transformation")
    fit = Calibration(model, matrix.tolist(), tuple(viewport), 0., 0., 0., [],
                      data.tolist(), training_count, camera)
    projected = fit.project(data[:, 0])
    if not np.isfinite(projected).all():
        raise ValueError("Transformation has a projection singularity")
    errors = np.linalg.norm((projected-target)*viewport, axis=1)
    fit.train_rmse_px = math.sqrt(float(np.mean(errors[:training_count]**2)))
    holdout = errors[training_count:]
    fit.holdout_rmse_px = math.sqrt(float(np.mean(holdout**2)))
    fit.holdout_max_px = float(max(holdout))
    fit.holdout_errors_px = holdout.tolist()
    return fit


def diagnostics(fit):
    return asdict(fit) if fit is not None else None


def check_saved_camera(fit, targets, viewport):
    """Score the original held-out landmarks in a new client frame without refitting."""
    if tuple(viewport) != tuple(fit.viewport):
        raise ValueError("Use the same client resolution as the saved calibration")
    source = np.asarray(fit.pairs[fit.training_count:], dtype=float)[:, 0]
    targets = np.asarray(targets, dtype=float)
    if (targets.shape != source.shape or not np.isfinite(targets).all()
            or np.any((targets < 0) | (targets > 1))
            or len(np.unique(targets, axis=0)) != len(targets)):
        raise ValueError("Click each marked landmark once in the new client frame")
    projected = fit.project(source)
    if not np.isfinite(projected).all():
        raise ValueError("Saved camera produces a singular projection")
    errors = np.linalg.norm((projected-targets)*viewport, axis=1)
    return {"camera": fit.camera, "model": fit.model, "viewport": list(viewport),
            "rmse_px": math.sqrt(float(np.mean(errors**2))), "max_px": float(max(errors)),
            "landmark_errors_px": errors.tolist(), "clicked_client_points": targets.tolist()}
