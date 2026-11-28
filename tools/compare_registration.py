"""Reproduce the offline Planet Greenie camera registration benchmark."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from src.calibration import Calibration
from src.images import ROOT, read_image, save_image
from src.minimap import Minimap
from src.registration import (METHODS, compose_minimap, project, register, register_ground,
                              select_ground_registration)


def errors(predicted, truth):
    distance = np.linalg.norm(predicted-truth, axis=1)
    return {"rmse_px": round(float(np.sqrt(np.mean(distance**2))), 3),
            "max_px": round(float(np.max(distance)), 3),
            "landmark_errors_px": np.round(distance, 3).tolist()}


def summarize(result, fit, current, held, truth):
    record = {"accepted": result.accepted, "correspondence": result.correspondence,
              "matches": result.matches, "inliers": result.inliers, "reason": result.reason,
              "inlier_rmse_px": result.inlier_rmse_px, "ground_support_fraction": result.support,
              "road_agreement": result.road_agreement}
    if result.accepted and truth is not None:
        viewport = np.array(current.shape[1::-1])
        projected = project(compose_minimap(fit, result, current.shape), held/255.)*viewport
        record["held_out"] = errors(projected, truth)
        record["projection_px"] = projected.tolist()
        if len(result.reference_points) >= 3:
            boundary = cv2.convexHull(result.reference_points)
            locations = fit.project(held)*fit.viewport
            record["held_out_in_support"] = [
                cv2.pointPolygonTest(boundary, tuple(point), False) >= 0 for point in locations]
    if result.accepted:
        record["ref_to_current"] = (result.matrix/result.matrix[2, 2]).tolist()
    return record


def experiments(reference, current, fit, route, truth=None, compare_features=False):
    held = np.asarray(fit.pairs[fit.training_count:])[:, 0]
    output = {}
    if compare_features:
        for mode in ("all", "hud", "ground"):
            for method in METHODS:
                start = time.perf_counter()
                name = f"{mode}_{method}"
                try:
                    output[name] = summarize(register(reference, current, method, mode),
                                             fit, current, held, truth)
                except NotImplementedError as error:
                    output[name] = {"accepted": False, "reason": str(error)}
                output[name]["seconds"] = round(time.perf_counter()-start, 3)
    start = time.perf_counter()
    methods = register_ground(reference, current, route)
    methods["selected"] = select_ground_registration(methods, current.shape)
    for name, result in methods.items():
        output[name] = summarize(result, fit, current, held, truth)
    output["ground_comparison_seconds"] = round(time.perf_counter()-start, 3)
    return output, methods


def annotate(frame, fit, held, truth, result, path):
    canvas = frame.copy()
    old = fit.project(held)*fit.viewport
    new = project(compose_minimap(fit, result, frame.shape), held/255.)*frame.shape[1::-1]
    for number, (before, after, target) in enumerate(zip(old, new, truth), fit.training_count+1):
        points = [tuple(map(round, point)) for point in (before, after, target)]
        cv2.line(canvas, points[0], points[2], (70, 116, 240), 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, points[0], (70, 116, 240), cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
        cv2.circle(canvas, points[2], 11, (102, 245, 145), 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, points[1], (255, 246, 64), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
        cv2.putText(canvas, str(number), (points[2][0]-24, points[2][1]-12),
                    cv2.FONT_HERSHEY_SIMPLEX, .66, (102, 245, 145), 2, cv2.LINE_AA)
    crop = canvas[255:721, 480:1295]
    panel = np.full((crop.shape[0]+56, crop.shape[1], 3), 24, np.uint8)
    panel[42:42+crop.shape[0]] = crop
    for text, x, color in (("Before registration", 12, (70, 116, 240)),
                           ("Registered prediction", 269, (255, 246, 64)),
                           ("Manual holdout", 556, (102, 245, 145))):
        cv2.putText(panel, text, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, color, 1, cv2.LINE_AA)
    save_image(path, panel)


def synthetic_overhead(corners):
    source = np.full((700, 1050, 3), (130, 51, 20), np.uint8)
    points = np.asarray(corners, dtype=float)
    # The screen path is generated directly from the static minimap route, with
    # no scene texture, fixed HUD or avatar.
    route = (points-np.min(points, axis=0))*2.3+[260, 200]
    cv2.polylines(source, [np.rint(route).astype(np.int32)], False, (119, 82, 75), 13, cv2.LINE_AA)
    matrix = np.array([[1.009, .012, -20], [-.010, 1.008, 12], [.000009, -.000012, 1]])
    current = cv2.warpPerspective(source, matrix, source.shape[1::-1],
                                  borderValue=(130, 51, 20))
    # Measure three arbitrary ground points separately from the road lines.
    held = np.array([[325, 280], [400, 410], [590, 295]], float)
    result = register_ground(source, current, route)["path_only"]
    output = {"accepted": result.accepted, "matches": result.matches, "inliers": result.inliers,
              "reason": result.reason, "road_agreement": result.road_agreement}
    if result.accepted:
        output["held_out"] = errors(project(result.matrix, held), project(matrix, held))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"stage_1_evidence")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    clean = json.loads((ROOT/"stage_1_evidence/camera-clean-baseline.json").read_text(encoding="utf-8"))
    older = json.loads((ROOT/"stage_1_evidence/camera-calibration-measurements.json").read_text(encoding="utf-8"))
    raw = clean["captures"]
    reference, current, close = (read_image(raw[name]) for name in ("a_max_o", "b_max_o", "b_default"))
    minimap = Minimap().analyze(close)
    fit = Calibration(**clean["homography"]["fit_a"])
    held = np.asarray(fit.pairs[fit.training_count:])[:, 0]
    truth = np.asarray(clean["homography"]["fit_b"]["pairs"][fit.training_count:])[:, 1]*current.shape[1::-1]
    road = fit.project(minimap.corners)*fit.viewport
    output = {"manual": {"a_reused_in_b": errors(fit.project(held)*fit.viewport, truth),
                         "b_independent": clean["homography"]["fit_b"]["holdout_errors_px"],
                         "a_same_view": clean["homography"]["fit_a"]["holdout_errors_px"]}}
    output["clean_pair"], methods = experiments(reference, current, fit, road, truth, True)
    if methods["selected"].accepted:
        annotate(current, fit, held, truth, methods["selected"], args.output/"automatic-registration.png")
    fit_old = Calibration(**older["models"]["homography"])
    older_truth = np.asarray(older["cross_match"]["homography"]["clicked_client_points"])*fit_old.viewport
    output["exploratory_pair"], _ = experiments(
        read_image(older["frame_a"]), read_image(older["frame_b"]), fit_old,
        fit_old.project(minimap.corners)*fit_old.viewport, older_truth)
    output["default_zoom_target"], _ = experiments(reference, close, fit, road)
    occluded = current.copy()
    occluded[285:705, 480:1110] = 0
    output["road_occluded"], _ = experiments(reference, occluded, fit, road)
    output["synthetic_overhead"] = synthetic_overhead(minimap.corners)
    path = args.output/"automatic-registration.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    for section, values in output.items():
        if section in {"manual", "synthetic_overhead"}:
            print(section, values)
            continue
        print(section)
        for name, details in values.items():
            if isinstance(details, dict):
                print(" ", name, details.get("matches"), details.get("inliers"),
                      details.get("held_out"), details.get("reason"))
    print(path)


if __name__ == "__main__":
    main()

