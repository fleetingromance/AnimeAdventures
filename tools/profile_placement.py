"""Summarize captured interaction phases and benchmark archived preview decisions."""
import json
import statistics
import time
from types import SimpleNamespace

from src.images import ROOT, read_image
from src.perception import Detector, scaled
from tools.preview_audit import ARCHIVE, replay
from tools.input_validation import Validation
from tools.stage17 import hotbar


def by_phase(directory):
    data = json.loads((directory/"report.json").read_text(encoding="utf-8"))
    captures = data["captures"]
    rows = []
    for deployed in data["deployments"]:
        receipt = deployed.get("placement", {})
        if not receipt.get("verified"):
            continue
        click = receipt["clicked_at"]
        label = deployed["unit"].lower()
        actual = [f for f in captures if f["captured_at"] < click]
        slot = next(f for f in reversed(actual) if f["image"].endswith(f"-{label}-slot-check.png"))
        block = [f for f in actual if f["captured_at"] >= slot["captured_at"]]
        after = next(f for f in captures if f["captured_at"] > click and "placement-after" in f["image"])
        elapsed = lambda a, b: round((b["captured_at"]-a["captured_at"])*1000, 1)
        pick = lambda name: next(f for f in block if f["image"].endswith(name+".png"))
        moves = [f for f in block if f["image"].endswith("-proposal-before.png")]
        targets = [f for f in block if f["image"].endswith("-proposal-after.png")]
        rows.append({
            "unit": deployed["unit"], "copy": receipt.get("copy"), "total_ms": deployed["placement_ms"],
            "selection_ms": elapsed(slot, pick(f"{label}-key-selected")),
            "planning_ms": deployed["planning_ms"],
            "candidate_move_and_settle_ms": sum(elapsed(a, b) for a, b in zip(moves, targets)),
            "candidate_recognition_and_recovery_ms": round(
                elapsed(moves[0], pick("placement-before-0"))-sum(elapsed(a,b) for a,b in zip(moves,targets)), 1),
            "pre_click_count_ocr_bracket_ms": elapsed(pick("placement-before-1"), pick("final-pre-click")),
            "dispatch_to_panel_ms": round((after["captured_at"]-click)*1000, 1),
            "post_purchase_cleanup_ms": round(deployed["placement_ms"]-elapsed(slot, after), 1),
        })
    upgrades = []
    for i, frame in enumerate(captures):
        if not frame["image"].endswith("-upgrade-finished.png"):
            continue
        start = next(f for f in reversed(captures[:i]) if f["image"].endswith("-reopen-before.png"))
        upgrades.append(elapsed(start, frame))
    return {"per_purchase": rows,
            "mean_ms": {k: round(statistics.mean(row[k] for row in rows), 1)
                        for k in rows[0] if k.endswith("_ms")},
            "upgrade_activation_ms_excluding_cleanup": upgrades}


def recognition(directory):
    data = json.loads((directory/"report.json").read_text(encoding="utf-8"))
    baselines = data["placement_baselines"]
    samples = []
    for number, expected in ((189, "valid"), (193, "valid"), (218, "invalid")):
        row = next(frame for frame in data["captures"] if int(frame["image"].split("-")[0]) == number)
        baseline = next(item["capture"] for item in reversed(baselines)
                        if int(item["capture"].split("-")[0]) < number)
        frame = read_image(directory/row["image"])
        x, y = row["cursor"]["client_px"]
        samples.append((frame, scaled(read_image(directory/baseline)), (x/frame.shape[1], y/frame.shape[0]), expected))

    measurements = []
    for contextual in (False, True):
        detector = Detector(1)
        detector.contextual_placement = contextual
        latencies, decisions = [], []
        for _ in range(4):
            decisions = []
            for frame, baseline, cursor, label in samples:
                detector.placement_baseline = baseline
                started = time.perf_counter()
                result = detector.detect(frame, cursor=cursor)
                latencies.append((time.perf_counter()-started)*1000)
                decisions.append(result.fields.get("placement_validity"))
        measurements.append({"contextual": contextual, "decisions": decisions,
                             "mean_detector_ms": round(statistics.mean(latencies), 1)})
    comparable = [row for row in replay(ARCHIVE) if "comparison_limit" not in row]
    return {"continuous_trial_visual_labels": [s[-1] for s in samples], "detector_replay": measurements,
            "comparable_archive_labels_matched": sum(row["expected"] == row["observed"] for row in comparable),
            "comparable_archive_labels": len(comparable)}


def commit_replay(directory):
    """Measure the same later-copy receipt, with Windows dispatch removed."""
    data = json.loads((directory/"report.json").read_text(encoding="utf-8"))
    captures = {int(f["image"].split("-")[0]): f for f in data["captures"]}
    baseline = scaled(read_image(directory/captures[230]["image"]))
    images = {index: read_image(directory/captures[index]["image"]) for index in (245, 246, 247, 248)}
    trial = object.__new__(Validation)
    trial.guard = SimpleNamespace(check=lambda: None, wait=lambda _: None)
    trial.ocr = None
    region = hotbar({"slot": 1})[2]
    trial.count(images[246], region, 6)  # Warm the same local OCR engine once.
    results = []
    for cached, sequence in ((False, (245, 246, 247, 248)), (True, (245, 246, 248))):
        detector = Detector(1)
        detector.contextual_placement = True
        timings = []
        for _ in range(3):
            frames = iter(sequence)

            def frame(label, point):
                index = next(frames)
                detector.placement_baseline = baseline
                image = images[index]
                result = detector.detect(image, cursor=(point[0]/1920, point[1]/1080))
                return image, result, {"over_roblox": True, "error_px": 0}

            trial.log = {}
            trial.frame = frame
            trial.click = lambda *_: {"sent_at": 1.}
            start = time.perf_counter()
            result = trial.commit_placement((704, 476), 120, count_region=region,
                                            expected_count=1, reuse_verified_count=cached)
            assert result["verified"]
            timings.append((time.perf_counter()-start)*1000)
        results.append({"cached_verified_count": cached, "frames": len(sequence),
                        "mean_commit_ms": round(statistics.mean(timings), 1)})
    return results


if __name__ == "__main__":
    source = ROOT/"diagnostics/stage2-live-1795830033694304700"
    output = ROOT/"diagnostics/stage2-placement-profile.json"
    output.write_text(json.dumps({"live": by_phase(source), "offline": recognition(source),
                                 "archived_commit_replay": commit_replay(source)},
                                 indent=2), encoding="utf-8")
    print(output)
