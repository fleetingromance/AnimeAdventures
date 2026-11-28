"""Compare archived placement previews or record a manual, input-free Ghoul check."""
import argparse
import json
import math
import time

from src.capture import Capture, Unavailable
from src.images import ROOT, read_image, save_image
from src.perception import Detector, scaled
from src.trial_input import Guard, TrialStopped
from tools.input_validation import Validation
from tools.stage17 import hotbar, native_restrictions


ARCHIVE = ROOT/"diagnostics/stage17-live-1795817194336233200"
# Joan and Shinobi have live purchase receipts. Ghoul labels describe the
# displayed ground ring and Place prompt and need a live manual confirmation.
CASES = {48: "valid", 78: "valid", 104: "invalid", 105: "invalid", 117: "valid", 118: "valid",
         121: "valid", 122: "valid", 167: "invalid", 168: "invalid", 192: "invalid", 193: "invalid"}


def static_restrictions(before, first, second):
    """A red terrain highlight remains at the same pixels when the ghost moves."""
    a, b, c = (native_restrictions(frame, padding_px=0) for frame in (before, first, second))
    if b is None or c is None:
        return None
    overlap = b & c
    return overlap if a is None else overlap & ~a


def replay(directory=ARCHIVE):
    report = json.loads((directory/"report.json").read_text(encoding="utf-8"))
    baselines = report["placement_baselines"]
    detector = Detector(1)
    detector.trace_placement = True
    detector.contextual_placement = True
    findings = []
    for row in report["captures"]:
        name = row["image"]
        number = int(name.split("-")[0])
        if number not in CASES:
            continue
        baseline = next(item for item in reversed(baselines)
                        if int(item["capture"].split("-")[0]) < number)
        before, frame = [read_image(directory/file) for file in (baseline["capture"], name)]
        detector.placement_baseline = scaled(before)
        x, y = row["cursor"]["client_px"]
        h, w = frame.shape[:2]
        result = detector.detect(frame, cursor=(x/w, y/h))
        findings.append({"image": name, "unit": baseline["unit"], "old": row["fields"].get("placement_validity"),
                         "expected": CASES[number], "observed": result.fields.get("placement_validity"),
                         "detector": detector.placement_debug})
        if number == 78:
            findings[-1]["comparison_limit"] = "Privacy mask covers part of the live ring"
    other = directory.parent/"stage17-live-1795813835328735400"
    if (other/"77-shinobi-slot-check.png").is_file():
        detector.placement_baseline = scaled(read_image(other/"77-shinobi-slot-check.png"))
        result = detector.detect(read_image(other/"89-final-pre-click.png"), cursor=(705/1920, 473/1080))
        findings.append({"image": "89-final-pre-click.png", "unit": "Shinobi", "old": "valid",
                         "expected": "valid", "observed": result.fields.get("placement_validity"),
                         "detector": detector.placement_debug})
    return findings


def manual_ghoul(trial, *, valid_only=False):
    trial.check_match()
    baseline, result, _ = trial.frame("neutral")
    if any(item.name in {"UNIT_PLACEMENT_PREVIEW", "UNIT_UPGRADE_MENU"} for item in result.overlays):
        raise TrialStopped("Start with no selected unit for a clean comparison")
    slot = hotbar({"slot": 3})[1]
    if "ghoul" not in trial.read_text(baseline, {"hotbar": slot}).get("hotbar", "").casefold():
        raise TrialStopped("Ghoul was not confirmed in slot 3")
    trial.detector.contextual_placement = True
    frozen = scaled(baseline)
    confirmed = []
    first = None
    for expected in (("valid",) if valid_only else ("invalid", "valid")):
        print(f"READY_{expected.upper()}", flush=True)
        deadline = time.monotonic()+40
        previous = None
        stable_since = None
        next_sample = time.monotonic()
        while time.monotonic() < deadline:
            trial.detector.placement_baseline = frozen
            capture_sample = time.monotonic() >= next_sample
            frame, result, cursor = trial.frame(f"sample-{expected}" if capture_sample else None)
            if capture_sample:
                next_sample = time.monotonic()+2.
            point = cursor["client_px"]
            if result.state.name != "ACTIVE_MATCH":
                raise TrialStopped("Match stopped during the manual audit")
            if (cursor["over_roblox"] and result.fields.get("placement_validity") == expected
                    and all(math.dist(point, prior) > 24 for prior in confirmed)):
                if previous is None or math.dist(previous, point) > 3:
                    previous, stable_since = point, time.monotonic()
                if time.monotonic()-stable_since >= .45:
                    trial.detector.placement_baseline = frozen
                    frame, result, cursor = trial.frame(f"stable-{expected}")
                    if (result.fields.get("placement_validity") == expected and cursor["over_roblox"]
                            and math.dist(point, cursor["client_px"]) <= 3):
                        confirmed.append(point)
                        trial.log["manual_preview_points"] = confirmed
                        if expected == "invalid":
                            first = frame
                        break
            else:
                previous = stable_since = None
            trial.guard.wait(.12)
        else:
            raise TrialStopped(f"No stable {expected} Ghoul preview")
    mask = static_restrictions(baseline, first, frame) if first is not None else None
    if mask is not None:
        save_image(trial.output/"static-restrictions.png", mask)
    yen_before = result.fields.get("currency")
    print("READY_RECEIPT", flush=True)
    deadline = time.monotonic()+30
    while time.monotonic() < deadline:
        _, result, cursor = trial.frame()
        if math.dist(confirmed[-1], cursor["client_px"]) > 3 or not cursor["over_roblox"]:
            raise TrialStopped("Cursor left the verified valid site before the manual receipt")
        if (result.state.name == "ACTIVE_MATCH"
                and any(item.name == "UNIT_UPGRADE_MENU" for item in result.overlays)):
            trial.frame("manual-upgrade-panel")
            trial.log["manual_receipt"] = {"evidence": "upgrade-panel", "point": confirmed[-1],
                                           "currency_before": yen_before, "currency_after": result.fields.get("currency")}
            return
        trial.guard.wait(.15)
    raise TrialStopped("Manual purchase receipt was not observed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Record a manual check without sending inputs")
    parser.add_argument("--valid-only", action="store_true", help="Record just the open-ground preview and receipt")
    args = parser.parse_args()
    if args.valid_only and not args.live:
        parser.error("--valid-only requires --live")
    if not args.live:
        findings = replay()
        path = ROOT/"diagnostics/stage2-preview-replay.json"
        path.write_text(json.dumps(findings, indent=2), encoding="utf-8")
        comparable = [row for row in findings if "comparison_limit" not in row]
        print(f"{sum(row['expected'] == row['observed'] for row in comparable)}/{len(comparable)} comparable archive labels matched")
        return 0
    capture = Capture()
    directory = ROOT/"diagnostics"/f"stage2-preview-live-{time.time_ns()}"
    directory.mkdir(parents=True)
    report = {}
    try:
        _, client = capture.grab()
        guard = Guard(capture.windows, client)
        with guard.monitor():
            trial = Validation(capture, guard, directory, "manual")
            report = trial.log
            manual_ghoul(trial, valid_only=args.valid_only)
    except (Unavailable, TrialStopped, OSError, ValueError) as error:
        report["stop"] = str(error)
    finally:
        capture.close()
        (directory/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(directory)
    print(report.get("stop", "Manual preview validation complete"))
    return int("stop" in report)


if __name__ == "__main__":
    raise SystemExit(main())
