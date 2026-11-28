"""Run a dry offline placement evaluation or one explicitly armed Planet Greenie trial."""
import argparse
import json
import re
import time

import cv2
import numpy as np

from src.calibration import Calibration
from src.capture import Capture, Unavailable
from src.gui import Pipeline
from src.images import ROOT, read_image, save_image
from src.minimap import Minimap
from src.perception import OCR, OCR_REGIONS
from src.recording import Replay, redact, replay_ocr
from src.trial import (choose_preview, framing_quality, improve_framing, placement_plan,
                       verify_placement)
from src.trial_input import Guard, TrialInput, TrialStopped


def inputs():
    path = ROOT/"stage_1_evidence/camera-clean-baseline.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    reference = read_image(data["captures"]["a_max_o"])
    geometry = Minimap().analyze(read_image(data["captures"]["b_default"]))
    if geometry is None or not geometry.ordered:
        raise ValueError("Planet Greenie reference route unavailable")
    return data, reference, Calibration(**data["homography"]["fit_a"]), geometry


def summarize_plan(plan):
    return ({"projected": plan.point, "strategy": plan.strategy, "coverage_proxy": plan.coverage,
             "correction_candidates": plan.corrections, "registration_failure": plan.registration_failure}
            if plan else {"strategy": "abstain", "registration_failure": "no supported or screen candidate"})


def offline():
    data, reference, fit, geometry = inputs()
    scenes = {key: read_image(path) for key, path in data["captures"].items()}
    results = {}
    for name, frame in scenes.items():
        started = time.perf_counter()
        plan = placement_plan(frame, reference, fit, geometry)
        results[name] = {"quality": framing_quality(frame), **summarize_plan(plan),
                         "processing_ms": round((time.perf_counter()-started)*1000, 1)}
        if plan:
            overlay = frame.copy()
            cv2.circle(overlay, plan.point, 12, (25, 214, 255), 2)
            for point in plan.corrections:
                cv2.circle(overlay, point, 4, (40, 235, 105), 1)
            save_image(ROOT/"diagnostics"/f"trial-{name}.png", overlay)
    # The saved match verifies a real manual transaction. Fixed replay frames
    # cannot tell us what would happen at a newly generated cursor position.
    replay = Replay(ROOT/"recordings/20261127-023124-31f566")
    pipeline = Pipeline(settings(), confirm_frames=1)
    observed = {}
    for index in (218, 394, 405, 469, 481, 485, 496):
        replay.index = index
        frame, row = replay.step()
        result, minimap, _ = pipeline.process(frame, row["timestamp"], replay_ocr(row),
                                              force_map=True, cursor=row["cursor"])
        observed[index] = snapshot(result, minimap)
    verified, cues = verify_placement(observed[481], observed[496], 250)
    results["recorded_manual_placement"] = {"verified": verified, "signals": cues, "reads": observed}
    return results


def settings():
    return json.loads((ROOT/"config/settings.json").read_text(encoding="utf-8"))


def snapshot(result, minimap):
    return {**result.fields,
            "upgrade_visible": any(item.name == "UNIT_UPGRADE_MENU" for item in result.overlays),
            **({"unit_markers": len(minimap.markers["units"])} if minimap is not None else {})}


def live(capture, guard, report, frame_camera):
    _, reference, fit, geometry = inputs()
    sender = TrialInput(guard, armed=True)
    pipeline = Pipeline(settings(), confirm_frames=1)

    def read(text=None):
        guard.check()
        frame, captured_client = capture.grab()
        if captured_client != guard.client:
            guard.reason = "Roblox client changed during capture"
            guard.check()
        stamp = time.monotonic()
        cursor = capture.windows.cursor(guard.client)
        result, minimap, _ = pipeline.process(frame, stamp, text, cursor=cursor)
        return frame, result, minimap

    report["framing"] = []
    report["camera_mode"] = "bounded zoom and pitch" if frame_camera else "default"
    report["camera_actions"] = []
    frame, result, _ = read()
    if result.state.name != "PRE_MATCH_START" and (frame_camera or result.state.name != "ACTIVE_MATCH"):
        raise TrialStopped("Start this trial in Planet Greenie Act 2 Normal pre-match")
    if frame_camera:
        sender.move((round(.59*guard.client.width), round(.53*guard.client.height)))
        for _ in range(8):
            frame, result, _ = read()
            if result.state.name != "PRE_MATCH_START":
                break
            report["framing"].append(framing_quality(frame))
            if (len(report["framing"]) >= 4 and
                    abs(report["framing"][-1]["score"]-report["framing"][-3]["score"]) < .012 and
                    report["framing"][-1]["score"] > .20):
                break
            sender.zoom_out()
            report["camera_actions"].append("zoom-out-detent")
            guard.wait(.26)

        def look():
            frame, result, _ = read()
            quality = framing_quality(frame)
            report["framing"].append(quality)
            return quality

        def turn(pitch):
            _, result, _ = read()
            if result.state.name != "PRE_MATCH_START":
                raise TrialStopped("Pre-match ended during framing")
            sender.pitch(pitch)
            report["camera_actions"].append({"pitch_cursor_px": pitch})
            guard.wait(.27)

        if result.state.name == "PRE_MATCH_START":
            improve_framing(look, turn)
    deadline = time.monotonic()+32
    while time.monotonic() < deadline:
        frame, result, minimap = read()
        if result.state.name == "ACTIVE_MATCH":
            break
        guard.wait(.14)
    else:
        raise TrialStopped("The match did not start in time")
    ocr = OCR()
    report["hud_checks"] = []
    for _ in range(3):
        hud = ocr.read(frame, {"hud": OCR_REGIONS["hud"], "hotbar": (.318, .867, .374, .965)})
        frame, result, minimap = read(hud)
        act = result.fields.get("act")
        chapter = result.fields.get("chapter", "").casefold()
        slot = ("Joan" in result.fields.get("observed_units", [])
                and bool(re.search(r"\b250\s*[¥￥yY]", hud.get("hotbar", ""))))
        report["hud_checks"].append((result.state.name, chapter, act, slot))
        if result.state.name == "ACTIVE_MATCH" and chapter == "planet greenie" and act == 2 and slot:
            break
        guard.wait(.18)
    else:
        raise TrialStopped("Active Act 2 and slot-1 250-yen Joan could not both be verified")
    cost = 250
    before = snapshot(result, minimap)
    if before.get("currency", -1) < cost or before["upgrade_visible"]:
        raise TrialStopped("Insufficient verified yen or an upgrade panel is already open")
    if any(item.name in {"UNIT_PLACEMENT_PREVIEW", "CHAT_OPEN", "UNEXPECTED_POPUP"} for item in result.overlays):
        raise TrialStopped("Another overlay is already open")
    started = time.perf_counter()
    plan = placement_plan(frame, reference, fit, geometry,
                          units=minimap.markers["units"] if minimap else ())
    report["processing_ms"] = round((time.perf_counter()-started)*1000, 1)
    report["before_selection"] = before
    report.update(summarize_plan(plan))
    if not plan:
        raise TrialStopped("No supported placement candidate")
    if read()[1].state.name != "ACTIVE_MATCH":
        raise TrialStopped("Match state changed while planning")
    # The preview probe compares against the most recent non-preview frame.
    sender.move(plan.corrections[0])
    _, selected_state, _ = read()
    if (selected_state.state.name != "ACTIVE_MATCH" or any(
            item.name in {"UNIT_PLACEMENT_PREVIEW", "CHAT_OPEN", "UNEXPECTED_POPUP", "UNIT_UPGRADE_MENU"}
            for item in selected_state.overlays)):
        raise TrialStopped("Match or overlay changed before hotbar selection")
    sender.slot_one()
    report["selection"] = "slot-1 hotbar click"
    guard.wait(.28)
    latest = {}
    report["previews"] = []

    def inspect(point):
        nonlocal latest
        sender.move(point)
        guard.wait(.12)
        frame, result, minimap = read()
        if result.state.name != "ACTIVE_MATCH":
            raise TrialStopped("Match state changed during placement preview")
        if any(item.name in {"CHAT_OPEN", "UNEXPECTED_POPUP", "UNIT_UPGRADE_MENU"} for item in result.overlays):
            raise TrialStopped("Unexpected overlay during preview")
        latest = snapshot(result, minimap)
        reading = result.fields.get("placement_validity", "unknown")
        report["previews"].append((point, reading))
        if len(report["previews"]) == 1:
            evidence_path = ROOT/"diagnostics"/f"placement-preview-{time.time_ns()}.jpg"
            save_image(evidence_path, redact(frame, result.overlays))
            report["preview_image"] = str(evidence_path)
        return reading

    for _ in range(3):
        inspect(plan.corrections[0])
        if "placement_validity" in latest:
            break
    else:
        raise TrialStopped("No placement preview appeared after hotbar selection")

    point, _ = choose_preview(plan, inspect)
    if point is None:
        if "placement_validity" in latest:
            sender.cancel_preview()
        raise TrialStopped("No nearby point had two valid previews")
    if latest.get("currency", -1) < cost:
        sender.cancel_preview()
        raise TrialStopped("Currency no longer verified")
    report["corrected"] = point
    report["click_attempted"] = True
    sender.place_once(point)
    report["click_sent"] = True
    for _ in range(9):
        guard.wait(.17)
        _, result, minimap = read()
        okay, cues = verify_placement(latest, snapshot(result, minimap), cost)
        report["verification"] = cues
        if okay:
            report["verified"] = True
            return
    raise TrialStopped("Placement click was sent but could not be verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--drill", choices=("f8", "focus"))
    mode.add_argument("--live", action="store_true")
    parser.add_argument("--arm-one-placement", action="store_true")
    parser.add_argument("--frame-camera", action="store_true")
    args = parser.parse_args()
    if args.live and not args.arm_one_placement:
        parser.error("Live runs require --arm-one-placement")
    if not args.live and (args.arm_one_placement or args.frame_camera):
        parser.error("Live action options require --live")
    if not (args.live or args.drill):
        report = offline()
        target = ROOT/"diagnostics/stage-1-5-offline.json"
    else:
        target = ROOT/"diagnostics"/f"stage-1-5-{time.time_ns()}.json"
        report = {"mode": args.drill or "live", "verified": False, "click_attempted": False}
        capture = Capture()
        try:
            deadline = time.monotonic()+15
            while True:
                try:
                    _, client = capture.grab()
                    break
                except Unavailable:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.15)
            guard = Guard(capture.windows, client)
            with guard.monitor():
                if args.drill:
                    print("Guard armed with no input sender. Trigger the requested stop now.", flush=True)
                    try:
                        guard.wait(20)
                    except TrialStopped as error:
                        report["stop"] = str(error)
                        report["verified"] = (str(error).startswith("F8") if args.drill == "f8"
                                              else "focus" in str(error))
                    else:
                        report["stop"] = "No stop observed"
                else:
                    live(capture, guard, report, args.frame_camera)
        except (TrialStopped, Unavailable, OSError, ValueError) as error:
            report["stop"] = str(error)
        finally:
            capture.close()
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(target)
    if args.live or args.drill:
        print(json.dumps(report, indent=2))
        return 0 if report["verified"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

