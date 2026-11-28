"""Offline benchmark and explicitly armed Act 2 normalization/deployment trial."""
import argparse
import json
import math
import re
import time
import unicodedata

import cv2
import numpy as np

from src.capture import Capture, Unavailable
from src.images import ROOT, read_image
from src.minimap import Minimap
from src.perception import OCR_REGIONS, parse_fields, scaled
from src.registration import Registration, register_ground, select_ground_registration
from src.trial import ground_image, placement_plan
from src.trial_input import Guard, TrialStopped
from tools.compare_registration import errors
from tools.input_validation import (CandidateChanged, PlacementUnfilled, SLOT_READ, StrategicCoverageUnverified,
                                    UpgradeUnverified, Validation, ZoomUnverified)
from tools.placement_trial import inputs, settings, summarize_plan


RESET_RUNS = ("1795811237427138500", "1795811449492669100")
ROAD_BEND = np.array([65., 170.])
CANONICAL = ROAD_BEND + [4.25, -1.81]
LANDMARKS = [(1206, 289), (1109, 328), (1360, 418), (1392, 399), (1311, 255), (1263, 216)]
MOVEMENT = {"W": 0x11, "D": 0x20, "S": 0x1f, "A": 0x1e}
ZOOM_OUT = 8
COORD_LIMIT = 18.
MATCH_STATES = ("PRE_MATCH_START", "ACTIVE_MATCH")
START_TRANSITIONS = {"UNKNOWN", "MATCH_LOADING", "MATCH_CONFIRMATION"}
VOTE_REGION = (.32, .035, .69, .24)
PREVIEW_PROBE = (.73, .845)


def saved_reset(run):
    directory = ROOT/"diagnostics"/f"input-validation-place-auto-{run}"
    return read_image(next(directory.glob("*-zoom_out-08.png")))


def avatar_ground(frame, minimap, geometry):
    """Read the nearby white chevron in the cached, road-anchored map plane."""
    observed = minimap.observe(frame, geometry)
    if observed is None or not observed.cached:
        return None
    gray = cv2.cvtColor(observed.image, cv2.COLOR_BGR2GRAY)
    binary = cv2.inRange(gray, 185, 255)
    _, _, stats, centers = cv2.connectedComponentsWithStats(binary)
    candidates = [center for (_, _, w, h, area), center in zip(stats[1:], centers[1:])
                  if 6 <= w <= 17 and 5 <= h <= 15 and 24 <= area <= 100
                  and np.linalg.norm(center-CANONICAL) <= COORD_LIMIT]
    return candidates[0] if len(candidates) == 1 else None


def landmark_positions(reference, current):
    """Match independent flat-ground patches for scoring, never for control."""
    if reference.shape != current.shape or reference.shape[:2] != (1080, 1920):
        return {}
    a, b = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (reference, current)]
    radius = 18
    found = {}
    for index, (x, y) in enumerate(LANDMARKS):
        left, top = max(0, x-280), max(120, y-150)
        patch = a[y-radius:y+radius+1, x-radius:x+radius+1]
        scores = cv2.matchTemplate(b[top:y+150, left:x+280], patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, location = cv2.minMaxLoc(scores)
        cv2.circle(scores, location, 24, -1., -1)
        if best >= .82 and best - scores.max() >= .045:
            found[index] = (left+location[0]+radius, top+location[1]+radius)
    return found


def transfer_error(matches, keys):
    return errors(np.asarray([LANDMARKS[k] for k in keys]), np.asarray([matches[k] for k in keys])) if len(keys) >= 3 else None


def next_movement(position, responses):
    """Choose the single measured key pulse with the best predicted improvement."""
    offset = CANONICAL - position
    choices = [(float(np.linalg.norm(offset-delta)), key) for key, delta in responses.items()]
    remaining, key = min(choices)
    return key if remaining + .35 < np.linalg.norm(offset) else None


def hotbar(unit):
    offset = (unit["slot"]-1)*.06175
    return ((.346+offset, .913), (.316+offset, .867, .374+offset, .967),
            (.316+offset, .835, .374+offset, .888))


def native_restrictions(frame, padding_px=32):
    """Use terrain painted red while the ghost is parked away from the ground."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    blocked = (cv2.inRange(hsv, (0, 155, 185), (13, 255, 255))
               | cv2.inRange(hsv, (163, 155, 185), (179, 255, 255)))
    h, w = blocked.shape
    blocked[:round(.18*h)] = 0
    blocked[round(.81*h):] = 0
    erode_size = max(3, round(h*5/1080)) | 1
    blocked = cv2.morphologyEx(blocked, cv2.MORPH_OPEN, np.ones((erode_size, erode_size), np.uint8))
    if cv2.countNonZero(blocked) < .008*w*h:
        return None
    diameter = 2*round(padding_px*h/1080)+1
    return cv2.dilate(blocked, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter)))


def placement_exclusion(scene, occupied, unit, road_margin, native=None, *, ground=None):
    road, floor = ground if ground is not None else ground_image(scene)
    scale = road.shape[0]/1080
    footprint = max(1, round(unit.get("footprint_radius_px_at_1080p", 14)*scale))
    clearance = max(0, round(road_margin*scale))
    road_and_hills = road if native is None else road | native
    # Tests for the entire footprint. Close small texture gaps before treating
    # the edges of the proposed blue floor as potential obstacles.
    obstacle = cv2.bitwise_not(cv2.morphologyEx(floor, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)))
    obstacle = cv2.dilate(obstacle, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*footprint+1,)*2))
    reach = footprint + clearance
    blocked = cv2.dilate(road_and_hills, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*reach+1,)*2))
    for point in occupied:
        cv2.circle(blocked, point, max(1, round(55*scale))+footprint, 255, -1)
    return blocked | obstacle


def matching_route(route, reference):
    if route is None or not route.ordered or not route.path:
        return False
    for a, b in ((route.path, reference.path), (reference.path, route.path)):
        source, target = np.asarray(a), np.asarray(b)
        if any(np.linalg.norm(source[i]-target[i]) > 6 for i in (0, -1)):
            return False
        mask = np.full_like(reference.image[:, :, 0], 255)
        cv2.polylines(mask, [target.astype(np.int32)], False, 0, 1)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        if np.max(distance[source[:, 1], source[:, 0]]) > 6:
            return False
    return True


def countdown_seconds(text):
    value = re.search(r"starts\s*in\s*[:：]?\s*(\d+)\b", text, re.I)
    return int(value[1]) if value else None


def ground_view_changed(before, after):
    if before.shape != after.shape:
        return True
    h, w = before.shape[:2]
    # A static part of the world, outside the countdown, avatar, and hotbar.
    area = (slice(round(.29*h), round(.60*h), 4), slice(round(.56*w), round(.77*w), 4))
    return bool(np.median(cv2.absdiff(before[area], after[area])) >= 13)


def plans_for_unit(scene, reference, fit, geometry, registration, occupied, restricted=None):
    rejected = []
    for _ in range(3):
        plan = placement_plan(scene, reference, fit, geometry, occupied=occupied, avoid_hud=True,
                              rejected=rejected, registration=registration, restricted=restricted)
        if plan is None:
            return
        yield plan
        rejected.append(plan.point)


def preview_candidates(plans, restricted, *, clearance=None):
    points = list(dict.fromkeys(plan.corrections[index] for index in range(3) for plan in plans
                                if index < len(plan.corrections)))
    if restricted is not None:
        if clearance is None:
            clearance = cv2.distanceTransform((restricted == 0).astype(np.uint8), cv2.DIST_L2, 5)
        # Prefer clear sites before border sites. Keep plan order within each band.
        extra_margin = 16 * restricted.shape[0]/1080
        points.sort(key=lambda point: clearance[point[1], point[0]] < extra_margin)
    return points


def offline():
    _, reference, fit, geometry = inputs()
    map_reader = Minimap()
    first, second = map(saved_reset, RESET_RUNS)
    config = settings()
    rows = []
    for current in (first, second):
        started = time.perf_counter()
        position = avatar_ground(current, map_reader, geometry)
        matches = landmark_positions(first, current)
        registration = select_ground_registration(
            register_ground(reference, current, fit.project(geometry.corners)*fit.viewport), current.shape)
        occupied, proposals = [], []
        for unit in config["loadout"]:
            blocked = placement_exclusion(current, occupied, unit, config["road_clearance_px_at_1080p"])
            plans = list(plans_for_unit(current, reference, fit, geometry, registration, occupied, blocked))
            proposals.append([summarize_plan(plan) for plan in plans])
            if not plans:
                break
            occupied.append(plans[0].point)
        rows.append({
            "marker": position.tolist() if position is not None else None,
            "displacement_map_px": round(float(np.linalg.norm(position-CANONICAL)), 2) if position is not None else None,
            "matched_holdouts": matches, "unregistered_transfer": transfer_error(matches, sorted(matches)),
            "registration": {"accepted": registration.accepted, "inliers": registration.inliers,
                             "reason": registration.reason},
            "proposals": proposals, "processing_ms": round((time.perf_counter()-started)*1000, 1),
        })
    return {"canonical_map_px": CANONICAL.tolist(), "road_corner_map_px": ROAD_BEND.tolist(), "matches": rows}


class UnitDeferred(TrialStopped):
    """A unit can wait for the next wave without risking a duplicate purchase."""


class DeploymentTrial(Validation):
    neutral_placement_frame = None
    search_deadline = None
    starting_transition = False
    prefer_best_position = False
    hover_wait = .24

    def frame(self, label=None, expected=None):
        if self.neutral_placement_frame is not None:
            self.detector.placement_baseline = self.neutral_placement_frame
        sample = super().frame(label, expected)
        if self.starting_transition and sample[1].state.name in START_TRANSITIONS:
            started = time.monotonic()
            while sample[1].state.name in START_TRANSITIONS and time.monotonic()-started < 6:
                self.guard.wait(.12)
                sample = super().frame(expected=expected)
            self.log["pre_round"].setdefault("transition_wait_ms", []).append(
                round((time.monotonic()-started)*1000, 1))
        return sample

    def active(self, label=None, point=None, *, states=("ACTIVE_MATCH",)):
        frame, result, cursor = self.frame(label, point)
        if result.state.name not in states or any(
                item.name in {"CHAT_OPEN", "UNEXPECTED_POPUP"} for item in result.overlays):
            raise TrialStopped("Expected unobstructed match state required")
        return frame, result, cursor

    def initialize(self, baseline, reference, fit, cached_geometry, config, normalize, zoom_control):
        started = time.monotonic()
        minimap = Minimap()
        frame, result, _ = self.active("initialization-start", states=MATCH_STATES)
        geometry = cached_geometry
        deadline = None
        verified_hotbar = None
        report = self.log["pre_round"] = {"vote_sent": False, "started_in": result.state.name}
        if result.state.name == "PRE_MATCH_START":
            regions = {"vote": VOTE_REGION}
            if self.match_hotbar_required:
                regions["hotbar"] = SLOT_READ
            words = self.read_text(frame, regions)
            remaining = countdown_seconds(words.get("vote", ""))
            extracted = minimap.analyze(frame)
            report["route_verified"] = matching_route(extracted, cached_geometry)
            report["countdown_at_capture"] = remaining
            if report["route_verified"]:
                geometry = extracted
            if report["route_verified"] and remaining is not None:
                deadline = started + remaining
                if time.monotonic()+4 < deadline:
                    if self.match_hotbar_required:
                        verified_hotbar = words.get("hotbar", "")
                        self.hud = {"hotbar": verified_hotbar}
                        self.verify_slot(self.frame("pre-round-slot-check")[1])
                        self.hud = {}
                    self.starting_transition = True
                else:
                    deadline = None
        timings = report["timings_ms"] = {"route_and_countdown": round((time.monotonic()-started)*1000, 1)}
        states = MATCH_STATES if deadline is not None else ("ACTIVE_MATCH",)
        if deadline is None:
            self.check_match()
        reset_started = time.monotonic()
        if deadline is None:
            report["camera_reset_deferred"] = "Using the active view for early deployment"
        else:
            try:
                self.reset_camera(ZOOM_OUT, states=states, control=zoom_control)
            except ZoomUnverified as error:
                if zoom_control != "keys":
                    raise
                report["zoom_fallback_reason"] = str(error)
                self.ensure_unselected(states=states)
                self.log["interactions"].append({"action": "wheel-zoom-fallback-prime", "wheel_delta": -120})
                self.sender.zoom_out()
                self.guard.wait(.28)
                self.reset_camera(ZOOM_OUT, states=states)
        timings["camera_reset"] = round((time.monotonic()-reset_started)*1000, 1)
        normalize_started = time.monotonic()
        calibration_until = min(deadline-1.2, started+13.) if deadline is not None else normalize_started
        scene = self.normalize(baseline, minimap, geometry, normalize and deadline is not None,
                               states=states, deadline=calibration_until)
        timings["position_normalization"] = round((time.monotonic()-normalize_started)*1000, 1)
        road_margin = config.get("road_clearance_px_at_1080p", 18)
        first_unit = config["loadout"][0]

        def prepare(frame):
            prepare_started = time.monotonic()
            registration = Registration(reason="prioritized verified screen-road proposals")
            exclusion = placement_exclusion(frame, [], first_unit, road_margin)
            plans = list(plans_for_unit(frame, reference, fit, geometry, registration, [], exclusion))
            if not plans and time.monotonic()+1.5 < calibration_until:
                measured = time.monotonic()
                registration = select_ground_registration(register_ground(
                    reference, frame, fit.project(geometry.corners)*fit.viewport), frame.shape)
                timings["registration"] = round((time.monotonic()-measured)*1000, 1)
                plans = list(plans_for_unit(frame, reference, fit, geometry, registration, [], exclusion))
            timings["planning"] = round((time.monotonic()-prepare_started)*1000, 1)
            return registration, plans

        registration, initial_plans = prepare(scene)
        report.update(candidate_count=len(preview_candidates(initial_plans, None)),
                      registration_accepted=bool(registration.accepted),
                      registration_reason=registration.reason,
                      initialization_ms=round((time.monotonic()-started)*1000, 1))
        frame, result, _ = self.frame("initialization-ready")
        finished = result.state.name
        starting = deadline is not None and finished in START_TRANSITIONS
        if (finished not in MATCH_STATES and not starting) or any(
                overlay.name in {"CHAT_OPEN", "UNEXPECTED_POPUP"} for overlay in result.overlays):
            raise TrialStopped("Expected unobstructed match state required")
        report["finished_in"] = result.state.name
        if (deadline is not None and result.state.name == "PRE_MATCH_START"
                and initial_plans and time.monotonic()+2 < deadline):
            self.vote_yes(frame)
        if deadline is not None:
            handoff = time.monotonic()
            self.check_match(verified_hotbar=verified_hotbar)
            self.starting_transition = False
            timings["active_handoff"] = round((time.monotonic()-handoff)*1000, 1)
            current, _, _ = self.active("deployment-ready")
            if ground_view_changed(scene, current):
                scene = current
                registration, initial_plans = prepare(scene)
                report["replanned_after_view_change"] = True
        return scene, geometry, registration, initial_plans

    def vote_yes(self, frame):
        words = self.read_text(frame, {"vote": VOTE_REGION}).get("vote", "")
        remaining = countdown_seconds(words)
        _, result, _ = self.active("start-vote-check", states=MATCH_STATES)
        buttons = result.state.buttons
        if (result.state.name != "PRE_MATCH_START" or remaining is None or remaining <= 2
                or not re.search(r"(?m)^\s*yes\s*$", words, re.I)
                or not re.search(r"(?m)^\s*no\s*$", words, re.I)
                or not re.search(r"\b0\s*/\s*\d+\b", words)
                or not {"yes", "no"} <= buttons.keys()):
            return
        left, top, right, bottom = buttons["yes"]["bbox"]
        point = self.pixels(((left+right)/2, (top+bottom)/2))
        self.move(point, "start-vote-target")
        _, result, _ = self.active("start-vote-before", point, states=MATCH_STATES)
        if (result.state.name != "PRE_MATCH_START"
                or result.state.buttons.get("yes", {}).get("bbox") != buttons["yes"]["bbox"]):
            return
        self.click("start-vote-yes", point, .10)
        self.log["pre_round"]["vote_sent"] = True
        self.frame("start-vote-after", point)

    def normalize(self, baseline, minimap, geometry, enabled, *, states=("ACTIVE_MATCH",), deadline=None):
        report = self.log["normalization"] = {"enabled": enabled, "pulses": []}
        first, _, _ = self.active("position-before", states=states)
        position = avatar_ground(first, minimap, geometry)
        self.guard.wait(.12)
        confirm = avatar_ground(self.active(states=states)[0], minimap, geometry)
        if position is None or confirm is None or np.linalg.norm(position-confirm) > 1.8:
            report["stop"] = "No stable, unambiguous minimap chevron"
            return first
        report["before_map_px"] = position.tolist()
        best = position
        responses = {}
        after = first
        for step in range(8 if enabled else 0):
            distance = np.linalg.norm(position-CANONICAL)
            if distance <= (4 if self.prefer_best_position else 3):
                break
            if deadline is not None and time.monotonic() + (2.3 if self.prefer_best_position else 1.3) >= deadline:
                report["stop"] = "Countdown budget exhausted before another movement pulse"
                break
            key = ("W", "D")[step] if step < 2 else next_movement(position, responses)
            if key is None:
                report["stop"] = "Measured pulses offer no reliable improvement"
                break
            self.active(f"movement-{step}-before", states=states)
            self.key_press(f"movement-{key}", ord(key), .12, MOVEMENT[key])
            self.guard.wait(.30)
            after, _, _ = self.active(f"movement-{step}-after", states=states)
            updated = avatar_ground(after, minimap, geometry)
            confirm = avatar_ground(self.active(states=states)[0], minimap, geometry)
            row = {"key": key, "from_map_px": position.tolist()}
            report["pulses"].append(row)
            if updated is None or confirm is None or np.linalg.norm(updated-confirm) > 1.8:
                raise TrialStopped("Movement ended with an ambiguous position")
            row["to_map_px"] = updated.tolist()
            delta = updated-position
            position = updated
            if np.linalg.norm(position-CANONICAL) < np.linalg.norm(best-CANONICAL):
                best = position
            if not .8 <= np.linalg.norm(delta) <= 7:
                report["stop"] = "Pulse displacement unavailable or outside its expected bound"
                break
            opposite = dict(zip("WDSA", "SAWD"))[key]
            responses.update({key: delta, opposite: -delta})
            if self.prefer_best_position and np.linalg.norm(position-CANONICAL) > distance+.5:
                if deadline is None or time.monotonic()+.9 < deadline:
                    self.active("normalization-reverse-before", states=states)
                    self.key_press(f"movement-{opposite}-reverse", ord(opposite), .12, MOVEMENT[opposite])
                    self.guard.wait(.30)
                    after, _, _ = self.active("normalization-reverse-after", states=states)
                    reversed_position = avatar_ground(after, minimap, geometry)
                    if reversed_position is not None:
                        position = reversed_position
                        row["reversed_to_map_px"] = position.tolist()
                        if np.linalg.norm(position-CANONICAL) < np.linalg.norm(best-CANONICAL):
                            best = position
                    else:
                        report["final_position_unverified"] = True
                report["stop"] = "Movement increased displacement"
                break
        report["best_map_px"] = best.tolist()
        report["after_map_px"] = position.tolist()
        report["before_displacement_map_px"] = float(np.linalg.norm(report["before_map_px"]-CANONICAL))
        report["after_displacement_map_px"] = float(np.linalg.norm(position-CANONICAL))
        before, final = landmark_positions(baseline, first), landmark_positions(baseline, after)
        shared = sorted(before.keys() & final.keys())
        report.update(held_out_indices=shared, unregistered_before=transfer_error(before, shared),
                      unregistered_after=transfer_error(final, shared))
        return after

    def select_unit(self, unit, label, *, preserve_baseline=False):
        tile, region, _ = hotbar(unit)
        point = self.pixels(tile)
        frame, result, _ = self.active(f"{label}-slot-check")
        if preserve_baseline:
            if any(item.name in {"UNIT_PLACEMENT_PREVIEW", "UNIT_UPGRADE_MENU"} for item in result.overlays):
                raise TrialStopped("Need a neutral frame before opening the next placement preview")
            # The ghost can appear before its hints. Keep the neutral frame so
            # those early frames cannot replace the color-difference baseline.
            self.neutral_placement_frame = scaled(frame)
            self.neutral_source_frame = frame
            self.log.setdefault("placement_baselines", []).append(
                {"unit": unit["unit"], "capture": self.log["captures"][-1]["image"]})
        text = self.hotbar_text(unit, frame, region)
        if (not re.search(rf"(?<!\w){re.escape(unit['unit'])}(?!\w)", text, re.I)
                or not re.search(rf"(?<!\d){unit['placement_cost']}(?!\d)", text)):
            if preserve_baseline:
                raise UnitDeferred("slot-identity-unverified")
            raise TrialStopped(f"Could not confirm {unit['unit']} and its cost in slot {unit['slot']}")
        if preserve_baseline:
            slot = unit["slot"]
            probe = self.pixels(PREVIEW_PROBE)
            self.move(probe, f"{label}-key-probe")
            self.key_press(f"{label}-key-{slot}", ord(str(slot)), .12, slot+1)
            preview, readings = self.collect_preview(f"{label}-key-preview", .65, expected=probe)
            self.log.setdefault("key_selection", []).append(
                {"slot": slot, "unit": unit["unit"], "readings": readings, "verified": preview is not None})
            if preview is not None:
                return self.selected_frame(f"{label}-key-selected", probe)
            self.cancel()
        self.move(point, f"{label}-slot")
        offset = tile[0]-.346
        tooltip = (.29+offset, .666, .407+offset, .79)
        hover = {"unit": unit["unit"], "purpose": label, "attempts": []}
        self.log.setdefault("hotbar_hover", []).append(hover)
        for method in ("absolute", "relative-nudge", "legacy"):
            if method == "relative-nudge" and not self.nudge_pointer(point):
                continue
            if method == "legacy":
                # A different delivery path is useful only if it changes the game's hover.
                self.move(self.pixels((tile[0], .836)), f"{label}-legacy-approach", legacy=True)
                self.move(point, f"{label}-legacy-tile", legacy=True)
            self.guard.wait(self.hover_wait)
            frame, _, cursor = self.active(f"{label}-hover-{method}", point)
            words = self.read_text(frame, {"hotbar": tooltip}).get("hotbar", "")
            words = " ".join(unicodedata.normalize("NFKC", words).split())
            detected = bool(re.search(rf"(?<!\w){re.escape(unit['unit'])}(?!\w)", words, re.I))
            hover["attempts"].append({"method": method, "visible": detected,
                                      "cursor_error_px": cursor["error_px"]})
            if detected:
                break
        else:
            if preserve_baseline:
                raise UnitDeferred("hotbar-hover-unverified")
            raise TrialStopped(f"Windows reached slot {unit['slot']} but Roblox hover stayed unverified")
        self.active(f"{label}-select-before", point)
        self.click(f"{label}-select", point, .12)
        return self.active(f"{label}-select-after", point)[0]

    def hotbar_text(self, unit, frame, region):
        return self.read_text(frame, {"hotbar": region}).get("hotbar", "")

    def selected_frame(self, label, point):
        return self.active(label, point)[0]

    def verify_deployment_count(self, unit, label, entry):
        self.select_unit(unit, f"{label}-count")
        probe = self.pixels(PREVIEW_PROBE)
        self.move(probe, f"{label}-count-read-only")
        proof, _ = self.collect_preview(f"{label}-count-preview", 1.5, expected=probe)
        frame, _, _ = self.active(f"{label}-count-after")
        entry["count_after"] = self.count(frame, hotbar(unit)[2], unit["placement_limit"])
        if proof is None:
            raise TrialStopped(f"{unit['unit']} count probe could not verify a synchronized preview")
        self.cancel()
        return {"intent": "read-only", "point": probe}

    def deploy(self, scene, reference, fit, geometry, loadout, registration, initial_plans, road_margin,
               *, interval_ms=250, timeout_seconds=12):
        if [(unit["slot"], unit["unit"], unit["placement_cost"]) for unit in loadout] != [
                (1, "Joan", 250), (2, "Shinobi", 350), (3, "Ghoul", 400)]:
            raise TrialStopped("Loadout differs from the approved trial scope")
        occupied = self.log.setdefault("occupied_points", [])
        completed = self.log.setdefault("completed_slots", [])
        reports = self.log["deployments"] = []
        for unit in loadout:
            if unit["slot"] in completed:
                raise TrialStopped("A completed slot cannot be deployed twice")
            self.try_deployment(unit, scene, reference, fit, geometry, registration, initial_plans,
                                occupied, reports, road_margin, interval_ms, timeout_seconds)
        pending = [unit for unit in loadout if unit["slot"] not in completed]
        self.enable_batch_upgrades(loadout, reports, leave_neutral=bool(pending))
        deferred_wave = max((row.get("wave") or 0 for row in reports if row["deployment_state"] == "deferred"), default=0)
        if pending and self.wait_for_retry_wave(deferred_wave):
            for unit in pending:
                self.try_deployment(unit, scene, reference, fit, geometry, registration, [],
                                    occupied, reports, road_margin, interval_ms, timeout_seconds)
            self.enable_batch_upgrades(loadout, reports)

    def try_deployment(self, unit, scene, reference, fit, geometry, registration, initial_plans,
                       occupied, reports, road_margin, interval_ms, timeout_seconds):
        try:
            self.deploy_unit(unit, scene, reference, fit, geometry, registration, initial_plans,
                             occupied, reports, road_margin, interval_ms, timeout_seconds)
        except (UnitDeferred, PlacementUnfilled) as error:
            self.search_deadline = None
            reports[-1]["deployment_state"] = "deferred"
            reports[-1]["deferred_reason"] = str(error)
            if str(error) == "candidate-search-timeout":
                reports[-1]["search_budget_exhausted"] = True
            self.neutral_placement_frame = None
            if reports[-1].get("search_phase") != "affordability-before-selection":
                self.cancel()
                reports[-1]["cancel_verified"] = True
        finally:
            self.search_deadline = None

    def wait_for_retry_wave(self, wave, seconds=15):
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            _, result, _ = self.frame()
            if result.state.name in {"VICTORY", "DEFEAT", "POST_MATCH_NAVIGATION", "DISCONNECTED"}:
                return False
            current = result.fields.get("wave")
            if result.state.name == "ACTIVE_MATCH" and current is not None and current > wave:
                return True
            self.guard.wait(.5)
        return False

    def deploy_unit(self, unit, scene, reference, fit, geometry, registration, initial_plans,
                    occupied, reports, road_margin, interval_ms, timeout_seconds):
        name = unit["unit"]
        label = name.lower()
        fields = self.active()[1].fields
        started = time.perf_counter()
        row = {"unit": name, "slot": unit["slot"], "previews": [], "recoveries": 0,
               "available_yen": fields.get("currency"), "wave": fields.get("wave"),
               "search_phase": "affordability-before-selection"}
        row.update(role=unit.get("role", "offensive"), terrain_category=unit.get("terrain", "ground"),
                   canonical_unit=unit.get("canonical_unit", unit["unit"]))
        if unit.get("farm_auto_upgrade"):
            row["farm_auto_upgrade"] = True
        reports.append(row)
        balance = row["available_yen"]
        if self.check_fresh_affordability and balance is not None and balance < unit["placement_cost"]:
            raise PlacementUnfilled("insufficient-funds-before-selection")
        row["search_phase"] = "selection"
        search_started = time.monotonic()
        self.search_deadline = search_started+getattr(self, "candidate_search_seconds", 30)
        selected = self.select_unit(unit, label, preserve_baseline=True)
        row["search_phase"] = "planning"
        native = native_restrictions(selected, padding_px=0)
        restricted = self.deployment_restrictions(scene, occupied, unit, road_margin, selected, native)
        for point in self.previous_rejections(unit, reports[:-1]):
            cv2.circle(restricted, tuple(point), max(1, round(20*restricted.shape[0]/1080)), 255, -1)
        plan_started = time.perf_counter()
        plans = self.deployment_plans(unit, scene, reference, fit, geometry, registration,
                                      initial_plans, occupied, restricted)
        row.update(plans=[summarize_plan(plan) for plan in plans],
                   restriction_overlay=native is not None,
                   planning_ms=round((time.perf_counter()-plan_started)*1000, 1))
        if not plans:
            raise UnitDeferred("candidate-exhaustion")
        _, _, count_region = hotbar(unit)
        clearance = cv2.distanceTransform((restricted == 0).astype(np.uint8), cv2.DIST_L2, 5)
        pending = self.order_candidates(unit, plans, restricted, clearance, registration)
        if not pending and getattr(self, "coverage_exhausted", False):
            raise UnitDeferred("strategic-zero-coverage")
        search_deadline = self.search_deadline
        hover_limit = getattr(self, "candidate_search_attempts", len(pending))
        if getattr(self, "strategic_search", False):
            row["candidate_shortlist"] = pending[:hover_limit]
        row["candidate_hovers"] = 0
        while pending and time.monotonic() < search_deadline and row["candidate_hovers"] < hover_limit:
            row["search_phase"] = "preview"
            x, y = point = pending.pop(0)
            if point in occupied or restricted[y, x]:
                row["previews"].append({"point": point, "outcome": "restricted-terrain"})
                continue
            row["candidate_hovers"] += 1
            cursor = self.move(point, f"{label}-proposal")
            preview, reads = self.collect_preview(f"{label}-preview", .65, await_valid=True, expected=point)
            evidence = {"point": point, "cursor_error_px": cursor["error_px"], "readings": reads,
                        "outcome": "incomplete", "terrain_category": row["terrain_category"]}
            row["previews"].append(evidence)
            if (preview is None and not row["recoveries"] and time.monotonic() < search_deadline
                    and self.nudge_pointer(point)):
                row["recoveries"] += 1
                preview, reads = self.collect_preview(f"{label}-after-nudge", .75, await_valid=True, expected=point)
                evidence["nudge_readings"] = reads
            evidence["outcome"] = preview or "unsynchronized"
            if time.monotonic() >= search_deadline:
                raise UnitDeferred("candidate-search-timeout")
            if preview == "valid":
                row["search_phase"] = "purchase-precheck"
                row["search_to_precheck_ms"] = round((time.monotonic()-search_started)*1000, 1)
                try:
                    entry = self.commit_unit(unit, point, count_region, interval_ms, timeout_seconds)
                except StrategicCoverageUnverified as error:
                    evidence.update(outcome="strategic-coverage-unverified", reason=str(error))
                except CandidateChanged as error:
                    evidence.update(outcome="lost-validity", reason=str(error))
                except PlacementUnfilled:
                    purchase = self.log.get("placement", {})
                    evidence["outcome"] = purchase.get("outcome", "purchase-timeout")
                    row["purchase_attempt"] = purchase
                    raise
                else:
                    evidence["outcome"] = "placed"
                    break
            self.record_preview(evidence, restricted.shape)
            if center := evidence.get("rejected_region"):
                pending = [site for site in pending
                           if math.dist(site, center) >= 65*restricted.shape[0]/1080]
            if preview is None:
                # No in-game cursor cue. More ground points cannot fix delivery.
                row["pointer_response"] = "no cursor-adjacent placement overlay"
                if getattr(self, "diverse_search", False):
                    pending = [site for site in pending if math.dist(site, point) >= 24*restricted.shape[0]/1080]
                    continue
                raise UnitDeferred("preview-unsynchronized")
            if getattr(self, "diverse_search", False):
                pending = [site for site in pending if math.dist(site, point) >= 24*restricted.shape[0]/1080]
            # Try a point farther from the exclusion edge when one is available.
            if not getattr(self, "strategic_search", False):
                pending.sort(key=lambda site: clearance[site[1], site[0]] <= clearance[y, x])
        else:
            outcomes = {p["outcome"] for p in row["previews"]}
            if time.monotonic() >= search_deadline:
                row["search_budget_exhausted"] = True
                raise UnitDeferred("candidate-search-timeout")
            if pending and row["candidate_hovers"] >= hover_limit:
                row["search_budget_exhausted"] = True
                raise UnitDeferred("candidate-hover-limit")
            if "invalid" in outcomes:
                raise UnitDeferred("preview-rejected")
            if row.get("pointer_response"):
                raise UnitDeferred("preview-unsynchronized")
            if "lost-validity" in outcomes:
                raise UnitDeferred("preview-lost-validity")
            raise UnitDeferred("preview-uncertain" if "unknown" in outcomes else "candidate-exhaustion")
        self.neutral_placement_frame = None
        self.search_deadline = None
        row["placement"] = entry
        row["deployment_state"] = "complete"
        self.finish_purchase(unit, label, entry, row)
        row["placement_ms"] = round((time.perf_counter()-started)*1000, 1)

    def restricted_ground(self, scene, occupied, unit, margin, native):
        return placement_exclusion(scene, occupied, unit, margin, native)

    def previous_rejections(self, unit, reports):
        return (sample["point"] for row in reports if row["slot"] == unit["slot"]
                for sample in row["previews"] if sample.get("outcome") in {"invalid", "unknown", "lost-validity"})

    def record_preview(self, sample, shape):
        pass

    def deployment_plans(self, unit, scene, reference, fit, geometry, registration, initial, occupied, restricted):
        plans = initial if not occupied else []
        if sum(not restricted[y, x] for x, y in preview_candidates(plans, restricted)) < 3:
            return list(plans_for_unit(scene, reference, fit, geometry, registration, occupied, restricted))
        return plans

    def finish_purchase(self, unit, label, entry, row):
        self.cancel()
        _, neutral, _ = self.active(f"{label}-cleanup")
        if any(item.name == "UNIT_UPGRADE_MENU" for item in neutral.overlays):
            row["count_probe"] = self.verify_deployment_count(unit, label, entry)

    def deployment_restrictions(self, scene, occupied, unit, road_margin, selected, native):
        return self.restricted_ground(scene, occupied, unit, road_margin, native)

    def order_candidates(self, unit, plans, restricted, clearance, registration):
        return preview_candidates(plans, restricted, clearance=clearance)

    def commit_unit(self, unit, point, count_region, interval_ms, timeout_seconds):
        return self.commit_placement(point, 120, cost=unit["placement_cost"], count_region=count_region,
                                     limit=unit["placement_limit"], slot=unit["slot"], interval_ms=interval_ms,
                                     timeout_seconds=timeout_seconds)

    def upgrade_target_mismatch(self, observed, row, loadout, label):
        raise TrialStopped(f"Opened {', '.join(sorted(observed))} instead of {row['unit']}")

    def enable_batch_upgrades(self, loadout, reports, *, leave_neutral=False):
        ready = [row for row in reports if row.get("placement", {}).get("verified") and not row.get("auto_attempted")]
        for index, row in enumerate(ready):
            label = row["unit"].lower()
            point = row["placement"]["point"]
            row["auto_attempted"] = True
            self.move(point, f"{label}-reopen")
            _, result, _ = self.active(f"{label}-reopen-before", point)
            if any(item.name in {"UNIT_PLACEMENT_PREVIEW", "UNIT_UPGRADE_MENU"} for item in result.overlays):
                raise TrialStopped("Expected neutral view before reopening a deployed unit")
            self.click(f"{label}-open-upgrade-panel", point, .12)
            frame, result, _ = self.active(f"{label}-reopen-after", point)
            if not any(item.name == "UNIT_UPGRADE_MENU" for item in result.overlays):
                row["auto_error"] = "Upgrade panel did not open at the verified point"
                self.cancel()
                continue
            header = self.read_text(frame, {"unit": (.005, .30, .298, .58)}).get("unit", "")
            observed = {unit["unit"] for unit in loadout
                        if re.search(rf"(?<!\w){re.escape(unit['unit'])}(?!\w)", header, re.I)}
            if observed and observed != {row["unit"]}:
                self.upgrade_target_mismatch(observed, row, loadout, label)
                continue
            row["auto_panel_identity"] = "OCR and placement point" if observed else "verified placement point"
            row["pre_auto_balance"] = result.fields.get("currency")
            try:
                self.auto(120)
            except UpgradeUnverified as error:
                row["auto_error"] = str(error)
            else:
                row["auto"] = self.log["auto"]
            _, result, _ = self.active(f"{label}-upgrade-finished")
            row["post_auto_balance"] = result.fields.get("currency")
            if leave_neutral or index < len(ready)-1:
                unit = next(unit for unit in loadout if unit["slot"] == row["slot"])
                self.finish_purchase(unit, f"{label}-upgrade", row["placement"],
                                     row.setdefault("upgrade_cleanup", {}))

    def monitor_combat(self, timeout_seconds=300):
        samples = self.log["combat"] = {"samples": [], "outcome": "observation-timeout"}
        deadline = time.monotonic()+timeout_seconds
        while time.monotonic() < deadline:
            frame, result, _ = self.frame()
            state = result.state.name
            if state in {"VICTORY", "DEFEAT", "POST_MATCH_NAVIGATION", "DISCONNECTED"}:
                samples["outcome"] = state
                self.frame("combat-outcome")
                return
            if state == "ACTIVE_MATCH":
                hud = self.read_text(frame, {"hud": OCR_REGIONS["hud"]})
                wave, balance = result.fields.get("wave"), result.fields.get("currency")
                health = parse_fields(hud).get("base_health")
                samples["samples"].append({"at": time.time(), "wave": wave, "currency": balance,
                                           "base_health": health})
                if wave is not None:
                    samples["highest_wave_seen"] = max(wave, samples.get("highest_wave_seen", 0))
                if balance is not None:
                    samples["peak_currency"] = max(balance, samples.get("peak_currency", 0))
                if health is not None:
                    samples["last_base_health"] = health
            self.guard.wait(1.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--zoom-control", choices=("keys", "wheel"), default="wheel")
    args = parser.parse_args()
    if args.live != args.arm or (args.normalize and not args.live):
        parser.error("Live trial requires --live --arm and explicit approval")
    if not args.live:
        report = offline()
        output = ROOT/"diagnostics/stage17-offline.json"
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(output)
        return 0

    baseline = saved_reset(RESET_RUNS[0])
    _, reference, fit, geometry = inputs()
    run = ROOT/"diagnostics"/f"stage17-live-{time.time_ns()}"
    run.mkdir(parents=True)
    started = time.perf_counter()
    report, capture = {}, None
    try:
        capture = Capture()
        _, client = capture.grab()
        guard = Guard(capture.windows, client)
        with guard.monitor():
            trial = DeploymentTrial(capture, guard, run, "place-auto")
            report = trial.log
            config = settings()
            scene, geometry, registration, initial = trial.initialize(
                baseline, reference, fit, geometry, config, args.normalize, args.zoom_control)
            report["initialization_ms"] = round((time.perf_counter()-started)*1000, 1)
            try:
                trial.deploy(scene, reference, fit, geometry, config["loadout"], registration, initial,
                             config.get("road_clearance_px_at_1080p", 18),
                             interval_ms=config.get("placement_retry_interval_ms", 250),
                             timeout_seconds=config.get("placement_retry_timeout_seconds", 12))
            finally:
                if report.get("completed_slots") and not guard.reason:
                    trial.monitor_combat()
    except (TrialStopped, Unavailable, OSError, ValueError) as error:
        report["stop"] = str(error)
    finally:
        if capture:
            capture.close()
        rows = report.get("deployments", [])
        report["summary"] = {
            "requested": 3,
            "ground_clicks": sum(row["action"] in {"one-ground-placement", "placement-attempt"}
                                 and bool(row.get("down_accepted"))
                                 for row in report.get("interactions", [])),
            "verified_placements": sum(bool(row.get("placement", {}).get("verified")) for row in rows),
            "completed_deployments": sum(row.get("deployment_state") == "complete" for row in rows),
            "verified_auto_upgrade": sum(bool(row.get("auto")) for row in rows),
        }
        (run/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(run)
    print(report.get("stop", "Stage 1.7 trial finished"))
    return int("stop" in report)


if __name__ == "__main__":
    raise SystemExit(main())
