"""Explicitly armed Planet Greenie story combat runner."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
import re
import time
import unicodedata

import cv2
import numpy as np

from src.capture import Capture, Unavailable
from src.combat_geometry import (archived_coverage, coverage_distance, preview_range_ellipse,
                                 reference_screen_range, static_landmarks)
from src.images import ROOT, read_image
from src.minimap import Minimap
from src.perception import OCR_REGIONS, parse_fields, scaled
from src.profiles import load_profile, save_profile
from src.registration import Registration, compose_minimap, project, register_ground, select_ground_registration
from src.trial import Plan, direct_bends, ground_image
from src.trial_input import Guard, TrialStopped, mouse
from tools.input_validation import PlacementUnfilled, StrategicCoverageUnverified, UpgradeUnverified
from tools.stage17 import (DeploymentTrial, PREVIEW_PROBE, RESET_RUNS, UnitDeferred, ground_view_changed, matching_route,
                           hotbar, inputs, placement_exclusion, plans_for_unit, preview_candidates,
                           saved_reset, settings)
from tools.story_progression import advance


TERMINAL = {"VICTORY", "DEFEAT", "POST_MATCH_NAVIGATION", "DISCONNECTED"}
PROFILE = ROOT/"profiles/planet-greenie-combat.json"
LEGACY_PROFILE = ROOT/"profiles/planet-greenie-act2-combat.json"
FIRST_PERSON_REFERENCES = (
    "stage2-live-1795849261511491500/06-reset-zoom_in-burst-2.png",
    "stage2-live-1795849392932304000/09-reset-zoom_in-burst-5.png",
)
CHAPTER = "Planet Greenie"
UPGRADE_RESERVE_UNVERIFIED = "deployment-reserve-unverified-before-toggle"


def active_route_matches(route, reference):
    if matching_route(route, reference):
        return True
    if route is None or not route.markers.get("base") or not reference.markers.get("base"):
        return False
    if math.dist(route.markers["base"], reference.markers["base"]) > 7:
        return False
    mask = route.masks.get("clean")
    if mask is None or not cv2.countNonZero(mask):
        return False
    expected = np.full_like(mask, 255)
    cv2.polylines(expected, [np.asarray(reference.path, np.int32)], False, 0, 1)
    to_observed = cv2.distanceTransform(255-mask, cv2.DIST_L2, 5)
    to_expected = cv2.distanceTransform(expected, cv2.DIST_L2, 5)
    return bool(np.mean(to_observed[expected == 0] <= 5) >= .93
                and np.mean(to_expected[mask != 0] <= 6) >= .90)


@lru_cache(maxsize=1)
def fx_glyph():
    return cv2.cvtColor(read_image(ROOT/"references/live-hud/fx-glyph.png"), cv2.COLOR_BGR2GRAY)


def read_fx_control(frame):
    """Locate FX and distinguish the toast-labeled bright and dim glyphs."""
    screen = cv2.cvtColor(scaled(frame), cv2.COLOR_BGR2GRAY)
    roi = screen[:34, 890:951]
    glyph = fx_glyph()
    _, confidence, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(roi, glyph, cv2.TM_CCOEFF_NORMED))
    evidence = {"glyph_center_normalized": None, "visual_state": "unknown",
                "glyph_confidence": round(confidence, 3)}
    if confidence >= .90:
        patch = roi[y:y+glyph.shape[0], x:x+glyph.shape[1]]
        dark, bright = np.percentile(patch, (50, 90))
        evidence.update(glyph_center_normalized=(round((890+x+glyph.shape[1]/2)/960, 4),
                                                 round((y+glyph.shape[0]/2)/540, 4)),
                        glyph_luminance=round(float(bright), 1))
        if dark <= 42 and 48 <= bright <= 100 and bright-dark >= 22:
            evidence["visual_state"] = "disabled"
        elif dark <= 42 and bright >= 165:
            evidence["visual_state"] = "enabled"
    return evidence


def locate_fx_control(frame):
    return read_fx_control(frame)["glyph_center_normalized"]


def zoom_view(frame):
    h, w = frame.shape[:2]
    return cv2.resize(frame[round(.24*h):round(.68*h), round(.32*w):round(.76*w)], (96, 64),
                      interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=1)
def first_person_references():
    paths = [ROOT/"diagnostics"/name for name in FIRST_PERSON_REFERENCES]
    return [zoom_view(read_image(path)) for path in paths if path.is_file()]


def known_first_person(frame):
    sample = zoom_view(frame)
    return any(float(cv2.absdiff(sample, reference).mean()) < 8 for reference in first_person_references())


def matches_camera_profile(frame, camera_profile):
    reference = archived_coverage(camera_profile)
    return (reference is not None and frame.shape == reference[0].shape
            and static_landmarks(reference[0], frame)["verified"]
            and (camera_profile == "overhead"
                 or float(cv2.absdiff(zoom_view(frame), zoom_view(reference[0])).mean()) < 16))


def elevated_restrictions(scene, road, native):
    """Extend broad restriction caps to a visible neutral cliff edge below them."""
    sides = np.zeros_like(road)
    if native is None:
        return sides
    scale = road.shape[0]/1080
    road_buffer = cv2.dilate(road, np.ones((max(3, round(15*scale)),)*2, np.uint8))
    caps = cv2.bitwise_and(native, cv2.bitwise_not(road_buffer))
    width = max(3, round(26*scale))
    caps = cv2.morphologyEx(caps, cv2.MORPH_OPEN, np.ones((max(3, round(12*scale)), width), np.uint8))
    edges = cv2.Canny(cv2.GaussianBlur(scene, (5, 5), 0), 25, 65)
    # A continuous horizontal edge gives a lower bound for the projected face.
    edges = cv2.dilate(edges, np.ones((max(3, round(7*scale)), 1), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(caps)
    strip = max(12, round(36*scale))
    for component, (x, y, w, h, _) in enumerate(stats[1:], 1):
        if not width <= w <= 200*scale or h < max(4, round(12*scale)):
            continue
        for left in range(x, x+w, strip):
            right = min(x+w, left+strip)
            cap = labels[y:y+h, left:right] == component
            columns = cap.any(axis=0)
            if columns.sum() < .7*(right-left):
                continue
            top = y+h-int(np.median(np.argmax(cap[::-1, columns], axis=0)))
            start = top+max(4, round(9*scale))
            stop = min(road.shape[0], top+round(82*scale))
            support = np.count_nonzero(edges[start:stop, left:right], axis=1)
            if support.size and support.max() >= .60*(right-left):
                bottom = start+int(np.argmax(support))
                sides[top:bottom+1, left:right] = 255
    return sides


def open_ground_plans(distance, restricted, occupied, clearance, *, candidate_mask=None):
    """Keep one high-clearance proposal per region alongside the bend plans."""
    if distance is None:
        return []
    h = restricted.shape[0]
    scale = h/1080
    cells = {}
    step = max(3, round(20*scale))
    region = max(1, round(100*scale))
    eligible = (restricted[::step, ::step] == 0) & (distance[::step, ::step] <= 185*scale)
    if candidate_mask is not None:
        eligible &= candidate_mask[::step, ::step] != 0
    for row, col in np.argwhere(eligible):
        point = (int(col)*step, int(row)*step)
        x, y = point
        spacing = min((math.dist(point, p) for p in occupied), default=region*2)
        score = (min(clearance[y, x], 36*scale) + .18*min(spacing, region*2)
                 - .18*abs(distance[y, x]-85*scale))
        key = x//region, y//region
        if key not in cells or score > cells[key][0]:
            cells[key] = (float(score), point)
    return [Plan(point, "open-ground-region", score, [point])
            for score, point in sorted(cells.values(), reverse=True)]


def native_hill_surfaces(selected, neutral):
    """Label the green build surfaces painted only while a hill unit is selected."""
    if selected.shape != neutral.shape:
        return None
    h, w = selected.shape[:2]
    green = cv2.inRange(cv2.cvtColor(selected, cv2.COLOR_BGR2HSV), (47, 210, 215), (76, 255, 255))
    green[cv2.absdiff(selected, neutral).max(axis=2) < 30] = 0
    green[:round(.18*h)] = green[round(.81*h):] = 0
    width = max(3, round(15*h/1080)) | 1
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((width, width), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(green)
    substantial = np.zeros(count, dtype=bool)
    substantial[1:] = stats[1:, cv2.CC_STAT_AREA] >= .001*h*w
    if not substantial.any():
        return None
    labels[~substantial[labels]] = 0
    return labels


def native_range_radius(image, neutral=None, *, expected_center=None, center_tolerance=None):
    """Read a corroborated blue range circle on the normalized minimap."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    unchanged = (cv2.absdiff(image, neutral).max(axis=2) < 12
                 if neutral is not None and neutral.shape == image.shape else None)
    candidates = []
    for hue in (90, 98):
        mask = cv2.inRange(hsv, (hue, 90, 110), (116, 255, 255))
        mask[:10] = mask[-10:] = 0
        mask[:, :10] = mask[:, -10:] = 0
        if unchanged is not None:
            mask[unchanged] = 0
            circles = cv2.HoughCircles(mask, cv2.HOUGH_GRADIENT, 1., 16, param1=65, param2=10,
                                       minRadius=8, maxRadius=42)
        else:
            circles = cv2.HoughCircles(mask, cv2.HOUGH_GRADIENT, 1.2, 20, param1=90, param2=20,
                                       minRadius=12, maxRadius=95)
        if circles is None:
            return None
        candidates.append(circles[0, :3])
    matches = []
    thick = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    angles = np.linspace(0, 2*np.pi, 48, endpoint=False)
    for x, y, radius in candidates[0]:
        for u, v, other in candidates[1]:
            if math.hypot(x-u, y-v) <= 4 and abs(radius-other) <= 4:
                center = ((float(x)+u)/2, (float(y)+v)/2)
                error = math.dist(center, expected_center) if expected_center is not None else 0
                if center_tolerance is not None and error > center_tolerance:
                    continue
                xx = np.rint(x+radius*np.cos(angles)).astype(int)
                yy = np.rint(y+radius*np.sin(angles)).astype(int)
                good = (xx >= 0) & (xx < mask.shape[1]) & (yy >= 0) & (yy < mask.shape[0])
                if np.count_nonzero(thick[yy[good], xx[good]]) >= 25:
                    matches.append((error, round(float((radius+other)/2), 1)))
    return min(matches, key=lambda match: match[0])[1] if matches else None


def ground_supported(samples, point, scale):
    return len(samples) >= 3 and cv2.pointPolygonTest(
        cv2.convexHull(np.asarray(samples, dtype=np.float32)), tuple(map(float, point)), True) >= 4*scale


def reproject_positions(previous, current, points, shape):
    if not previous.accepted or not current.accepted:
        return None
    h, w = shape[:2]
    scale = h/1080
    try:
        transfer = current.matrix @ np.linalg.inv(previous.matrix)
    except np.linalg.LinAlgError:
        return None
    projected = project(transfer, points)
    result = {}
    for old, new in zip(points, projected):
        if (not np.isfinite(new).all() or not (0 <= new[0] < w-1 and 0 <= new[1] < h-1)
                or not ground_supported(previous.current_points, old, scale)
                or not ground_supported(current.current_points, new, scale)):
            return None
        result[tuple(old)] = tuple(map(round, new))
    # Preserve independent footprints after reprojection.
    return result if len(result) == len(set(result.values())) else None


def strategic_scores(points, road, bends, occupied, height, radii=None, screen_to_map=None, route=None,
                     occupied_radii=None, perspective=True):
    """Estimate useful road coverage, with a perspective-aware screen fallback."""
    if not points or not len(road):
        return {}
    scale = height/1080
    if screen_to_map is None:
        path = np.asarray(road)
        origins = np.asarray(points)
        bends = np.asarray(bends).reshape(-1, 2)
        radii = radii or tuple(scale*r for r in (75, 115, 160))

        def distances(source, targets):
            if not perspective:
                return np.linalg.norm(targets-source, axis=1)
            delta = (targets-source)*[1, 1.55]
            depth = np.clip(.68+.60*(targets[:, 1]+source[1])/(2*height), .72, 1.22)
            return np.linalg.norm(delta, axis=1)/depth
    else:
        path = np.asarray(route, dtype=float)
        origins = project(screen_to_map, points)
        bends = project(screen_to_map, bends)

        def distances(source, targets):
            return np.linalg.norm(targets-source, axis=1)

        occupied = project(screen_to_map, occupied)

    support = np.zeros(len(path), dtype=float)
    typical_range = float(np.median(radii))
    for index, old in enumerate(occupied):
        old_range = occupied_radii[index] if occupied_radii else None
        support += np.maximum(0., 1-distances(old, path)/(old_range or typical_range*.85))
    weights = .62+.38/(1+support)
    cells = np.floor(path/(typical_range*.55)).astype(int)
    scores = {}
    for point, origin in zip(points, origins):
        distances_to_path = distances(origin, path)
        reach = np.mean([np.sqrt(np.maximum(0., 1-distances_to_path/radius)) for radius in radii], axis=0)
        covered = reach > .35
        breadth = len(np.unique(cells[covered], axis=0))
        bend = np.min(distances(origin, bends), initial=np.inf)
        scores[point] = (float(reach @ weights) + .7*min(breadth, 6)
                         + 1.5*max(0., 1-bend/typical_range))
    return scores


def confirmed_rejection(sample):
    reads = sample.get("nudge_readings", sample.get("readings", []))
    return (sample.get("outcome") == "invalid" and reads[-2:] == ["invalid", "invalid"]
            and sample.get("terrain_evidence", False))


class MatchFinished(TrialStopped):
    pass


def eligible_units(loadout, counts, retry_at):
    return [u for u in loadout if counts[u["slot"]] < u["run_limit"] and retry_at.get(u["slot"]) != math.inf]


def next_action(loadout, counts, rows, retry_at, balance, now, policy):
    """Favor first copies and reserve yen for expansion before enabling upgrades."""
    eligible = eligible_units(loadout, counts, retry_at)
    available = sorted((u for u in eligible if retry_at.get(u["slot"], 0) <= now),
                       key=lambda u: (counts[u["slot"]], -u.get("priority", 0), u["slot"]))
    affordable = [u for u in available if balance is None or balance >= u["placement_cost"]]
    if affordable:
        if not any(row.get("placement", {}).get("verified")
                   and row.get("role", "offensive") == "offensive" for row in rows):
            early = next((unit for unit in affordable if unit.get("role", "offensive") == "offensive"), None)
            if early is not None:
                return "deploy", early
        return "deploy", affordable[0]
    first_combat_copy_due = any(u.get("role", "offensive") != "farm" and not counts[u["slot"]] for u in eligible)
    upgrades = [row for row in rows if row.get("placement", {}).get("verified") and not row.get("auto_attempted")
                and (row.get("role", "offensive") == "offensive"
                     or (row.get("farm_auto_upgrade") and not first_combat_copy_due))]
    if upgrades:
        reserve = max((u["placement_cost"] for u in eligible), default=0) + policy["upgrade_reserve_yen"]
        can_spare = (not available and sum(counts.values()) >= policy["upgrade_after_units"]
                     and balance is not None and balance >= reserve
                     and now-max(upgrades[0]["placement"]["clicked_at"], retry_at.get("upgrade", 0))
                     >= policy["upgrade_wait_seconds"])
        if not eligible or can_spare:
            return "upgrade", upgrades[0]
    return "wait", None


def configured_loadout(config, cap, excluded=(), *, allow_empty=False):
    units = config["loadout"]
    slots = [unit["slot"] for unit in units]
    if any(slot not in range(1, 7) for slot in slots) or len(set(slots)) != len(slots):
        raise ValueError("Configure unique equipped slots from 1 to 6")
    equipped = [unit for unit in units if unit.get("enabled", True) and unit.get("unit")
                and unit["slot"] not in excluded]
    if not equipped and not allow_empty:
        raise ValueError("Enable at least one configured equipped slot")
    if any(unit["placement_cost"] <= 0 or unit["placement_limit"] <= 0 for unit in equipped):
        raise ValueError("Placement prices and limits must be positive")
    return [dict(unit, run_limit=min(cap or unit["placement_limit"], unit["placement_limit"]))
            for unit in sorted(equipped, key=lambda u: (-u.get("priority", 0), u["slot"]))]


@lru_cache(maxsize=1)
def unit_catalog():
    data = json.loads((ROOT/"config/unit_catalog.json").read_text(encoding="utf-8"))
    if data["version"] != 1:
        raise ValueError("Unsupported unit catalog version")
    index = json.loads((ROOT/"config/community_unit_index.json").read_text(encoding="utf-8"))
    if index["version"] != 1:
        raise ValueError("Unsupported community index version")
    entries = {}
    for values in index["rows"]:
        row = {key: value for key, value in zip(index["fields"], values, strict=True) if value is not None}
        category = row["terrain_reported"]
        if category in {"ground", "hill"}:
            row["terrain"] = category
        row["source"] = "community-index"
        entries[unit_name_key(row["name"])] = row
    curated_keys = set()
    for row in data["units"]:
        key = unit_name_key(row["name"])
        found = entries.get(key, {})
        conflicts = {field: found[field] for field in ("terrain", "placement_cost", "placement_limit")
                     if field in row and field in found and row[field] != found[field]}
        # A missing curated terrain is intentionally left dynamic.
        merged = (found | row) if "terrain" in row else ({k:v for k,v in found.items() if k != "terrain"} | row)
        if found:
            merged["secondary_source"] = found["source"]
        if conflicts:
            merged["conflicts"] = conflicts
        for name in (row["name"], *row.get("aliases", ())):
            key = unit_name_key(name)
            if key in curated_keys or (key in entries and name != row["name"]):
                raise ValueError(f"Ambiguous unit catalog name: {name}")
            curated_keys.add(key)
            entries[key] = merged
    return entries


def unit_name_key(name):
    return " ".join(name.casefold().split())


def terrain_category(unit):
    return unit.get("terrain", "ground")


def matching_hotbar_tile(before, after, region):
    """Check the portrait and name/price area separately across tile dimming."""
    if before.shape != after.shape:
        return False
    h, w = before.shape[:2]
    x1, y1, x2, y2 = (round(fraction*size) for fraction, size in zip(region, (w, h, w, h)))
    a, b = [cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY) for frame in (before, after)]
    if min(a.shape) < 20:
        return False
    sh, sw = a.shape
    label = np.s_[round(.56*sh):round(.94*sh), sw//2:-4]
    price = np.s_[round(.59*sh):round(.76*sh), round(.54*sw):-4]
    name = np.s_[round(.77*sh):round(.94*sh), sw//2:-4]
    return (a[label].std() >= 10 and b[label].std() >= 10
            and cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] >= .87
            and cv2.matchTemplate(a[label], b[label], cv2.TM_CCOEFF_NORMED)[0, 0] >= .94
            and cv2.matchTemplate(a[price], b[price], cv2.TM_CCOEFF_NORMED)[0, 0] >= .91
            and cv2.matchTemplate(a[name], b[name], cv2.TM_CCOEFF_NORMED)[0, 0] >= .94)


def read_slot_tile(text):
    lines = [line.strip() for line in unicodedata.normalize("NFKC", text).splitlines() if line.strip()]
    for index in range(len(lines)-2):
        if re.fullmatch(r"(?:lv|lvl|level)\.?", lines[index], re.I) and lines[index+1].isdigit():
            del lines[index+1]
            break
    names = [line for line in lines if re.search(r"[^\W\d_]", line)
             and not re.fullmatch(r"(?:lv|lvl|level)\.?\s*\d*", line, re.I)]
    prices = [int(match[1].replace(",", "")) for line in lines
              if (match := re.fullmatch(r"([0-9][0-9,]*)\s*[¥￥]?(?:\s*)", line))]
    if not names or len(prices) != 1 or prices[0] <= 0:
        return None
    name = " ".join(names)
    if name.count("(") == 1 and ")" not in name:
        indexed = unit_catalog().get(unit_name_key(name+")"))
        if indexed is not None and indexed.get("placement_cost") == prices[0]:
            return indexed["name"], prices[0]
        return None
    if len(names) == 1 or unit_name_key(name) in unit_catalog():
        return name, prices[0]
    return None


def read_count_pair(text):
    matches = {(int(n), int(m)) for n, m in re.findall(r"(?<!\d)(\d+)\s*/\s*(\d+)(?!\d)", text)}
    if len(matches) == 1:
        current, maximum = matches.pop()
        if 0 <= current <= maximum and maximum > 0:
            return current, maximum
    return None


def consistent_count_pair(reads):
    observed = [pair for pair in reads if pair is not None]
    if len(observed) >= 2 and all(pair == observed[0] for pair in observed):
        return observed[0]
    return None


def likely_unaffordable(shot, cost):
    before = shot["currency_before"]
    observations = shot["observations"]
    return (before is not None and before < cost and len(observations) >= 2 and
            all(sample["currency"] is not None and before <= sample["currency"] < cost
                and not sample["upgrade_panel"] for sample in observations))


def record_slot_attempt(slot, row, failures, retry_at, now, base_delay, quarantined=False):
    reason = row.get("deferred_reason")
    if not reason:
        failures.pop(slot, None)
        retry_at.pop(slot, None)
        return
    if quarantined:
        retry_at[slot] = math.inf
        return
    if reason.startswith("insufficient-funds"):
        delay = 1
    else:
        failures[slot] = failures.get(slot, 0)+1
        delay = min(72, base_delay*2**min(failures[slot]-1, 3))
    retry_at[slot] = now+delay
    row.update(retry_after_seconds=delay, consecutive_search_failures=failures.get(slot, 0))


def deployment_decisions(roster, counts, retry_at, balance, now, action, selected, deferrals):
    reasons = {}
    for row in roster:
        slot, price = row["slot"], row.get("placement_cost")
        status = row["status"]
        if status in {"unrecognized", "excluded"}:
            reasons[slot] = row.get("reason") or status
        elif status == "pending" and price is not None and balance is not None and balance < price:
            reasons[slot] = "count-probe-awaiting-funds"
        elif status != "enabled":
            reason = row.get("reason") or status
            reasons[slot] = ("count-probe-pending" if status == "pending" and reason == "awaiting-funds-for-count-probe"
                             else reason)
        elif counts[slot] >= row["target"]:
            reasons[slot] = "placement-limit-reached"
        elif retry_at.get(slot) == math.inf:
            reasons[slot] = "purchase-unresolved-slot-quarantined"
        elif action == "interface-recovery":
            reasons[slot] = "placement-preview-or-upgrade-panel-open"
        elif retry_at.get(slot, 0) > now:
            reasons[slot] = "cooldown/"+deferrals.get(slot, "search-deferred")
        elif price is not None and balance is not None and balance < price:
            reasons[slot] = "insufficient-funds"
        elif action == "deploy":
            reasons[slot] = "selected" if slot == selected else f"slot-{selected}-selected-first"
        elif action == "roster-probe":
            reasons[slot] = "read-only-roster-probe-first"
        else:
            reasons[slot] = "scheduler-"+action
    return reasons


def deployment_summary(report, loadout):
    rows = report.get("deployments", [])
    confirmed = [row for row in rows if row.get("placement", {}).get("verified")]
    timings = [row["placement_ms"] for row in confirmed if "placement_ms" in row]
    slots = {}
    for unit in loadout:
        slot = unit["slot"]
        deployed = sum(row["slot"] == slot for row in confirmed)
        failures = Counter(row["deferred_reason"] for row in rows
                           if row["slot"] == slot and "deferred_reason" in row)
        slots[slot] = {"unit": unit["unit"], "placed": deployed, "target": unit["run_limit"],
                       "maximum": unit["placement_limit"], "deferrals": dict(failures)}
    for row in report.get("roster", []):
        if row["slot"] not in slots:
            slots[row["slot"]] = {"unit": row.get("unit"), "status": row["status"],
                                  "reason": row.get("reason"), "placement_cost": row.get("placement_cost")}
    upgrades = sum(bool(row.get("auto", {}).get("verified_on") or row.get("auto", {}).get("reached_max"))
                   for row in confirmed)
    first = next((row["placement"].get("clicked_at") for row in confirmed
                  if row["placement"].get("clicked_at") is not None), None)
    wave_one = report.get("wave_1_first_seen_at")
    return {"slots": slots,
            "first_verified_purchase_after_wave_1_ms": (
                round((first-wave_one)*1000, 1) if first is not None and wave_one is not None else None),
            "average_deployment_ms": round(sum(timings)/len(timings), 1) if timings else None,
            "verified_auto_upgrades": upgrades, "rejected_regions": len(report.get("rejected_terrain_regions", [])),
            "cursor_recoveries": sum(row.get("recoveries", 0) for row in rows),
            "stall_cancels": sum(bool(row.get("cancel_verified")) for row in rows)}


class CombatTrial(DeploymentTrial):
    camera_profile = "angled"
    auto_overhead = False
    placement_diagnostic = False
    strategic_search = True
    match_label = "Planet Greenie story match and minimap route"
    match_hotbar_required = False
    check_fresh_affordability = True
    auto_balance_floor = None
    expected_act = None
    deadline = None
    combat_active = False
    prefer_best_position = True
    hover_wait = .10
    candidate_search_seconds = 4.5
    candidate_search_attempts = 8
    placement_precheck_frames = 4
    diverse_search = True

    def timed(self, name, operation, *args, **kwargs):
        started = time.perf_counter()
        try:
            return operation(*args, **kwargs)
        finally:
            totals = self.log.setdefault("profile", {}).setdefault(name, {"calls": 0, "ms": 0.})
            totals["calls"] += 1
            totals["ms"] += round((time.perf_counter()-started)*1000, 2)

    def frame(self, label=None, expected=None):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise MatchFinished("session-timeout")
        self.check_search_deadline(self.search_deadline)
        sample = self.timed("frame", super().frame, label, expected)
        if (self.combat_active and sample[1].state.name == "UNKNOWN" and sample[0] is not None
                and self.confirm_red_defeat(sample[0])):
            sample[1].state.name = "DEFEAT"
        if self.combat_active and sample[1].state.name in TERMINAL:
            super().frame("combat-outcome")
            raise MatchFinished(sample[1].state.name)
        self.check_search_deadline(self.search_deadline)
        return sample

    def read_text(self, frame, regions):
        return self.timed("ocr", super().read_text, frame, regions)

    def confirm_red_defeat(self, frame):
        now = time.monotonic()
        if now < getattr(self, "defeat_probe_at", 0):
            return False
        self.defeat_probe_at = now+.65
        text = self.read_text(frame, {"banner": (.24, .17, .66, .43)}).get("banner", "")
        return bool(re.search(r"(?im)^\s*defeat[!.\s]*$", text))

    def count(self, frame, region, limit):
        return self.timed("count-reading", super().count, frame, region, limit)

    def select_unit(self, unit, label, *, preserve_baseline=False):
        return self.timed("unit-selection", super().select_unit, unit, label, preserve_baseline=preserve_baseline)

    def hotbar_text(self, unit, frame, region):
        if not hasattr(self, "verified_hotbar"):
            self.verified_hotbar = {}
        if unit["slot"] not in self.verified_hotbar:
            text = super().hotbar_text(unit, frame, region)
            if (re.search(rf"\b{re.escape(unit['unit'])}\b", text, re.I)
                    and re.search(rf"(?<!\d){unit['placement_cost']}(?!\d)", text)):
                self.verified_hotbar[unit["slot"]] = text
            return text
        return self.verified_hotbar[unit["slot"]]

    def move(self, point, label, *, legacy=False):
        self.check_search_deadline(self.search_deadline)
        if not self.combat_active or legacy:
            return super().move(point, label, legacy=legacy)
        started = time.perf_counter()
        self.sender.move(point)
        while True:
            self.guard.check()
            sample = self.coordinate(point)
            if sample["over_roblox"] and sample["error_px"] <= 3:
                self.log.setdefault("moves", []).append({"label": label, "point": point,
                    "error_px": sample["error_px"], "ms": round((time.perf_counter()-started)*1000, 2)})
                return sample
            if time.perf_counter()-started >= .09:
                if label.endswith(("-proposal", "-slot", "-key-probe", "-legacy-tile", "-legacy-approach")):
                    raise UnitDeferred("cursor-target-not-reached")
                raise TrialStopped("Cursor did not reach verified Roblox target")
            self.guard.wait(.012)

    def collect_preview(self, label, seconds, *, await_valid=False, expected=None):
        return self.timed("candidate-preview" if await_valid else "selection-preview",
                          self.poll_preview, label, seconds, await_valid, expected)

    def poll_preview(self, label, seconds, await_valid, expected):
        deadline = time.monotonic()+min(seconds, .42)
        readings = []
        self.last_preview_sample = None
        self.last_terrain_evidence = False
        red_arc_streak = 0
        while True:
            frame, result, cursor = self.frame(f"{label}-00" if not readings else None, expected)
            if (result.state.name != "ACTIVE_MATCH" or not cursor["over_roblox"]
                    or (expected is not None and cursor["error_px"] > 3)):
                raise TrialStopped("Cursor or scene changed while checking the placement preview")
            state = result.fields.get("placement_validity")
            readings.append(state)
            ring = (getattr(getattr(self, "detector", None), "placement_debug", None) or {}).get("ring", {})
            red_arc = (state == "invalid" and
                       max(ring.get("red_arc_sectors", 0), ring.get("overhead_red_sectors", 0)) >= 5 and
                       max(ring.get("cyan_arc_sectors", 0), ring.get("overhead_cyan_sectors", 0)) <= 2)
            red_arc_streak = red_arc_streak+1 if red_arc else 0
            self.last_terrain_evidence = red_arc_streak >= 2
            if state is not None:
                self.last_preview_sample = frame
            if state == "valid" or (state is not None and not await_valid):
                return state, readings
            if red_arc_streak >= 2 or time.monotonic() >= deadline:
                return next((value for value in reversed(readings) if value is not None), None), readings
            self.guard.wait(.025)

    def selected_frame(self, label, point):
        return self.last_preview_sample

    def cancel(self):
        if not self.combat_active:
            return super().cancel()
        for attempt in range(2):
            self.active("cancel-before")
            self.key_press("cancel-Q", 0x51, .10, 0x10)
            if attempt:
                self.log["cancel_recoveries"] = self.log.get("cancel_recoveries", 0)+1
            deadline = time.monotonic()+.35
            while True:
                _, result, _ = self.active()
                if "placement_validity" not in result.fields:
                    return
                if time.monotonic() >= deadline:
                    break
                self.guard.wait(.025)
        raise TrialStopped("Preview stayed open after two verified cancel attempts")

    def restricted_ground(self, scene, occupied, unit, margin, native):
        if getattr(self, "ground_scene", None) is not scene:
            self.ground_scene, self.ground = scene, ground_image(scene)
            road = self.ground[0]
            step = max(4, round(15*road.shape[0]/1080))
            y, x = np.where(road[::step, ::step])
            self.road_samples = np.column_stack((x*step, y*step))
            self.road_bends = direct_bends(road)
            self.coverage_projection = None
            calibration = archived_coverage(self.camera_profile)
            if calibration is not None:
                source, matrix, hull, uncertainty = calibration
                if (scene is getattr(self, "verified_overhead_scene", None)
                        or (source.shape == scene.shape and static_landmarks(source, scene)["verified"])):
                    self.coverage_projection = matrix, hull, uncertainty
            self.hill_sides = np.zeros_like(road)
            self.elevated_proposals = np.zeros_like(road)
            self.road_distance = (cv2.distanceTransform((road == 0).astype(np.uint8), cv2.DIST_L2, 5)
                                  if cv2.countNonZero(road) else None)
        category = terrain_category(unit)
        if category == "ground":
            if native is not None:
                road, floor = self.ground
                self.hill_sides |= elevated_restrictions(scene, road, native)
                buffer = cv2.dilate(road, np.ones((31, 31), np.uint8))
                possible_caps = native & floor & cv2.bitwise_not(buffer)
                self.elevated_proposals |= cv2.morphologyEx(possible_caps, cv2.MORPH_OPEN,
                                                         np.ones((21, 21), np.uint8))
            overlay = self.hill_sides if native is None else native | self.hill_sides
        else:
            # A ground-only restriction is not evidence against another
            # placement category. Its own native preview still gates a click.
            overlay = native
        reserved = self.log.get("quarantined_slots", {}).values()
        restricted = placement_exclusion(scene, [*occupied, *reserved], unit, margin, overlay, ground=self.ground)
        scale = restricted.shape[0]/1080
        incoming = unit.get("footprint_radius_px_at_1080p", 14)
        for row in self.log.get("deployments", []):
            receipt = row.get("placement", {})
            footprint = receipt.get("footprint_radius_px_at_1080p", 14)
            if receipt.get("verified") and footprint > 14:
                cv2.circle(restricted, tuple(receipt["point"]), round((55+incoming+footprint-14)*scale), 255, -1)
        regions = (self.log.get("rejected_terrain_regions", []) if category == "ground" else
                   self.log.get("category_terrain_rejections", {}).get(category, {}).get("regions", []))
        for point in regions:
            cv2.circle(restricted, tuple(point), max(1, round(65*restricted.shape[0]/1080)), 255, -1)
        return restricted

    def deployment_plans(self, unit, scene, reference, fit, geometry, registration, initial, occupied, restricted):
        self.route_for_scoring = geometry.path if geometry is not None else None
        self.opening_route = (geometry.path[:max(2, len(geometry.path)//3)]
                              if geometry is not None and geometry.ordered and geometry.path else ())
        cached = self.cached_plans.get(unit["slot"], initial)
        if self.road_distance is None and (not cached or not any(
                not restricted[y, x] for x, y in preview_candidates(cached, None))):
            cached = list(plans_for_unit(scene, reference, fit, geometry, registration, occupied, restricted))
            self.cached_plans[unit["slot"]] = cached
        clearance = cv2.distanceTransform((restricted == 0).astype(np.uint8), cv2.DIST_L2, 5)
        live_hills = getattr(self, "live_hill_surfaces", None) if terrain_category(unit) == "hill" else None
        elevated = live_hills if live_hills is not None else getattr(self, "elevated_proposals", None)
        hills = (open_ground_plans(self.road_distance, restricted, occupied, clearance, candidate_mask=elevated)
                 if terrain_category(unit) in {"hill", "hybrid"} and elevated is not None else [])
        return [*hills, *cached, *open_ground_plans(self.road_distance, restricted, occupied, clearance)]

    def try_deployment(self, unit, scene, reference, fit, geometry, registration, initial_plans,
                       occupied, reports, road_margin, interval_ms, timeout_seconds):
        self.live_hill_surfaces = None
        previous = next((row for row in reversed(reports) if row["slot"] == unit["slot"]), {})
        if previous.get("deferred_reason") in {"candidate-exhaustion", "candidate-exhaustion-preflight"}:
            static = self.restricted_ground(scene, occupied, unit, road_margin, None)
            if self.road_distance is not None:
                plans = self.deployment_plans(unit, scene, reference, fit, geometry, registration,
                                              initial_plans, occupied, static)
                if not any(not static[y, x] for x, y in preview_candidates(plans, None)):
                    reports.append({"unit": unit["unit"], "slot": unit["slot"], "previews": [],
                                    "deployment_state": "deferred", "candidate_hovers": 0,
                                    "deferred_reason": "candidate-exhaustion-preflight"})
                    return
        super().try_deployment(unit, scene, reference, fit, geometry, registration, initial_plans,
                               occupied, reports, road_margin, interval_ms, timeout_seconds)

    def deployment_restrictions(self, scene, occupied, unit, road_margin, selected, native):
        if self.camera_profile == "overhead" and terrain_category(unit) == "hill":
            neutral = getattr(self, "neutral_source_frame", None)
            if neutral is None:
                neutral = scene
            self.live_hill_surfaces = native_hill_surfaces(selected, neutral)
            if self.live_hill_surfaces is not None and self.search_deadline is not None:
                elapsed = self.candidate_search_seconds-(self.search_deadline-time.monotonic())
                self.search_deadline += max(0., min(1.25, elapsed))
        return super().deployment_restrictions(scene, occupied, unit, road_margin, selected, native)

    def previous_rejections(self, unit, reports):
        recent = [row for row in reports[getattr(self, "history_floor_index", 0):]
                  if row["slot"] == unit["slot"]][-2:]
        return (sample["point"] for row in recent for sample in row["previews"]
                if confirmed_rejection(sample))

    def record_preview(self, sample, shape):
        sample["terrain_evidence"] = self.last_terrain_evidence
        if not confirmed_rejection(sample):
            return
        point = tuple(sample["point"])
        scale = shape[0]/1080
        category = sample.get("terrain_category", "ground")
        if category == "ground":
            regions = self.log.setdefault("rejected_terrain_regions", [])
            sites = self.log.setdefault("confirmed_rejection_sites", [])
        else:
            group = self.log.setdefault("category_terrain_rejections", {}).setdefault(category, {})
            regions, sites = group.setdefault("regions", []), group.setdefault("sites", [])
        if any(math.dist(point, center) < 65*scale for center in regions):
            return
        for prior in sites:
            distance = math.dist(point, prior)
            if max(2, 8*scale) <= distance <= 65*scale:
                center = tuple(round((a+b)/2) for a, b in zip(point, prior))
                regions.append(center)
                del regions[:-32]
                sample["rejected_region"] = center
                break
        if point not in sites:
            sites.append(point)
            del sites[:-96]

    def finish_purchase(self, unit, label, entry, row):
        return self.timed("panel-cleanup", self.clear_purchase_panel, unit, label, entry, row)

    def clear_purchase_panel(self, unit, label, entry, row):
        frame, result, _ = self.active(f"{label}-receipt-state")
        if not any(item.name == "UNIT_UPGRADE_MENU" for item in result.overlays):
            self.cancel()
            return
        ranges = self.log.setdefault("native_ranges", {})
        attempts = self.log.setdefault("range_measurement_attempts", {})
        if (label == unit["unit"].lower() and entry.get("verified") and unit["slot"] not in ranges
                and attempts.get(unit["slot"], 0) < 2):
            attempts[unit["slot"]] = attempts.get(unit["slot"], 0)+1
            observed = self.map_reader.observe(frame)
            center, tolerance = None, None
            calibration = getattr(self, "coverage_projection", None)
            point = entry["point"]
            if calibration is not None and cv2.pointPolygonTest(calibration[1], tuple(map(float, point)), True) >= 0:
                projected = project(calibration[0], [point])[0]
                if np.isfinite(projected).all():
                    center, tolerance = tuple(map(float, projected)), calibration[2]+3.
            radius = (native_range_radius(observed.image, expected_center=center, center_tolerance=tolerance)
                      if observed is not None else None)
            if radius is None and observed is not None and getattr(self, "neutral_source_frame", None) is not None:
                neutral = self.map_reader.observe(self.neutral_source_frame)
                if neutral is not None:
                    radius = native_range_radius(observed.image, neutral.image, expected_center=center,
                                                 center_tolerance=tolerance)
            if radius is not None:
                ranges[unit["slot"]] = {"radius_map_px": radius, "capture": self.log["captures"][-1]["image"]}
        if self.dismiss_upgrade_panel(unit, label):
            return
        super().finish_purchase(unit, label, entry, row)

    def dismiss_upgrade_panel(self, unit, label):
        # Select a verified slot away from the panel without clicking ground.
        probe = self.pixels(PREVIEW_PROBE)
        self.move(probe, f"{label}-dismiss-probe")
        slot = unit["slot"]
        self.key_press(f"{label}-dismiss-key-{slot}", ord(str(slot)), .12, slot+1)
        self.collect_preview(f"{label}-dismiss-preview", .42, expected=probe)
        self.cancel()
        _, neutral, _ = self.active(f"{label}-neutral")
        return not any(item.name in {"UNIT_UPGRADE_MENU", "UNIT_PLACEMENT_PREVIEW"} for item in neutral.overlays)

    def verify_slot(self, result=None):
        # Each slot is verified independently before it can send a selection.
        pass

    def probe_slot_count(self, unit, label):
        """Open the verified slot and sample its count without clicking ground."""
        reads = []
        try:
            selected = self.select_unit(unit, label, preserve_baseline=True)
            point = self.pixels(PREVIEW_PROBE)
            if unit.get("limit_hint") and selected is not None:
                raw = self.read_text(selected, {"count": hotbar(unit)[2]}).get("count", "")
                pair = read_count_pair(raw)
                cursor = self.coordinate(point)
                if pair == (0, unit["limit_hint"]) and cursor["over_roblox"] and cursor["error_px"] <= 3:
                    reads.append(pair)
            if not reads:
                self.move(point, f"{label}-count-read-only")
            for index in range(4):
                frame, result, cursor = self.active(f"{label}-count-{index}", point)
                if (not cursor["over_roblox"] or cursor["error_px"] > 3
                        or any(item.name == "UNIT_UPGRADE_MENU" for item in result.overlays)):
                    break
                text = self.read_text(frame, {"count": hotbar(unit)[2]}).get("count", "")
                pair = read_count_pair(text)
                if index == 0 and reads and pair != reads[0]:
                    reads.clear()
                reads.append(pair)
                if consistent_count_pair(reads) is not None:
                    break
                self.guard.wait(.05)
        except UnitDeferred:
            pass
        finally:
            self.neutral_placement_frame = None
        self.cancel()
        return reads

    def discover_roster(self, configured, excluded, cap):
        report = self.log["roster"] = []
        self.pending_slots = {}
        loadout = []
        frame, result, _ = self.active("roster-startup")
        balance = result.fields.get("currency")
        configured = {unit["slot"]: unit for unit in configured}
        regions = {f"slot-{i}": hotbar({"slot": i})[1] for i in range(1, 7)}
        pre_round = getattr(self, "pre_round_hotbar", None)
        words = {}
        if pre_round is not None:
            before, previews = pre_round
            words = {name: text for name, text in previews.items()
                     if read_slot_tile(text) and matching_hotbar_tile(before, frame, regions[name])}
        pending = {name: region for name, region in regions.items() if name not in words}
        self.log["roster_handoff"] = {"reused_tiles": sorted(words), "ocr_tiles": sorted(pending)}
        if pending:
            words.update(self.read_text(frame, pending))
        opener = any(slot not in excluded and old.get("enabled", True)
                     and old.get("role", "offensive") == "offensive"
                     and (tile := read_slot_tile(words.get(f"slot-{slot}", ""))) is not None
                     and tile[0].casefold() == old.get("unit", "").casefold()
                     and tile[1] == old.get("placement_cost") and old.get("placement_limit", 0) > 0
                     and (balance is None or balance >= tile[1]) for slot, old in configured.items())
        for slot in range(1, 7):
            old = configured.get(slot, {})
            text = words.get(f"slot-{slot}", "")
            observed = read_slot_tile(text)
            row = {"slot": slot, "tile_text": text}
            report.append(row)
            if observed:
                row.update(unit=observed[0], placement_cost=observed[1])
            if slot in excluded or not old.get("enabled", True):
                row.update(status="excluded", reason="command-line" if slot in excluded else "configuration")
                continue
            if not observed:
                row.update(status="unrecognized", reason="name-or-price-unreadable" if text else "empty-or-unreadable-tile")
                continue
            name, cost = observed
            same_unit = name.casefold() == old.get("unit", "").casefold() and cost == old.get("placement_cost")
            unit = {"slot": slot, "unit": name, "placement_cost": cost, "priority": old.get("priority", 0)}
            indexed = unit_catalog().get(unit_name_key(name))
            if indexed:
                roles = indexed.get("roles", ())
                role = indexed.get("role", "farm" if roles == ["farm"] else
                                   "support" if roles == ["support"] else "offensive")
                unit.update(canonical_unit=indexed["name"], roles=roles, role=role)
                if indexed.get("farm_auto_upgrade"):
                    unit["farm_auto_upgrade"] = True
                if indexed.get("placement_limit"):
                    unit["limit_hint"] = indexed["placement_limit"]
                if indexed.get("terrain") in {"ground", "hill", "hybrid"}:
                    unit["terrain"] = indexed["terrain"]
                if indexed.get("support_target"):
                    unit["support_target"] = indexed["support_target"]
                row["catalog"] = {"unit": indexed["name"], "source": indexed["source"],
                                  "roles": roles, "terrain": indexed.get("terrain"),
                                  "cost_hint": indexed.get("placement_cost"),
                                  "limit_hint": indexed.get("placement_limit")}
            if not hasattr(self, "verified_hotbar"):
                self.verified_hotbar = {}
            self.verified_hotbar[slot] = f"{name}\n{cost}"
            role = old.get("role", unit.get("role", "offensive")) if same_unit else unit.get("role", "offensive")
            row.update(role=role, terrain=old.get("terrain", terrain_category(unit)) if same_unit else terrain_category(unit))
            unit["requires_path_coverage"] = role == "offensive" and bool(
                same_unit or (indexed and ("offensive" in indexed.get("roles", ()) or indexed.get("max_dps", 0) > 0)))
            if same_unit and old.get("placement_limit", 0) > 0:
                unit = old | unit
                for key in ("role", "roles", "terrain"):
                    if key in old:
                        unit[key] = old[key]
                maximum = old["placement_limit"]
                row["limit_source"] = "matching-configuration"
            else:
                affordable = balance is None or balance >= cost
                reads = self.probe_slot_count(unit, f"roster-slot-{slot}") if affordable and not opener else []
                maximum = self.starting_limit(reads)
                if maximum is None:
                    row.update(status="pending", reason=("deferred-for-opening-defense" if affordable and opener
                                                         else "zero-count-and-limit-unverified" if affordable
                                                         else "awaiting-funds-for-count-probe"), count_reads=reads)
                    self.pending_slots[slot] = {"unit": unit, "row": row, "cap": cap,
                                                "attempts": int(affordable and not opener),
                                                "retry_at": time.monotonic()+(0 if affordable and opener else 6)}
                    continue
                row.update(limit_source="visible-count", count_reads=reads)
            self.enable_discovered_slot(unit, row, maximum, cap)
            loadout.append(unit)
            if (unit.get("requires_path_coverage") and (balance is None or balance >= cost)):
                opener = True
        print("Roster", json.dumps(report, ensure_ascii=True), flush=True)
        self.log["roster_at_startup"] = [dict(row) for row in report]
        if not loadout and not self.pending_slots:
            raise TrialStopped("No equipped slots could be verified for deployment")
        return loadout

    @staticmethod
    def starting_limit(reads):
        count = consistent_count_pair(reads)
        return count[1] if count is not None and count[0] == 0 else None

    def starting_limit_from_probes(self, probes):
        # A clean probe can resolve a noisy attempt, but two positive probes
        # that disagree must not establish a placement limit.
        clean = {pair for reads in probes if (pair := consistent_count_pair(reads)) is not None}
        if clean:
            count, limit = clean.pop()
            return limit if not clean and count == 0 else None
        return self.starting_limit([pair for reads in probes for pair in reads])

    @staticmethod
    def enable_discovered_slot(unit, row, maximum, cap):
        unit.update(placement_limit=maximum, run_limit=min(cap or maximum, maximum))
        row.pop("reason", None)
        row.update(status="enabled", placement_limit=maximum, target=unit["run_limit"])

    def retry_roster_probe(self, balance, initial):
        now = time.monotonic()
        for slot, pending in self.pending_slots.items():
            unit, row = pending["unit"], pending["row"]
            if now < pending["retry_at"] or balance is None or balance < unit["placement_cost"]:
                continue
            reads = self.probe_slot_count(unit, f"roster-slot-{slot}-retry")
            history = row.setdefault("retry_count_reads", [])
            history.append(reads)
            del history[:-12]
            maximum = self.starting_limit_from_probes([row.get("count_reads", []), *history])
            pending["attempts"] += 1
            pending["retry_at"] = now+(45 if pending["attempts"] >= 3 else 6)
            if maximum is not None:
                row["limit_source"] = "visible-count"
                self.enable_discovered_slot(unit, row, maximum, pending["cap"])
                self.loadout.append(unit)
                self.counts[slot], self.cached_plans[slot] = 0, initial
                del self.pending_slots[slot]
            else:
                row["reason"] = ("count-probe-backoff" if pending["attempts"] >= 3
                                 else "zero-count-and-limit-unverified")
            return True
        return False

    def initialize(self, baseline, reference, fit, cached_geometry, config, normalize, zoom_control):
        self.reference_route = cached_geometry
        self.map_reader = Minimap()
        self.timed("fx-preparation", self.ensure_fx_disabled, "preparation", ("PRE_MATCH_START", "ACTIVE_MATCH"))
        if self.camera_profile == "overhead":
            if self.auto_overhead:
                self.prepare_automatic_overhead(("PRE_MATCH_START", "ACTIVE_MATCH"))
            initialized = self.initialize_manual_overhead(cached_geometry, config["loadout"][0])
        else:
            initialized = super().initialize(baseline, reference, fit, cached_geometry, config, normalize, zoom_control)
        self.ensure_fx_disabled("active-handoff", ("ACTIVE_MATCH",))
        return initialized

    def vote_yes(self, frame):
        if self.expected_act is not None:
            # The next act's identity is only verified after the countdown.
            self.log["pre_round"]["vote_deferred"] = "next-act-identity-unverified"
            return
        super().vote_yes(frame)

    def reset_camera(self, out_steps=None, *, states=("ACTIVE_MATCH",), control="wheel"):
        if control in {"burst-wheel", "burst-keys"}:
            return self.reset_camera_bursts(out_steps, states, control, first_person=known_first_person,
                                            verify_outward=lambda frame: matches_camera_profile(frame, "angled"))
        return super().reset_camera(out_steps, states=states, control=control)

    def prepare_automatic_overhead(self, states):
        control = "burst-wheel"
        started = time.perf_counter()
        record = self.log["camera_reset"] = {"control": control, "outward_control": "burst-wheel",
                                            "inward_inputs_sent": 0, "outward_inputs_sent": 0}
        try:
            _, result, _ = self.active("overhead-automatic-before", states=states)
            if any(item.name in {"UNIT_UPGRADE_MENU", "UNIT_PLACEMENT_PREVIEW"} for item in result.overlays):
                raise TrialStopped("Clear the selected unit before overhead preparation")
            target = self.pixels((.70, .52))
            self.sender.move(target)
            cursor_deadline = time.monotonic()+.09
            while True:
                self.check_overhead_guard()
                cursor = self.coordinate(target)
                if cursor["over_roblox"] and cursor["error_px"] <= 3:
                    break
                if time.monotonic() >= cursor_deadline:
                    raise TrialStopped("Cursor missed the overhead zoom target")
                self.guard.wait(.01)

            inward = time.perf_counter()
            for _ in range(6):
                self.check_overhead_guard()
                self.send_zoom_burst(120, 4, control)
                record["inward_inputs_sent"] += 4
            self.guard.wait(.15)
            record["zoom_in_ms"] = round((time.perf_counter()-inward)*1000, 1)

            pitch_start = time.perf_counter()
            self.check_overhead_guard()
            record["pitch_counts"] = 1536
            self.sender.send([mouse(0x0001 | 0x2000, y=record["pitch_counts"])])
            self.guard.wait(.12)
            record["pitch_dispatch_and_wait_ms"] = round((time.perf_counter()-pitch_start)*1000, 1)

            outward = time.perf_counter()
            for _ in range(7):
                self.check_overhead_guard()
                self.send_zoom_burst(-120, 4, control)
                record["outward_inputs_sent"] += 4
            self.guard.wait(.32)
            self.check_overhead_guard()
            record.update(zoom_out_ms=round((time.perf_counter()-outward)*1000, 1),
                          movement_completed=True)
        finally:
            record["normalization_ms"] = round((time.perf_counter()-started)*1000, 1)

    def check_overhead_guard(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise MatchFinished("session-timeout")
        self.guard.check()

    def initialize_manual_overhead(self, geometry, unit=None):
        started = time.perf_counter()
        states = ("PRE_MATCH_START", "ACTIVE_MATCH")
        self.ensure_unselected(states=states)
        frame, result, _ = self.active("overhead-profile-check", states=states)
        self.log["pre_round"] = {"camera_profile": "overhead", "started_in": result.state.name,
                                 "vote_sent": False}
        if not self.auto_overhead:
            profile = archived_coverage("overhead")
            if profile is None or frame.shape != profile[0].shape or not static_landmarks(profile[0], frame)["verified"]:
                raise TrialStopped("Overhead pose did not match the supplied reference. Use the angled launcher or reframe manually.")
            self.log["pre_round"]["manual_pose_verified"] = True
        plan_start = time.perf_counter()
        registration = Registration(reason="isolated overhead profile")
        plans = []
        prepared_during_countdown = unit is not None and result.state.name == "PRE_MATCH_START"
        if prepared_during_countdown:
            mask = self.restricted_ground(frame, [], unit, 18, None)
            plans = list(plans_for_unit(frame, None, None, geometry, registration, [], mask))
            regions = {f"slot-{slot}": hotbar({"slot": slot})[1] for slot in range(1, 7)}
            self.pre_round_hotbar = (frame, self.timed("pre-round-roster", self.read_text, frame, regions))
        reused = bool(plans)
        preplan_elapsed = time.perf_counter()-plan_start
        handoff = time.perf_counter()
        self.check_match()
        scene, _, _ = self.active("deployment-ready")
        proof = static_landmarks(frame, scene, match_transition=True)
        self.log["pre_round"]["handoff_registration"] = proof
        if not proof["verified"]:
            raise TrialStopped("Overhead pose changed or could not be verified at match start")
        # Automatic framing can supply current screen-space road geometry.
        # An archived projection still needs its own reference registration.
        if not self.auto_overhead:
            self.verified_overhead_scene = scene
        active_plan_start = time.perf_counter()
        if unit is not None and not plans:
            mask = self.restricted_ground(scene, [], unit, 18, None)
            plans = list(plans_for_unit(scene, None, None, geometry, registration, [], mask))
        self.log["pre_round"].update(initialization_ms=round((time.perf_counter()-started)*1000, 1),
                                     active_handoff_ms=round((active_plan_start-handoff)*1000, 1),
                                     pre_round_candidate_ms=round(preplan_elapsed*1000, 1),
                                     candidate_preparation_ms=round((time.perf_counter()-active_plan_start)*1000, 1),
                                     pre_round_plan_reused=reused,
                                     candidate_count=len(preview_candidates(plans, None)))
        return scene, geometry, registration, plans

    def observe_fx_control(self, phase, states, point=None):
        frame, result, cursor = self.active(f"fx-{phase}", point, states=states)
        reading = read_fx_control(frame)
        reading.update(phase=phase, match_state=result.state.name)
        self.log.setdefault("fx", []).append(reading)
        return reading, cursor

    def ensure_fx_disabled(self, phase, states):
        reading, cursor = self.observe_fx_control(phase, states)
        center = reading["glyph_center_normalized"]
        away = self.pixels((.70, .52))
        if center is not None and math.dist(cursor["client_px"], self.pixels(center)) <= 38:
            self.ensure_unselected(states=states)
            self.move(away, "fx-clear-hover")
            reading, _ = self.observe_fx_control(f"{phase}-unhovered", states)
        if reading["visual_state"] == "disabled":
            return
        if reading["visual_state"] == "unknown":
            if getattr(self, "fx_off_confirmed", False):
                reading["operator_confirmed_off"] = True
                return
            raise TrialStopped("FX state is unreadable. Disable FX manually and relaunch with --fx-off-confirmed.")
        if self.log.get("fx_toggle_sent"):
            raise TrialStopped("FX became enabled again after this match's verified toggle")
        self.ensure_unselected(states=states)
        target = self.pixels(reading["glyph_center_normalized"])
        self.move(target, "fx-toggle-target")
        fresh, _ = self.observe_fx_control(f"{phase}-before-click", states, target)
        if (fresh["visual_state"] != "enabled" or fresh["glyph_center_normalized"] is None
                or math.dist(self.pixels(fresh["glyph_center_normalized"]), target) > 3):
            raise TrialStopped("FX enabled state or toggle target changed before the click")
        self.log["fx_toggle_sent"] = True
        self.click("fx-disable", target, .08)
        self.move(away, "fx-verify-unhovered")
        for _ in range(4):
            result, _ = self.observe_fx_control(f"{phase}-after-click", states)
            if result["visual_state"] == "disabled":
                return
            self.guard.wait(.12)
        raise TrialStopped("FX did not verify as disabled after the single click")

    def matches_active_map(self, frame, fields):
        act = fields.get("act")
        chapter = fields.get("chapter", "").casefold()
        identity = chapter == CHAPTER.casefold() and isinstance(act, int) and act > 0
        if self.expected_act is not None:
            identity = identity and act == self.expected_act
        route_ok = bool(identity and active_route_matches(self.map_reader.analyze(frame), self.reference_route))
        self.log["map_verification"] = {"chapter": fields.get("chapter"), "act": act,
                                        "expected_act": self.expected_act, "route_verified": route_ok}
        return route_ok

    def commit_unit(self, unit, point, count_region, interval_ms, timeout_seconds):
        slot = unit["slot"]
        current = self.counts[slot]
        if current >= unit["run_limit"]:
            raise TrialStopped("Deployment allowance reached for this slot")
        search_deadline = getattr(self, "search_deadline", None)
        self.search_deadline = None
        authorization = {}
        if unit.get("requires_path_coverage", unit.get("role") == "offensive"):
            authorization["authorize_click"] = lambda frame: self.authorize_offensive_click(unit, point, frame)
        try:
            data = self.timed("purchase", self.commit_placement, point, 120, cost=unit["placement_cost"], count_region=count_region,
                              limit=unit["placement_limit"], slot=f"{slot}:{current+1}",
                              interval_ms=interval_ms, timeout_seconds=timeout_seconds,
                              expected_count=current, reuse_verified_count=current > 0,
                              before_first_click=(lambda: self.check_search_deadline(search_deadline)) if search_deadline else None,
                              reconcile=lambda data, shot: self.reconcile_purchase(unit, data, shot), **authorization)
        finally:
            self.search_deadline = search_deadline
        self.counts[slot] += 1
        data.update(copy=current+1, slot=slot, maximum=unit["placement_limit"],
                    footprint_radius_px_at_1080p=unit.get("footprint_radius_px_at_1080p", 14))
        return data

    def authorize_offensive_click(self, unit, point, frame):
        proof = {"slot": unit["slot"], "point": point, "verified": False}
        rows = self.log.get("deployments", [])
        target = rows[-1] if rows and rows[-1]["slot"] == unit["slot"] else self.log
        target.setdefault("strategic_click_checks", []).append(proof)
        ground = getattr(self, "ground", None)
        if ground is not None and ground[0].shape == frame.shape[:2]:
            road = ground[0]
            if getattr(self, "click_road_mask", None) is not road:
                scale = road.shape[0]/1080
                step = max(3, round(6*scale))
                core = cv2.distanceTransform(road, cv2.DIST_L2, 5)
                y, x = np.where(core[::step, ::step] >= 10*scale)
                self.click_road_mask, self.click_road_core = road, (x*step, y*step)
            ellipse = preview_range_ellipse(frame, point, overhead=self.camera_profile == "overhead")
            if ellipse is not None:
                x, y = self.click_road_core
                within = ((x-point[0])/ellipse[0])**2+((y-point[1])/ellipse[1])**2 < .90
                blue, green, red = frame[y[within], x[within]].astype(np.int16).T
                overlap = int(np.count_nonzero((red >= 140) & (red > green+35) & (red > blue+12)))
                proof.update(source="native-preview-solid-rim", axes_px=ellipse, road_core_samples=overlap,
                             verified=overlap >= 3)
                if proof["verified"]:
                    return
                raise StrategicCoverageUnverified("Native attack range did not reach the verified road interior")
        if terrain_category(unit) == "hill":
            proof["source"] = "elevated-preview-rim-unverified"
            raise StrategicCoverageUnverified("Useful attack coverage could not be verified on elevated terrain")
        projection = getattr(self, "coverage_projection", None)
        radius = self.log.get("native_ranges", {}).get(unit["slot"], {}).get("radius_map_px")
        distance = coverage_distance(point, getattr(self, "route_for_scoring", None), projection)
        proof.update(source="verified-map-range", radius_map_px=radius, road_distance_map_px=distance)
        if distance is not None and radius is not None and distance+projection[2] < radius:
            proof["verified"] = True
            return
        raise StrategicCoverageUnverified("Useful attack coverage could not be verified")

    @staticmethod
    def check_search_deadline(deadline):
        if deadline is not None and time.monotonic() >= deadline:
            raise UnitDeferred("candidate-search-timeout")

    def upgrade_target_mismatch(self, observed, row, loadout, label):
        row["auto_error"] = f"Opened {', '.join(sorted(observed))} instead of {row['unit']}"
        unit = next(u for u in loadout if u["slot"] == row["slot"])
        for attempt in range(1, 3):
            if self.dismiss_upgrade_panel(unit, f"{label}-wrong-upgrade-target"):
                row["upgrade_cleanup"] = {"mismatch_recovery_attempts": attempt, "neutral_verified": True}
                return
        raise TrialStopped("Could not close the mismatched upgrade panel")

    def reconcile_purchase(self, unit, data, shot):
        cost, slot = unit["placement_cost"], unit["slot"]
        likely_low = likely_unaffordable(shot, cost)
        _, result, cursor = self.active("purchase-reconcile-before", data["point"])
        if any(item.name == "UNIT_UPGRADE_MENU" for item in result.overlays):
            if not cursor["over_roblox"] or cursor["error_px"] > 3:
                raise TrialStopped("Cursor moved before the late purchase panel could be verified")
            data["reconciliation"] = {"late_upgrade_panel": True}
            return None, True
        self.cancel()
        reads = self.probe_slot_count(unit, f"slot-{slot}-reconcile")
        data["reconciliation"] = {"likely_insufficient_funds": likely_low, "count_reads": reads}
        observed = consistent_count_pair(reads)
        if observed is not None:
            count, maximum = observed
            if maximum == unit["placement_limit"]:
                if count == self.counts[slot]+1:
                    return count, False
                if count == self.counts[slot]:
                    reason = "insufficient-funds-after-click" if likely_low else "purchase-rejected-count-unchanged"
                    data["outcome"] = reason
                    raise PlacementUnfilled(reason)
        # No new input for this slot or footprint until its ledger can be trusted.
        self.log.setdefault("quarantined_slots", {})[slot] = data["point"]
        data["outcome"] = "purchase-unresolved-slot-quarantined"
        raise PlacementUnfilled(data["outcome"])

    def check_upgrade_budget(self):
        if self.auto_balance_floor is None:
            return
        _, fresh, _ = self.active()
        if not any(item.name == "UNIT_UPGRADE_MENU" for item in fresh.overlays):
            raise UpgradeUnverified("Upgrade panel disappeared before the toggle")
        balance = fresh.fields.get("currency")
        if balance is None or balance < self.auto_balance_floor:
            raise UpgradeUnverified(UPGRADE_RESERVE_UNVERIFIED)

    def order_candidates(self, unit, plans, restricted, clearance, registration):
        self.coverage_exhausted = False
        points = [p for p in super().order_candidates(unit, plans, restricted, clearance, registration)
                  if not restricted[p[1], p[0]]]
        receipts = [row for row in self.log.get("deployments", []) if row.get("placement", {}).get("verified")]
        prior = [row["placement"]["point"] for row in receipts]
        h, w = restricted.shape
        scale = h/1080
        ranges = self.log.get("native_ranges", {})
        radius = ranges.get(unit["slot"], {}).get("radius_map_px")
        screen_range = unit.get("attack_range_px_at_1080p")
        map_to_screen = None
        if self.camera_profile == "angled" and ranges and getattr(self, "fit", None) is not None:
            map_to_screen = reference_screen_range(self.fit, 1.)
        if radius is not None and map_to_screen and not screen_range:
            screen_range = map_to_screen*radius
        samples = getattr(self, "road_samples", ())
        bends = getattr(self, "road_bends", ())
        radii = (screen_range*scale,) if screen_range else None
        prior_ranges = [ranges.get(row["slot"], {}).get("radius_map_px") for row in receipts]
        screen_ranges = [value*map_to_screen*scale if value and map_to_screen else None for value in prior_ranges]
        route = getattr(self, "route_for_scoring", None)
        projection = getattr(self, "coverage_projection", None)
        measured_distances = {}
        if self.camera_profile == "overhead" and projection is not None:
            local = project(projection[0], [(w/2, h/2), (w/2+1, h/2)])
            delta = float(np.linalg.norm(local[1]-local[0]))
            map_to_screen = 1/(scale*delta) if np.isfinite(delta) and delta > 0 else None
            if radius is not None and map_to_screen and not screen_range:
                radii = (map_to_screen*radius*scale,)
            screen_ranges = [value*map_to_screen*scale if value and map_to_screen else None for value in prior_ranges]
        map_to_view = compose_minimap(self.fit, registration, restricted.shape) if registration.accepted else None
        if projection is None and map_to_view is not None and len(registration.current_points) >= 3:
            try:
                reverse = np.diag([255, 255, 1]) @ np.linalg.inv(np.diag([w, h, 1]) @ map_to_view)
            except np.linalg.LinAlgError:
                pass
            else:
                hull = cv2.convexHull(registration.current_points.astype(np.float32))
                projection = reverse, hull, None
        good, bad = (), ()
        if self.camera_profile == "overhead" and projection is not None and terrain_category(unit) == "ground":
            profile = getattr(self, "profile", {})
            saved = [row["map"] for row in profile.get("validated_positions", [])
                     if row.get("camera_profile") == "overhead" and row.get("terrain_category") == "ground"
                     and row["unit"] == unit.get("canonical_unit", unit["unit"])]
            if saved:
                screen_points = project(np.linalg.inv(projection[0]), np.asarray(saved)*255)
                verified = []
                for site in screen_points[np.isfinite(screen_points).all(axis=1)]:
                    point = tuple(map(round, site))
                    x, y = point
                    if (0 <= x < w and 0 <= y < h and not restricted[y, x]
                            and cv2.pointPolygonTest(projection[1], point, True) >= 8*scale
                            and (radius is not None or any(math.dist(point, p) <= 55*scale for p in points))):
                        verified.append(point)
                good = verified
                points = list(dict.fromkeys([*points, *verified]))
            rejected = [row["map"] for row in profile.get("placement_failures", [])
                        if row.get("camera_profile") == "overhead" and row.get("terrain_category") == "ground"
                        and row.get("confirmed_rejections", 0) >= 2
                        and not any(math.dist(row["map"], spot) < .025 for spot in saved)]
            if rejected:
                bad = project(np.linalg.inv(projection[0]), np.asarray(rejected)*255)
        if (projection is not None and radius is not None and terrain_category(unit) != "hill"
                and unit.get("role", "offensive") == "offensive"):
            def distance_and_bound(point):
                distance = coverage_distance(point, route, projection,
                                             support_margin=0 if self.camera_profile == "overhead" else 4)
                tolerance = projection[2]
                if distance is not None and tolerance is None:
                    x, y = point
                    error = max(5., self.fit.holdout_max_px*scale+2*(registration.inlier_rmse_px or 0))
                    projected = project(projection[0], [point, (x-error, y), (x+error, y), (x, y-error), (x, y+error)])
                    tolerance = 3+float(np.max(np.linalg.norm(projected[1:]-projected[0], axis=1)))
                    if not np.isfinite(tolerance):
                        distance = None
                return point, distance, tolerance

            scored = [distance_and_bound(point) for point in points]
            measured_distances = {point: distance for point, distance, _ in scored if distance is not None}
            rejected = [{"point": p, "path_distance_map_px": round(d, 2), "range_map_px": radius}
                        for p, d, uncertainty in scored if d is not None and d > radius+uncertainty]
            records = self.log.get("deployments", [])
            if rejected and records and records[-1].get("slot") == unit["slot"]:
                records[-1]["strategic_rejections"] = rejected
            points = [p for p, d, uncertainty in scored if d is None or d <= radius+uncertainty]
            self.coverage_exhausted = bool(rejected and not points)
        scores = strategic_scores(points, samples, bends, prior, h, radii=radii, occupied_radii=screen_ranges,
                                  perspective=self.camera_profile == "angled")
        farm = unit.get("role") == "farm"
        if map_to_view is not None:
            matrix = map_to_view
            route = getattr(self, "route_for_scoring", None)
            if radius is not None and route and all(ground_supported(registration.current_points, p, scale)
                                                   for p in (*points, *prior)):
                inverse = np.linalg.inv(np.diag([w, h, 1]) @ matrix)
                scores = strategic_scores(points, samples, bends, prior, h, radii=(radius,),
                                          screen_to_map=np.diag([255, 255, 1]) @ inverse, route=route[::3],
                                          occupied_radii=prior_ranges)
            preferred = [row["map"] for row in self.profile["validated_positions"]
                         if row["unit"] == unit["unit"] and row.get("camera_profile", "angled") == "angled"]
            rejected = [row["map"] for row in self.profile["placement_failures"]
                        if row.get("terrain_region") and row.get("camera_profile", "angled") == "angled"
                        and row.get("terrain_category", "ground") == terrain_category(unit)]
            if preferred or rejected:
                good = project(matrix, preferred)*[w, h]
                bad = project(matrix, rejected)*[w, h]
        history = self.log.get("deployments", [])[getattr(self, "history_floor_index", 0):]
        previous = [row for row in history if row["slot"] == unit["slot"]
                    and row.get("deferred_reason")][-3:]
        tried = [sample["point"] for row in previous for sample in row["previews"]
                 if sample.get("outcome") in {"invalid", "unknown", "lost-validity", "unsynchronized",
                                              "strategic-coverage-unverified"}]
        wallet = history[-1].get("available_yen") if history else None
        counts = getattr(self, "counts", {})
        shorter = [ranges[other["slot"]]["radius_map_px"] for other in getattr(self, "loadout", ())
                   if radius is not None and other["slot"] in ranges
                   and other.get("role", "offensive") == "offensive"
                   and counts.get(other["slot"], 0) < other["run_limit"]
                   and wallet is not None and wallet >= other["placement_cost"]
                   and ranges[other["slot"]]["radius_map_px"] < .75*radius]
        protected_reach = max(shorter, default=0)
        opening = getattr(self, "opening_route", ())
        opening_distance = {}
        if not receipts and unit.get("role", "offensive") == "offensive" and opening and projection is not None:
            for point in points:
                distance = coverage_distance(point, opening, projection, support_margin=0)
                if distance is not None:
                    opening_distance[point] = distance
        elevated = getattr(self, "elevated_proposals", None)
        wants_hill = terrain_category(unit) == "hill" and elevated is not None
        ally_positions = [row["placement"]["point"] for row in receipts
                          if row.get("role", "offensive") == "offensive"]
        if unit.get("support_target") == "allies" and ally_positions:
            scores = {p: -min(math.dist(p, ally) for ally in ally_positions) for p in points}
        points.sort(key=lambda p: (any(math.dist(p, target) < 45*scale for target in bad),
                                   clearance[p[1], p[0]] < 16*scale,
                                   any(math.dist(p, q) < 65*scale for q in tried),
                                   bool(measured_distances and measured_distances.get(p, math.inf) > radius),
                                   measured_distances.get(p, math.inf) <= protected_reach,
                                   bool(wants_hill and not elevated[p[1], p[0]]),
                                   (not any(math.dist(p, target) <= 10*scale for target in good)
                                    if self.camera_profile == "overhead" and len(good) else False),
                                   opening_distance.get(p, math.inf) if opening_distance else 0,
                                   (-self.road_distance[p[1], p[0]] if farm and getattr(self, "road_distance", None)
                                    is not None else -scores.get(p, 0)),
                                   not any(math.dist(p, target) < 45*scale for target in good)))
        # A short attempt can spend its entire budget on one bend. Reserve an
        # early hover for a distinct region, keeping each region's best rank.
        if len(points) > 2:
            first = points[0]
            reachable = [point for point in points if radius is not None
                         and measured_distances.get(point, math.inf) <= radius]
            # Keep diversity among proven coverage sites. Unmeasured sites
            # remain available later and still drive exploration before calibration.
            alternatives = [point for point in (reachable or points) if point != first]
            spread = max((math.dist(first, point) for point in alternatives), default=0)
            separation = max(165*scale, .55*spread)
            alternate = next((point for point in alternatives if math.dist(first, point) >= separation
                              and not any(math.dist(point, target) < 45*scale for target in bad)), None)
            if alternate is not None:
                points.insert(1, points.pop(points.index(alternate)))
        hills = getattr(self, "live_hill_surfaces", None)
        if terrain_category(unit) == "hill" and hills is not None:
            preferred = set()
            nearby = max(1, round(36*scale))
            for row in receipts:
                if row["slot"] != unit["slot"]:
                    continue
                x, y = row["placement"]["point"]
                preferred.update(np.unique(hills[max(0, y-nearby):y+nearby+1, max(0, x-nearby):x+nearby+1]))
            preferred.discard(0)
            misses = [check["point"] for row in history if row["slot"] == unit["slot"]
                      for check in row.get("strategic_click_checks", ())
                      if check.get("source") == "native-preview-solid-rim" and not check["verified"]]
            points.sort(key=lambda p: (not hills[p[1], p[0]],
                                       any(math.dist(p, miss) < 32*scale for miss in misses),
                                       hills[p[1], p[0]] not in preferred))
        return points

    def remember_regions(self, rows, registration, shape):
        projection = getattr(self, "coverage_projection", None)
        if self.camera_profile == "overhead" and projection is not None:
            for row in rows:
                category = row.get("terrain_category", "ground")
                if category != "ground":
                    continue
                for sample in row.get("previews", ()):
                    region = sample.get("rejected_region")
                    if region is None or not confirmed_rejection(sample):
                        continue
                    center = tuple(map(float, region))
                    if cv2.pointPolygonTest(projection[1], center, True) < 8:
                        continue
                    coordinate = project(projection[0], [center])[0]/255
                    if not np.isfinite(coordinate).all() or np.any((coordinate < 0) | (coordinate > 1)):
                        continue
                    failures = self.profile["placement_failures"]
                    prior = next((entry for entry in failures if entry.get("camera_profile") == "overhead"
                                  and entry.get("terrain_category") == category
                                  and math.dist(entry["map"], coordinate) < .025), None)
                    if prior is None:
                        prior = {"map": coordinate.tolist(), "camera_profile": "overhead",
                                 "terrain_category": category, "confirmed_rejections": 0}
                        failures.append(prior)
                        del failures[:-60]
                    prior["confirmed_rejections"] += 1
                    self.profile_dirty = True
                receipt = row.get("placement", {})
                if not receipt.get("verified"):
                    continue
                point = tuple(receipt["point"])
                radius = self.log.get("native_ranges", {}).get(row["slot"], {}).get("radius_map_px")
                distance = coverage_distance(point, getattr(self, "route_for_scoring", None), projection,
                                             support_margin=0)
                if distance is None or radius is None or distance > radius:
                    continue
                coordinate = project(projection[0], [point])[0]/255
                if not np.isfinite(coordinate).all() or np.any((coordinate < 0) | (coordinate > 1)):
                    continue
                positions = self.profile["validated_positions"]
                name = row.get("canonical_unit", row["unit"])
                prior = next((entry for entry in positions if entry.get("camera_profile") == "overhead"
                              and entry["unit"] == name and math.dist(entry["map"], coordinate) < .015), None)
                if prior is None:
                    prior = {"unit": name, "map": coordinate.tolist(), "camera_profile": "overhead",
                             "terrain_category": "ground", "successful_purchases": 0}
                    positions.append(prior)
                    del positions[:-60]
                prior.update(successful_purchases=prior["successful_purchases"]+1,
                             radius_map_px=radius, route_distance_map_px=distance,
                             footprint_radius_px_at_1080p=receipt.get("footprint_radius_px_at_1080p", 14),
                             act=self.log.get("map_verification", {}).get("act"))
                self.profile_dirty = True
            return
        if not registration.accepted or len(registration.current_points) < 3:
            return
        boundary = cv2.convexHull(registration.current_points.astype(np.float32))
        matrix = compose_minimap(self.fit, registration, shape)
        inverse = np.linalg.inv(matrix)
        for row in rows:
            for sample in row["previews"]:
                outcome = sample.get("outcome")
                region = sample.get("rejected_region")
                if outcome != "placed" and region is None:
                    continue
                x, y = region if region is not None else sample["point"]
                if cv2.pointPolygonTest(boundary, (float(x), float(y)), True) < 8:
                    continue
                coordinate = project(inverse, [(x/shape[1], y/shape[0])])[0]
                if not np.isfinite(coordinate).all() or np.any((coordinate < 0) | (coordinate > 1)):
                    continue
                key = "validated_positions" if outcome == "placed" else "placement_failures"
                self.profile[key].append({"unit": row["unit"], "map": coordinate.tolist(), "camera_profile": "angled",
                                          "terrain_category": row.get("terrain_category", "ground"),
                                          "terrain_region": region is not None})
                self.profile[key] = self.profile[key][-60:]
                self.profile_dirty = True

    def recover_combat_interface(self, result):
        overlays = {item.name for item in result.overlays}
        if "UNIT_UPGRADE_MENU" in overlays:
            self.active("combat-recovery-panel")
            units = self.loadout or [p["unit"] for p in self.pending_slots.values()]
            if not units or not self.dismiss_upgrade_panel(units[0], "combat-recovery"):
                raise TrialStopped("Combat recovery could not verify that the upgrade panel closed")
            return "upgrade-panel-cleared"
        if "UNIT_PLACEMENT_PREVIEW" in overlays:
            self.cancel()
            _, neutral, _ = self.active("combat-recovery-neutral")
            if any(item.name in {"UNIT_UPGRADE_MENU", "UNIT_PLACEMENT_PREVIEW"} for item in neutral.overlays):
                raise TrialStopped("Combat recovery could not verify a neutral interface")
            return "placement-preview-cleared"
        self.guard.check()
        return "already-neutral"

    def verify_ground_view(self, scene, frame, recover=None):
        if not ground_view_changed(scene, frame):
            return
        matching = 0
        stationary = 0
        for _ in range(4):
            self.guard.wait(.12)
            sample, result, _ = self.active("ground-view-recheck")
            if any(item.name in {"UNIT_UPGRADE_MENU", "UNIT_PLACEMENT_PREVIEW"} for item in result.overlays):
                return False
            matching = matching+1 if not ground_view_changed(scene, sample) else 0
            if matching >= 2:
                return
            if isinstance(scene, np.ndarray) and isinstance(sample, np.ndarray):
                proof = static_landmarks(scene, sample)
                stationary = stationary+1 if proof["verified"] else 0
                if stationary >= 2:
                    self.log.setdefault("view_revalidations", []).append({"result": "stationary-landmarks", **proof})
                    return
        if recover is not None:
            return recover(sample)
        raise TrialStopped("Ground view changed; existing placement coordinates are no longer trusted")

    def recover_ground_view(self, scene, sample, reference, fit, geometry, registration):
        if self.camera_profile == "overhead":
            raise TrialStopped("Overhead view changed and no verified overhead reprojection is available")
        attempts = self.log.setdefault("view_recoveries", [])
        if len(attempts) >= 2:
            raise TrialStopped("Ground view recovery limit reached")
        report = {"result": "unverified"}
        attempts.append(report)
        if not active_route_matches(self.map_reader.analyze(sample), self.reference_route):
            raise TrialStopped("Ground view changed and the active route could not be reverified")
        reference_route = fit.project(geometry.corners)*fit.viewport
        current = select_ground_registration(register_ground(reference, sample, reference_route), sample.shape)
        previous = registration
        if not previous.accepted and current.accepted:
            previous = select_ground_registration(register_ground(reference, scene, reference_route), scene.shape)
        occupied = self.log.setdefault("occupied_points", [])
        reservations = self.log.get("quarantined_slots", {})
        points = list(dict.fromkeys(tuple(p) for p in (*occupied, *reservations.values())))
        updated = reproject_positions(previous, current, points, sample.shape) if points else {} if current.accepted else None
        report.update(previous_inliers=previous.inliers, current_inliers=current.inliers, points=len(points))
        if updated is None:
            raise TrialStopped("Ground view changed; existing placement coordinates are no longer trusted")
        fresh, result, _ = self.active("ground-view-recovery-verify")
        fields = result.fields
        identity = self.log.get("map_verification", {})
        if any(fields.get(key) is not None and identity.get(key) is not None and fields[key] != identity[key]
               for key in ("chapter", "act")):
            raise TrialStopped("Active match identity changed during view recovery")
        if ground_view_changed(sample, fresh) or any(
                item.name in {"UNIT_UPGRADE_MENU", "UNIT_PLACEMENT_PREVIEW"} for item in result.overlays):
            raise TrialStopped("Ground view moved again during recovery")
        occupied[:] = [updated[tuple(point)] for point in occupied]
        for slot, point in reservations.items():
            reservations[slot] = updated[tuple(point)]
        for row in self.log.get("deployments", []):
            receipt = row.get("placement", {})
            if receipt.get("verified"):
                old = tuple(receipt["point"])
                receipt.setdefault("original_point", old)
                receipt["point"] = updated[old]
        self.history_floor_index = len(self.log.get("deployments", []))
        self.cached_plans = {unit["slot"]: [] for unit in self.loadout}
        self.ground_scene = None
        for key in ("rejected_terrain_regions", "confirmed_rejection_sites", "category_terrain_rejections"):
            self.log.pop(key, None)
        report["result"] = "reprojected"
        return fresh, current, []

    def run_combat(self, scene, reference, fit, geometry, registration, initial, config):
        rows = self.log.setdefault("deployments", [])
        self.counts = self.log.setdefault("deployment_counts", {unit["slot"]: 0 for unit in self.loadout})
        self.cached_plans = {unit["slot"]: initial for unit in self.loadout}
        self.log.setdefault("combat", {"samples": [], "outcome": "interrupted"})
        self.combat_active = True
        policy = {"retry_seconds": 9, "upgrade_after_units": 3, "upgrade_wait_seconds": 14,
                  "upgrade_reserve_yen": 600, "progress_watchdog_seconds": 12, **config.get("stage2", {})}
        retry_at = {}
        failures = self.log.setdefault("slot_search_failures", {})
        decisions = self.log.setdefault("deployment_decisions", [])
        deferrals = {}
        affordable_since = None
        last_progress = last_watchdog = time.time()
        last_sample = float("-inf")
        last_wave = proposed_wave = 0
        while True:
            if (self.placement_diagnostic and self.loadout and not self.pending_slots
                    and all(self.counts[unit["slot"]] >= unit["run_limit"] for unit in self.loadout)):
                raise MatchFinished("placement-diagnostic-complete")
            frame, result, _ = self.frame()
            if result.state.name != "ACTIVE_MATCH":
                self.guard.wait(.4)
                continue
            now = time.time()
            balance = result.fields.get("currency")
            action, item = next_action(self.loadout, self.counts, rows, retry_at,
                                       balance, now, policy)
            if self.placement_diagnostic and action == "upgrade":
                action, item = "wait", None
            pending_cost = max((p["unit"]["placement_cost"] for p in self.pending_slots.values()), default=0)
            if action == "upgrade" and pending_cost and (
                    balance is None or balance < pending_cost+policy["upgrade_reserve_yen"]
                    or (item.get("role") == "farm" and any(
                        p["unit"].get("role", "offensive") != "farm" for p in self.pending_slots.values()))):
                action = "wait"
            affordable = balance is not None and (
                any(balance >= unit["placement_cost"] for unit in eligible_units(self.loadout, self.counts, retry_at))
                or any(balance >= pending["unit"]["placement_cost"] for pending in self.pending_slots.values()))
            if affordable and affordable_since is None:
                affordable_since = now
            if not affordable and balance is not None:
                affordable_since = None
            blocked = any(item.name in {"UNIT_UPGRADE_MENU", "UNIT_PLACEMENT_PREVIEW"} for item in result.overlays)
            idle = now-max(last_progress, affordable_since or now)
            watchdog = (affordable and idle >= policy["progress_watchdog_seconds"]
                        and now-last_watchdog >= policy["progress_watchdog_seconds"])
            probe_ready = balance is not None and any(
                balance >= pending["unit"]["placement_cost"] and time.monotonic() >= pending["retry_at"]
                for pending in self.pending_slots.values())
            if action == "deploy" and item.get("role", "offensive") == "offensive" and not any(
                    row.get("placement", {}).get("verified") and row.get("role", "offensive") == "offensive"
                    for row in rows):
                probe_ready = False
            recovering = blocked and (affordable or action != "wait")
            scheduled = action
            if recovering:
                scheduled = "interface-recovery"
            elif watchdog:
                scheduled = "watchdog-recheck"
            elif probe_ready:
                scheduled = "roster-probe"
            selected = item["slot"] if scheduled == "deploy" else None
            reasons = deployment_decisions(self.log.get("roster", []), self.counts, retry_at, balance, now,
                                           scheduled, selected, deferrals)
            if not decisions or decisions[-1]["action"] != scheduled or decisions[-1]["slots"] != reasons:
                decisions.append({"at": now, "currency": balance, "action": scheduled, "slots": reasons})
                del decisions[:-240]
            if recovering or watchdog:
                last_watchdog = now
                events = self.log.setdefault("combat_recoveries", [])
                event = {"at": now, "reason": "no-progress" if watchdog else "blocked-interface",
                         "idle_seconds": round(idle, 2), "slots": reasons}
                events.append(event)
                event["result"] = self.recover_combat_interface(result)
                continue
            if probe_ready and self.retry_roster_probe(balance, initial):
                continue
            if now-last_sample >= 3:
                wallet, wave = result.fields.get("currency"), result.fields.get("wave")
                text_fields = (parse_fields(self.read_text(frame, {"hud": OCR_REGIONS["hud"]}))
                               if action == "wait" else {})
                text_wave = text_fields.get("wave")
                if (wave is None or wave > last_wave+3) and text_wave is not None:
                    wave = text_wave
                if wave is not None and wave >= last_wave and (not last_wave or wave <= last_wave+3 or wave == text_wave):
                    if wave == proposed_wave:
                        last_wave = wave
                    proposed_wave = wave
                health = text_fields.get("base_health")
                combat = self.log["combat"]
                combat["samples"].append({"at": now, "raw_wave": wave, "wave": last_wave or None,
                                          "currency": wallet, "base_health": health})
                combat["highest_verified_wave"] = last_wave or None
                combat["last_currency"] = wallet
                if health is not None:
                    combat["last_base_health"] = health
                last_sample = now
            if action == "wait":
                self.guard.wait(.45)
                continue
            changed = self.verify_ground_view(scene, frame, lambda sample: self.recover_ground_view(
                scene, sample, reference, fit, geometry, registration))
            if changed is False:
                continue
            if changed is not None:
                scene, registration, initial = changed
                continue
            if action == "upgrade":
                eligible = eligible_units(self.loadout, self.counts, retry_at)
                price = max(pending_cost, max((u["placement_cost"] for u in eligible), default=0))
                self.auto_balance_floor = price+policy["upgrade_reserve_yen"] if price else None
                try:
                    self.timed("upgrade-with-cleanup", self.enable_batch_upgrades, self.loadout, [item],
                               leave_neutral=True)
                finally:
                    self.auto_balance_floor = None
                retry_at["upgrade"] = time.time()
                if item.get("auto", {}).get("verified_on") or item.get("auto", {}).get("reached_max"):
                    last_progress = retry_at["upgrade"]
                if item.get("auto_error") == UPGRADE_RESERVE_UNVERIFIED:
                    item["auto_attempted"] = False
                    item.pop("auto_error")
                    item["upgrade_reserve_deferrals"] = item.get("upgrade_reserve_deferrals", 0)+1
                continue
            slot = item["slot"]
            before = self.counts[slot]
            self.timed("deployment", self.try_deployment, item, scene, reference, fit, geometry, registration,
                                initial if slot == self.loadout[0]["slot"] and not before else [],
                                self.log.setdefault("occupied_points", []), rows,
                                config.get("road_clearance_px_at_1080p", 18),
                                config.get("placement_retry_interval_ms", 250),
                                config.get("placement_retry_timeout_seconds", 12))
            record_slot_attempt(slot, rows[-1], failures, retry_at, time.time(),
                                policy["retry_seconds"], slot in self.log.get("quarantined_slots", {}))
            if self.counts[slot] > before:
                last_progress = time.time()
                deferrals.pop(slot, None)
            elif rows[-1].get("deferred_reason"):
                deferrals[slot] = rows[-1]["deferred_reason"]
            self.remember_regions(rows[-1:], registration, scene.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--copies-per-slot", type=int)
    parser.add_argument("--max-seconds", type=int, default=900)
    parser.add_argument("--fx-off-confirmed", action="store_true",
                        help="Manually confirm FX is off if the native glyph state is unreadable")
    parser.add_argument("--zoom-control", choices=("wheel", "burst-wheel", "burst-keys"), default="wheel")
    parser.add_argument("--prepare-only", action="store_true", help="Run FX and camera checks without voting or deploying")
    parser.add_argument("--placement-diagnostic", action="store_true",
                        help="Test at most one verified purchase per slot in up to 90 seconds, without upgrades")
    parser.add_argument("--camera-profile", choices=("angled", "overhead"), default="angled",
                        help="Overhead requires manually setting and verifying the reference pose first")
    parser.add_argument("--auto-overhead", action="store_true",
                        help="Experimentally position the overhead camera using native controls")
    parser.add_argument("--exclude-slot", type=int, choices=range(1, 7), action="append", default=[])
    parser.add_argument("--progress-matches", type=int, default=1,
                        help="Total matches including the current one, bounded to verified sequential transitions")
    args = parser.parse_args()
    if not (args.live and args.arm):
        parser.error("Stage 2 requires explicit --live --arm")
    if args.prepare_only and args.progress_matches != 1:
        parser.error("Preparation-only trials cannot enable progression")
    if args.placement_diagnostic and (args.prepare_only or args.progress_matches != 1):
        parser.error("Placement diagnostics require a single combat match")
    if args.auto_overhead and args.camera_profile != "overhead":
        parser.error("--auto-overhead requires --camera-profile overhead")
    if (args.max_seconds <= 0 or args.progress_matches <= 0
            or (args.copies_per_slot is not None and args.copies_per_slot <= 0)):
        parser.error("Run bounds must be positive")
    if args.placement_diagnostic:
        args.copies_per_slot = 1
        args.max_seconds = min(args.max_seconds, 90)
    config = settings()
    try:
        loadout = configured_loadout(config, args.copies_per_slot, args.exclude_slot, allow_empty=True)
    except ValueError as error:
        parser.error(str(error))
    prep_config = dict(config, loadout=loadout or [{}])
    _, reference, fit, geometry = inputs()
    baseline = saved_reset(RESET_RUNS[0])
    directory = ROOT/"diagnostics"/f"stage2-live-{time.time_ns()}"
    directory.mkdir(parents=True)
    capture = Capture()
    reports = []
    session = {}
    profile_path = PROFILE if PROFILE.exists() else LEGACY_PROFILE
    profile = (dict(load_profile(profile_path), chapter=CHAPTER) if profile_path.exists() else
               {"chapter": CHAPTER, "validated_positions": [], "placement_failures": []})
    profile_dirty = False
    progression = args.progress_matches > 1
    try:
        _, client = capture.grab()
        guard = Guard(capture.windows, client)
        with guard.monitor():
            expected_act = None
            for index in range(1, args.progress_matches+1):
                output = directory/f"match-{index:02d}" if progression else directory
                output.mkdir(exist_ok=True)
                trial = CombatTrial(capture, guard, output, "place-auto")
                trial.detector.contextual_placement = True
                trial.detector.overhead_placement = args.auto_overhead
                trial.loadout, trial.fit = loadout, fit
                trial.profile, trial.profile_dirty = profile, False
                trial.deadline = time.monotonic()+args.max_seconds
                trial.expected_act = expected_act
                trial.camera_profile = args.camera_profile
                trial.auto_overhead = args.auto_overhead
                trial.placement_diagnostic = args.placement_diagnostic
                trial.log["camera_profile"] = args.camera_profile
                if args.placement_diagnostic:
                    trial.log["placement_diagnostic"] = {"max_seconds": args.max_seconds, "copies_per_slot": 1}
                trial.fx_off_confirmed = args.fx_off_confirmed
                trial.log["excluded_slots"] = sorted(set(args.exclude_slot))
                reports.append((output, trial.log))
                try:
                    if args.prepare_only:
                        states = ("PRE_MATCH_START", "ACTIVE_MATCH")
                        trial.timed("fx-preparation", trial.ensure_fx_disabled, "preparation", states)
                        if args.auto_overhead:
                            trial.prepare_automatic_overhead(states)
                        elif args.camera_profile == "angled":
                            trial.reset_camera(8, states=states, control=args.zoom_control)
                        else:
                            frame, _, _ = trial.active("overhead-manual-check", states=states)
                            if not matches_camera_profile(frame, "overhead"):
                                raise TrialStopped("Manual overhead pose did not match the reference")
                        trial.ensure_fx_disabled("preparation-end", states)
                        trial.log["technical_outcome"] = "prepared"
                        session["outcome"] = "prepared"
                        break
                    scene, current_route, registration, initial = trial.initialize(
                        baseline, reference, fit, geometry, prep_config, True, args.zoom_control)
                    trial.loadout = trial.discover_roster(config["loadout"], args.exclude_slot, args.copies_per_slot)
                    trial.run_combat(scene, reference, fit, current_route, registration, initial, config)
                except MatchFinished as end:
                    trial.log.setdefault("combat", {})["outcome"] = str(end)
                    session["outcome"] = str(end)
                finally:
                    profile_dirty |= trial.profile_dirty
                if trial.log.get("combat", {}).get("outcome") != "VICTORY" or index == args.progress_matches:
                    break
                expected_act = trial.log["map_verification"]["act"]+1
                trial.deadline = None
                advance(trial, expected_act=expected_act)
    except (Unavailable, TrialStopped, OSError, ValueError) as error:
        session["stop"] = str(error)
        if reports:
            reports[-1][1]["stop"] = str(error)
    except Exception as error:
        session["stop"] = f"{type(error).__name__}: {error}"
        if reports:
            reports[-1][1]["stop"] = session["stop"]
        raise
    finally:
        capture.close()
        for output, report in reports:
            enabled = [row | {"run_limit": row["target"]} for row in report.get("roster", []) if row["status"] == "enabled"]
            report["placement_summary"] = deployment_summary(report, enabled)
            (output/"report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if progression or not reports:
            session["matches"] = [str(output.relative_to(directory)/"report.json") for output, _ in reports]
            (directory/"report.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
        if profile_dirty:
            save_profile(PROFILE, CHAPTER, None, previous=profile)
    print(directory)
    print(session.get("stop") or session.get("outcome", "unknown"))
    return int("stop" in session)


if __name__ == "__main__":
    raise SystemExit(main())
