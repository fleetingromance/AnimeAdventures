"""Guarded navigation from a verified victory to the next story match."""

import math
import time

import cv2

from src.images import crop
from src.perception import OCR
from src.trial_input import TrialStopped


DIALOG = (.17, .19, .83, .90)


def labeled_button(frame, labels, expected, *, red=False):
    matches = []
    for label, box in labels:
        if " ".join(label.casefold().split()) not in expected:
            continue
        x1, y1, x2, y2 = box
        margin = (y2-y1)*.40
        patch = crop(frame, (max(0., x1-margin), max(0., y1-margin),
                             min(1., x2+margin), min(1., y2+margin)))
        if not patch.size:
            continue
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        if red:
            color = cv2.inRange(hsv, (0, 115, 90), (12, 255, 255)) | cv2.inRange(
                hsv, (169, 115, 90), (179, 255, 255))
        else:
            color = cv2.inRange(hsv, (32, 115, 90), (88, 255, 255))
        if cv2.countNonZero(color) >= .40*color.size:
            matches.append(((x1+x2)/2, (y1+y2)/2))
    return matches[0] if len(matches) == 1 else None


def reward_dismissal(frame, labels):
    prompts = [box for label, box in labels if " ".join(label.casefold().strip("() ").split())
               == "click anywhere to continue"]
    if len(prompts) == 1:
        x1, y1, x2, y2 = prompts[0]
        return (x1+x2)/2, (y1+y2)/2
    return labeled_button(frame, labels, {"continue", "close", "claim", "ok"})


def advance(trial, seconds=60, *, expected_act=None):
    trial.combat_active = False
    trial.hud = {}
    trial.ocr = trial.ocr or OCR()
    actions = trial.log.setdefault("story_navigation", [])
    next_sent = level_sent = False
    seen_loading = False
    arrival_streak = 0
    deadline = time.monotonic()+seconds

    def target(frame, detection):
        state = detection.name
        if (state not in {"WORLD_SKIP_CONFIRMATION", "VICTORY", "ITEM_REWARD", "POST_MATCH_NAVIGATION", "UNKNOWN"}
                or (not next_sent and state not in {"WORLD_SKIP_CONFIRMATION", "VICTORY"})):
            return None, None
        region = DIALOG
        if state == "WORLD_SKIP_CONFIRMATION":
            if not detection.bbox:
                return None, None
            x1, _, x2, bottom = detection.bbox
            region = (max(0., x1-.10), bottom, min(1., x2+.10), min(1., bottom+.18))
        labels = list(trial.ocr.locate(frame, region))
        if state == "VICTORY" and not next_sent:
            return "next", labeled_button(frame, labels, {"next"})
        if state == "WORLD_SKIP_CONFIRMATION":
            return "decline-world-skip", labeled_button(frame, labels, {"cancel", "decline", "no"}, red=True)
        if state == "ITEM_REWARD" and next_sent:
            return "dismiss-reward", reward_dismissal(frame, labels)
        if state in {"POST_MATCH_NAVIGATION", "UNKNOWN"} and next_sent and not level_sent:
            words = {" ".join(label.casefold().split()) for label, _ in labels}
            if state == "POST_MATCH_NAVIGATION" or words & {"replay", "return to lobby", "back to lobby", "lobby"}:
                return "next-level", labeled_button(frame, labels, {"next level"})
        return None, None

    while time.monotonic() < deadline:
        frame, result, _ = trial.frame()
        state = result.state.name
        if any(item.name == "UNEXPECTED_POPUP" for item in result.overlays):
            raise TrialStopped("Unexpected popup during story navigation")
        if level_sent and state == "MATCH_LOADING":
            seen_loading = True
        act = getattr(result, "fields", {}).get("act") if state == "ACTIVE_MATCH" else None
        active_arrival = state == "ACTIVE_MATCH" and (
            (act == expected_act if act is not None and expected_act is not None else seen_loading))
        if level_sent and (state == "PRE_MATCH_START" or active_arrival):
            arrival_streak += 1
            if arrival_streak >= 2:
                trial.log["story_arrival"] = {"state": state, "act": act, "expected_act": expected_act,
                                               "loading_seen": seen_loading}
                trial.frame("story-arrival")
                return
        else:
            arrival_streak = 0
        if state in {"DEFEAT", "DISCONNECTED"} or (state == "PRE_MATCH_START" and not level_sent):
            raise TrialStopped(f"Unexpected {state} during story navigation")
        action, fraction = target(frame, result.state)
        if fraction is None or (actions and actions[-1]["action"] == action):
            trial.guard.wait(.3)
            continue
        point = trial.pixels(fraction)
        trial.move(point, f"story-{action}")
        fresh, check, _ = trial.frame(f"story-{action}-before", point)
        if check.state.name != state or any(item.name in {"CHAT_OPEN", "UNEXPECTED_POPUP"} for item in check.overlays):
            raise TrialStopped("Story screen changed before navigation click")
        confirmed_action, confirmed = target(fresh, check.state)
        if confirmed_action != action or confirmed is None or math.dist(trial.pixels(confirmed), point) > 3:
            raise TrialStopped("Story navigation target could not be reverified")
        trial.click(f"story-{action}", point, .10)
        actions.append({"action": action, "point": point, "at": time.time()})
        next_sent |= action == "next"
        level_sent |= action == "next-level"
        trial.frame(f"story-{action}-after")
    raise TrialStopped("Timed out waiting for a verified story navigation screen")
