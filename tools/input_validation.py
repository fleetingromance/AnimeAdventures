"""Isolated live input observations at a fixed Planet Greenie camera."""
import argparse
import ctypes as ct
from ctypes import wintypes as w
from dataclasses import asdict
import json
import math
import re
import time

import cv2

from src.capture import Capture, FocusUnavailable, Unavailable
from src.images import ROOT, save_image
from src.perception import Detector, OCR, OCR_REGIONS, parse_fields
from src.recording import redact
from src.trial_input import Guard, Key, Input, InputData, TrialInput, TrialStopped, keyboard, mouse


SLOT = (.346, .913)
SLOT_READ = (.318, .867, .374, .965)
COUNT_READ = (.318, .835, .374, .888)


class CandidateChanged(TrialStopped):
    """The synchronized preview lost validity before any ground click."""


class PlacementUnfilled(TrialStopped):
    """The attempt window ended with an unchanged, synchronized preview."""


class UpgradeUnverified(TrialStopped):
    """The panel or one native toggle did not provide a verifiable state."""


class ZoomUnverified(TrialStopped):
    """Camera input stayed within the guard but the expected view did not settle."""


class StrategicCoverageUnverified(CandidateChanged):
    """A valid native placement preview has no verified strategic coverage."""


class Validation:
    match_label = "Planet Greenie Act 2"
    match_hotbar_required = True
    check_fresh_affordability = False
    placement_precheck_frames = 2

    def __init__(self, capture, guard, output, mode):
        self.capture, self.guard, self.output = capture, guard, output
        self.detector = Detector(1)
        self.detector.trace_placement = True
        self.ocr = None
        self.sender = TrialInput(guard, armed=True) if mode in {"select", "place", "auto", "place-auto", "mouse-compare"} else None
        self.user = capture.windows.user
        self.user.GetAsyncKeyState.argtypes = [ct.c_int]
        self.user.GetAsyncKeyState.restype = ct.c_short
        self.user.WindowFromPoint.argtypes = [w.POINT]
        self.user.WindowFromPoint.restype = w.HWND
        self.user.GetAncestor.argtypes = [w.HWND, w.UINT]
        self.user.GetAncestor.restype = w.HWND
        self.log = {"mode": mode, "client": asdict(guard.client),
                    "dpi_scale": guard.client.dpi/96, "desktop": capture.windows.virtual_monitor(),
                    "captures": [], "interactions": [], "focus_events": guard.focus_events}
        self.hud = {}

    def pixels(self, fraction):
        c = self.guard.client
        return tuple(round(v*size) for v, size in zip(fraction, (c.width, c.height)))

    def coordinate(self, expected=None):
        c = self.guard.client
        point = w.POINT()
        if not self.user.GetCursorPos(ct.byref(point)):
            raise TrialStopped("Cannot read physical cursor")
        win = self.user.WindowFromPoint(point)
        root = self.user.GetAncestor(win, 2) if win else None
        result = {"client_px": [point.x-c.x, point.y-c.y], "screen_px": [point.x, point.y],
                  "root_hwnd_at_cursor": root, "over_roblox": root == c.hwnd}
        if expected is not None:
            result.update(requested_client_px=list(expected),
                          requested_screen_px=[expected[0]+c.x, expected[1]+c.y],
                          error_px=math.dist(expected, result["client_px"]))
        return result

    def key_is_down(self, code):
        return bool(self.user.GetAsyncKeyState(code) & 0x8000)

    def frame(self, label=None, expected=None):
        self.guard.check()
        try:
            frame, client = self.capture.grab()
        except FocusUnavailable as error:
            self.guard.retry_capture(error)
            frame, client = self.capture.grab()
        captured_at = time.time()
        if client != self.guard.client:
            raise TrialStopped("Client changed during capture")
        point = self.coordinate(expected)
        cursor = client.position(*point["screen_px"])
        result = self.detector.detect(frame, timestamp=captured_at, text=self.hud, cursor=cursor)
        # The upgrade panel can remain visible underneath the end screen.
        h, w_px = frame.shape[:2]
        end_banner = frame[round(.244*h):round(.306*h), round(.312*w_px):round(.488*w_px)]
        red = ((end_banner[:, :, 2] > 140) & (end_banner[:, :, 1] < 48) & (end_banner[:, :, 0] < 48))
        if red.mean() > .18 and self.confirm_red_defeat(frame):
            result.state.name = "DEFEAT"
        if result.state.name == "PRE_MATCH_START":
            self.log["last_pre_match_at"] = captured_at
        elif result.state.name == "ACTIVE_MATCH" and result.fields.get("wave") == 1:
            self.log.setdefault("wave_1_first_seen_at", captured_at)
        if label:
            safe = redact(frame, result.overlays)
            cv2.drawMarker(safe, tuple(point["client_px"]), (255, 170, 30), cv2.MARKER_CROSS, 18, 1)
            name = f"{len(self.log['captures']):02d}-{label}.png"
            save_image(self.output/name, safe)
            self.log["captures"].append({"image": name, "cursor": point, "state": result.state.name,
                "captured_at": captured_at, "fields": result.fields, "overlays": [asdict(item) for item in result.overlays],
                "placement_diagnostics": self.detector.placement_debug})
        return frame, result, point

    def confirm_red_defeat(self, frame):
        return True

    def read_text(self, frame, regions):
        self.guard.check()
        if self.ocr is None:
            self.ocr = OCR()
        result = self.ocr.read(frame, regions)
        self.guard.check()
        return result

    def check_match(self, *, allow_preview=False, verified_hotbar=None):
        frame, state, _ = self.frame()
        if state.state.name in {"PRE_MATCH_START", "MATCH_LOADING", "MATCH_CONFIRMATION", "UNKNOWN"}:
            self.frame("wait-for-combat")
            deadline = time.monotonic()+36
            while state.state.name != "ACTIVE_MATCH" and time.monotonic() < deadline:
                self.guard.wait(.16)
                frame, state, _ = self.frame()
        for attempt in range(3):
            regions = {"hud": OCR_REGIONS["hud"]}
            if verified_hotbar is None and self.match_hotbar_required:
                regions["hotbar"] = SLOT_READ
            self.hud = self.read_text(frame, regions)
            if verified_hotbar is not None:
                self.hud["hotbar"] = verified_hotbar
            frame, result, _ = self.frame("initial" if attempt == 0 else "match-recheck")
            if result.state.name == "ACTIVE_MATCH" and self.matches_active_map(frame, result.fields):
                break
            self.guard.wait(.35)
        else:
            raise TrialStopped(f"Active {self.match_label} could not be verified")
        if allow_preview and any(item.name == "UNIT_PLACEMENT_PREVIEW" for item in result.overlays):
            return
        self.verify_slot(result)

    def matches_active_map(self, frame, fields):
        return fields.get("chapter", "").casefold() == "planet greenie" and fields.get("act") == 2

    def verify_slot(self, result=None):
        if result is None:
            frame, _, _ = self.frame()
            self.hud = self.read_text(frame, {"hud": OCR_REGIONS["hud"], "hotbar": SLOT_READ})
            _, result, _ = self.frame("slot-verification")
        if "Joan" not in result.fields.get("observed_units", []) or not re.search(r"\b250\s*[¥￥yY]", self.hud.get("hotbar", "")):
            raise TrialStopped("Slot 1 did not verify as 250-yen Joan")

    def held(self, name, down, up, code, seconds):
        row = {"action": name, "requested_hold_ms": round(1000*seconds),
               "os_down_before": self.key_is_down(code)}
        self.log["interactions"].append(row)
        if row["os_down_before"]:
            raise TrialStopped("Input is already physically down")
        started = time.perf_counter()
        row["sent_at"] = time.time()
        self.sender.send([down], up)
        row["down_accepted"] = True
        try:
            self.guard.wait(min(.035, seconds/2))
            row["os_down_while_held"] = self.key_is_down(code)
            self.guard.wait(max(0, seconds-(time.perf_counter()-started)))
        finally:
            row["actual_hold_ms"] = round(1000*(time.perf_counter()-started), 1)
            row["up_accepted"] = self.sender._send([up]) == 1
            if not row["up_accepted"]:
                self.guard.reason = self.guard.reason or "Windows did not deliver the release"
        self.guard.wait(.055)
        row["os_down_after"] = self.key_is_down(code)
        if row["os_down_after"]:
            raise TrialStopped("Input remains down after release")
        return row

    def click(self, name, point, seconds):
        actual = self.coordinate(point)
        if not actual["over_roblox"] or actual["error_px"] > 3:
            raise TrialStopped("Click cursor is not on the verified Roblox target")
        row = self.held(name, mouse(2), mouse(4), 1, seconds)
        row["click_cursor"] = actual
        return row

    def move(self, point, label, *, legacy=False):
        self.frame(f"{label}-before")
        if legacy:
            self.guard.check()
            c = self.guard.client
            if not (0 < point[0] < c.width-1 and 0 < point[1] < c.height-1):
                raise TrialStopped("Legacy cursor target outside the client")
            if not self.guard.dispatch(lambda: self.user.SetCursorPos(c.x+point[0], c.y+point[1]), release=False):
                raise TrialStopped("SetCursorPos rejected the legacy pointer move")
        else:
            self.sender.move(point)
        self.guard.wait(.10)
        _, _, actual = self.frame(f"{label}-after", point)
        if not actual["over_roblox"] or actual["error_px"] > 3:
            raise TrialStopped("Cursor missed the intended physical Roblox point")
        return actual

    def collect_preview(self, label, seconds, *, await_valid=False, expected=None):
        end = time.monotonic()+seconds
        readings = []
        i = 0
        while time.monotonic() < end:
            _, result, cursor = self.frame(f"{label}-{i:02d}" if i == 0 or i % 5 == 0 else None, expected)
            if expected is not None and (not cursor["over_roblox"] or cursor["error_px"] > 3
                                         or result.state.name != "ACTIVE_MATCH"):
                raise TrialStopped("Cursor or match changed while evaluating the placement candidate")
            name = result.fields.get("placement_validity")
            readings.append(name)
            if name == "valid" or (name is not None and not await_valid):
                self.frame(f"{label}-detected")
                return name, readings
            self.guard.wait(.12)
            i += 1
        self.frame(f"{label}-timeout")
        return next((name for name in reversed(readings) if name is not None), None), readings

    def nudge_pointer(self, point):
        _, result, actual = self.frame("placement-pointer-audit", point)
        if result.state.name != "ACTIVE_MATCH" or not actual["over_roblox"] or actual["error_px"] > 3:
            return False
        self.log["interactions"].append({"action": "relative-pointer-nudge", "dx": [8, -8]})
        self.sender.send([mouse(0x2001, x=8)])
        self.guard.wait(.10)
        self.frame("relative-pointer-nudge-out", point)
        self.sender.send([mouse(0x2001, x=-8)])
        self.guard.wait(.10)
        self.frame("relative-pointer-nudge-after", point)
        return True

    def ensure_unselected(self, *, allow_preview=False, states=("ACTIVE_MATCH",)):
        _, result, _ = self.frame()
        blocked = {"CHAT_OPEN", "UNEXPECTED_POPUP", "UNIT_UPGRADE_MENU"}
        if not allow_preview:
            blocked.add("UNIT_PLACEMENT_PREVIEW")
        if any(item.name in blocked for item in result.overlays):
            raise TrialStopped("Clear chat, overlays and any selection before this check")
        if result.state.name not in states:
            raise TrialStopped("Expected match state not confirmed")

    def reset_camera(self, out_steps=None, *, states=("ACTIVE_MATCH",), control="wheel"):
        """Reach the inward zoom limit, then back out without dragging."""
        if control in {"burst-wheel", "burst-keys"}:
            return self.reset_camera_bursts(out_steps, states, control)
        self.ensure_unselected(states=states)
        self.move(self.pixels((.70, .52)), "reset-cursor")
        frame, _, _ = self.frame("reset-before")
        reset = self.log["camera_reset"] = {"control": control}
        for name, delta in (("zoom_in", 120), ("zoom_out", -120)):
            fixed_steps = out_steps if delta < 0 else None
            still = 0
            differences = reset[name] = []
            for step in range(1, (fixed_steps or 20)+1):
                if control == "keys":
                    key, scan = ("I", 0x17) if delta > 0 else ("O", 0x18)
                    self.key_press(f"{name}-{step}-{key}", ord(key), .075, scan)
                else:
                    self.log["interactions"].append({"action": name, "step": step, "wheel_delta": delta})
                    self.sender.send([mouse(0x0800, data=delta)])
                self.guard.wait(.28)
                current, result, _ = self.frame(f"reset-{name}-{step:02d}")
                if result.state.name not in states:
                    raise TrialStopped("Match state changed during camera reset")
                # Compare the world, away from the hotbar and wave banner.
                h, w_px = frame.shape[:2]
                world = (slice(round(.13*h), round(.68*h)), slice(round(.28*w_px), round(.76*w_px)))
                before = cv2.resize(frame[world], (96, 64), interpolation=cv2.INTER_AREA)
                after = cv2.resize(current[world], (96, 64), interpolation=cv2.INTER_AREA)
                change = float(cv2.absdiff(before, after).mean())
                differences.append(round(change, 2))
                still = still + 1 if change < 2.5 else 0
                frame = current
                if fixed_steps and still >= 2:
                    raise ZoomUnverified("The camera stopped responding before reaching the counted endpoint")
                if (still >= 2 or step == fixed_steps) and max(differences) >= 4:
                    self.frame(f"reset-{name}-endpoint")
                    break
                if step == 4 and max(differences) < 4:
                    raise ZoomUnverified(f"No visible camera response during {name}")
            else:
                raise ZoomUnverified(f"No stable endpoint during {name}")
        reset["visual_endpoints_reached"] = True
        reset["outward_endpoint"] = out_steps if out_steps else "limit"

    def send_zoom_burst(self, delta, count, control):
        if not 1 <= count <= 4 or delta not in {-120, 120}:
            raise ValueError("A zoom burst is limited to four detents")
        if control == "burst-wheel":
            self.sender.send([mouse(0x0800, data=delta) for _ in range(count)])
            return
        vk, scan = (ord("I"), 0x17) if delta > 0 else (ord("O"), 0x18)
        down = Input(1, InputData(key=Key(0, scan, 8, 0, 0)))
        up = Input(1, InputData(key=Key(0, scan, 8|2, 0, 0)))
        for _ in range(count):
            self.guard.check()
            if self.key_is_down(vk):
                raise TrialStopped("Zoom key is already physically down")
            self.sender.send([down], up)
            try:
                self.guard.wait(.045)
            finally:
                if self.sender._send([up]) != 1:
                    self.guard.reason = self.guard.reason or "Windows did not release the zoom key"
                    raise TrialStopped(self.guard.reason)

    def reset_camera_bursts(self, out_steps, states, control, *, first_person=None, pitch=None, verify_outward=None):
        if out_steps is None or not 1 <= out_steps <= 20:
            raise ZoomUnverified("Burst zoom requires a bounded counted outward endpoint")
        self.ensure_unselected(states=states)
        self.move(self.pixels((.70, .52)), "reset-cursor")
        record = self.log["camera_reset"] = {"control": control, "bursts": []}

        def observe(label):
            frame, result, _ = self.frame(label)
            if result.state.name not in states or any(
                    item.name in {"CHAT_OPEN", "UNEXPECTED_POPUP"} for item in result.overlays):
                raise TrialStopped("Match state changed during burst camera reset")
            h, w = frame.shape[:2]
            return frame, cv2.resize(frame[round(.24*h):round(.68*h), round(.32*w):round(.76*w)],
                                     (96, 64), interpolation=cv2.INTER_AREA)

        def settled(label):
            previous_sample = None
            differences = []
            for index in range(5):
                self.guard.wait(.08)
                frame, sample = observe(label if index == 0 else None)
                if previous_sample is not None:
                    differences.append(round(float(cv2.absdiff(previous_sample, sample).mean()), 2))
                    if len(differences) >= 2 and max(differences[-2:]) < 2.5:
                        return frame, sample, differences
                previous_sample = sample
            return frame, sample, differences

        _, previous = observe("reset-before")
        for name, delta, counts in (("zoom_in", 120, [4]*7),
                                    ("zoom_out", -120, [min(4, out_steps-i) for i in range(0, out_steps, 4)])):
            started = time.perf_counter()
            moved = False
            still = 0
            for index, count in enumerate(counts, 1):
                self.send_zoom_burst(delta, count, control)
                frame, current, polling = settled(f"reset-{name}-burst-{index}")
                change = float(cv2.absdiff(previous, current).mean())
                previous = current
                moved |= change >= 4
                still = still+1 if change < 2.5 else 0
                record["bursts"].append({"phase": name, "count": count, "change": round(change, 2),
                                         "settling_changes": polling})
                verified_first = delta > 0 and first_person is not None and first_person(frame)
                if delta > 0 and (verified_first or (pitch is None and still >= 2)):
                    if not moved and not verified_first:
                        raise ZoomUnverified("Inward burst zoom had no verified response")
                    break
            else:
                if delta > 0:
                    raise ZoomUnverified("Inward burst zoom did not reach a verified plateau")
            if not moved and (delta < 0 or not verified_first):
                raise ZoomUnverified(f"No visible response during {name}")
            record[f"{name}_ms"] = round((time.perf_counter()-started)*1000, 1)
            if delta > 0 and pitch is not None:
                pitch(observe, settled, record, previous)
                _, previous = observe("reset-pitch-endpoint")
        frame, endpoint, polling = settled("reset-burst-endpoint")
        if len(polling) < 2 or max(polling[-2:]) >= 2.5 or cv2.absdiff(previous, endpoint).mean() >= 2.5:
            raise ZoomUnverified("Outward burst endpoint did not settle")
        if verify_outward is not None and not verify_outward(frame):
            raise ZoomUnverified("Outward endpoint did not match the requested camera framing")
        if verify_outward is None and any(b["change"] < 2.5 for b in record["bursts"] if b["phase"] == "zoom_out"):
            raise ZoomUnverified("Outward burst had an unverified step and no matching endpoint reference")
        record.update(visual_endpoints_reached=True, outward_endpoint=out_steps,
                      outward_detents_verified=False)

    def key_press(self, label, vk, seconds, scan=None):
        if scan is not None:
            def event(flags):
                return Input(1, InputData(key=Key(0, scan, 8|flags, 0, 0)))
            down, up = event(0), event(2)
        else:
            down, up = keyboard(chr(vk)), keyboard(chr(vk), 2)
        return self.held(label, down, up, vk, seconds)

    def cancel(self):
        self.frame("cancel-before")
        self.key_press("cancel-Q", 0x51, .10, 0x10)
        self.guard.wait(.18)
        _, result, _ = self.frame("cancel-after")
        if "placement_validity" in result.fields:
            raise TrialStopped("Preview stayed open after cancel")

    def select(self, keyboards, mouse_ms, ground):
        position, slot = self.pixels(ground), self.pixels(SLOT)
        for mode, milliseconds in keyboards:
            self.ensure_unselected()
            self.move(position, f"{mode}-ground")
            self.frame(f"{mode}-key-before")
            row = self.key_press(f"slot-1-{mode}", 0x31, milliseconds/1000,
                                 0x02 if mode == "scan" else None)
            row["preview"], row["readings"] = self.collect_preview(f"{mode}-key-after", 1.4)
            if row["preview"] is not None:
                self.cancel()
        self.ensure_unselected()
        self.move(slot, "slot-target")
        self.frame("slot-mouse-before", slot)
        row = self.click("slot-1-mouse", slot, mouse_ms/1000)
        self.frame("slot-mouse-after", slot)
        self.move(position, "mouse-ground")
        row["preview"], row["readings"] = self.collect_preview("mouse-preview", 1.8)
        if row["preview"] is not None:
            self.cancel()

    def compare_mouse(self, ground):
        """Cross the two variables that changed since the Stage 1.5 click."""
        slot = self.pixels(SLOT)
        point = self.pixels(ground)
        for legacy, milliseconds in ((True, 55), (False, 55), (True, 120), (False, 120)):
            self.ensure_unselected()
            label = f"{'legacy' if legacy else 'absolute'}-{milliseconds}ms"
            self.move(slot, f"{label}-tile", legacy=legacy)
            self.frame(f"{label}-click-before", slot)
            row = self.click(label, slot, milliseconds/1000)
            self.frame(f"{label}-click-after", slot)
            self.move(point, f"{label}-ground", legacy=legacy)
            row["preview"], row["readings"] = self.collect_preview(f"{label}-preview", 1.25)
            if row["preview"] is not None:
                self.cancel()

    def manual(self, seconds, *, hold=False):
        self.ensure_unselected(allow_preview=hold)
        self.frame("manual-before")
        if hold and self.detector.placement_baseline is None:
            raise TrialStopped("No neutral baseline. Start while Joan is unselected")
        print("MANUAL_READY", flush=True)
        end = time.monotonic()+seconds
        index = 0
        valid_samples = 0
        stable_point = None
        stable_since = 0.
        while time.monotonic() < end:
            _, result, point = self.frame(f"manual-{index:02d}" if index % 5 == 0 else None)
            if result.state.name != "ACTIVE_MATCH":
                raise TrialStopped("Active match ended while waiting for manual designation")
            valid = result.fields.get("placement_validity") == "valid" and point["over_roblox"]
            valid_samples += int(valid)
            self.log["manual_samples"] = {"total": index + 1, "valid": valid_samples}
            if valid and (stable_point is None or math.dist(stable_point, point["client_px"]) > 3):
                stable_point, stable_since = point["client_px"], time.monotonic()
            if not valid:
                stable_point = None
            if valid and (not hold or time.monotonic()-stable_since >= 1):
                self.frame("manual-valid-after")
                self.log["manual_ground_client_px"] = point["client_px"]
                self.log["manual_preview"] = "valid"
                c = self.guard.client
                return (point["client_px"][0]/c.width, point["client_px"][1]/c.height)
            self.guard.wait(.13)
            index += 1
        self.frame("manual-timeout")
        raise TrialStopped("No valid manual preview detected")

    def count(self, frame, region=COUNT_READ, limit=6):
        value = self.read_text(frame, {"hud": region}).get("hud", "")
        match = re.search(rf"(?<!\d)(\d+)\s*/\s*{limit}(?!\d)", value)
        return int(match[1]) if match and int(match[1]) <= limit else None

    def place(self, point, mouse_ms, selection, key_ms, clear_preview=False):
        point = self.pixels(point)
        c = self.guard.client
        if not .13*c.width < point[0] < .79*c.width or not .30*c.height < point[1] < .84*c.height:
            raise TrialStopped("Manually designated ground location is outside the trial bounds")
        if clear_preview and "placement_validity" in self.frame("existing-preview-check")[1].fields:
            self.cancel()
        self.ensure_unselected()
        if clear_preview:
            self.verify_slot()
        if selection == "mouse":
            slot = self.pixels(SLOT)
            self.move(slot, "placement-slot-target")
            self.frame("placement-selection-before", slot)
            self.click("placement-select-joan", slot, mouse_ms/1000)
            self.frame("placement-selection-after", slot)
            self.move(point, "designated-ground")
        else:
            self.move(point, "designated-ground")
            self.frame("placement-selection-before", point)
            self.key_press("placement-select-joan", 0x31, key_ms/1000, 0x02 if selection == "scan" else None)
            self.frame("placement-selection-after", point)
        preview, _ = self.collect_preview("placement-preview", 1.6, await_valid=True)
        if (preview is None and selection == "mouse" and self.log.get("manual_preview") == "valid"
                and self.nudge_pointer(point)):
            preview, _ = self.collect_preview("placement-preview-after-nudge", .75, await_valid=True)
        if preview != "valid":
            raise TrialStopped("Automated selection produced no valid preview at the designated point")
        self.commit_placement(point, mouse_ms, max_attempts=1)

    def commit_placement(self, point, mouse_ms, *, cost=250, count_region=COUNT_READ, limit=6,
                         slot=None, interval_ms=250, timeout_seconds=12, max_attempts=None,
                         expected_count=None, reuse_verified_count=False, reconcile=None, before_first_click=None,
                         authorize_click=None):
        if not 1 <= timeout_seconds <= 20 or not 200 <= interval_ms <= timeout_seconds*1000:
            raise ValueError("Placement retry timeout must be 1–20 s, with an interval of at least 200 ms within it")
        occupied = self.log.setdefault("occupied_points", [])
        completed = self.log.setdefault("completed_slots", [])
        if point in occupied or slot in completed:
            raise TrialStopped("Placement point or deployment slot is already occupied or completed")

        def safe_to_click(result, cursor):
            if (result.state.name != "ACTIVE_MATCH" or not cursor["over_roblox"]
                    or cursor["error_px"] > 3):
                raise TrialStopped("Cursor or match changed during placement")
            if any(item.name in {"CHAT_OPEN", "UNEXPECTED_POPUP", "UNIT_UPGRADE_MENU"} for item in result.overlays):
                raise TrialStopped("An overlay interrupted placement")

        consecutive_valid = 0
        for i in range(self.placement_precheck_frames):
            if before_first_click is not None:
                before_first_click()
            frame, result, actual = self.frame(f"placement-before-{i}", point)
            safe_to_click(result, actual)
            consecutive_valid = consecutive_valid+1 if result.fields.get("placement_validity") == "valid" else 0
            if consecutive_valid == 2:
                break
            if consecutive_valid+self.placement_precheck_frames-i-1 < 2:
                raise CandidateChanged("Ground click requires two visible valid previews at the designated point")
        count_before = expected_count if reuse_verified_count else self.count(frame, count_region, limit)
        if count_before is not None and count_before >= limit:
            raise TrialStopped("Unit is already at its placement limit")
        if expected_count is not None and count_before is not None and count_before != expected_count:
            raise TrialStopped("Visible placement count differs from the verified deployment ledger")
        if not reuse_verified_count:
            if before_first_click is not None:
                before_first_click()
            frame, result, actual = self.frame("final-pre-click", point)
            safe_to_click(result, actual)
            if result.fields.get("placement_validity") != "valid":
                raise CandidateChanged("Preview changed before click")

        data = self.log["placement"] = {"point": point, "count_before": count_before, "attempts": []}
        deadline = time.monotonic()+timeout_seconds
        while time.monotonic() < deadline:
            if before_first_click is not None and not data["attempts"]:
                before_first_click()
            before = result.fields.get("currency")
            if self.check_fresh_affordability and before is not None and before < cost:
                data.update(outcome="insufficient-funds-before-click", currency_before=before, cost=cost)
                raise PlacementUnfilled("insufficient-funds-before-click")
            if authorize_click is not None:
                authorize_click(frame)
            next_click = time.monotonic()+interval_ms/1000
            clicked = self.click("placement-attempt", point, mouse_ms/1000)["sent_at"]
            shot = {"clicked_at": clicked, "currency_before": before, "observations": []}
            data["attempts"].append(shot)
            interrupted = False
            invalid_with_same_count = 0
            safe_rejection = True
            for sample in range(5):
                frame, result, actual = self.frame(f"placement-after-{sample}", point)
                menu = any(item.name == "UNIT_UPGRADE_MENU" for item in result.overlays)
                current = result.fields.get("currency")
                preview = result.fields.get("placement_validity")
                count = self.count(frame, count_region, limit) if not menu and count_before is not None else None
                shot["observations"].append({"preview": preview, "upgrade_panel": menu,
                                             "count": count, "currency": current})
                if result.state.name != "ACTIVE_MATCH":
                    raise TrialStopped("Match ended before placement could be verified")
                count_increased = count_before is not None and count == count_before+1
                if menu or count_increased:
                    return self.placement_receipt(data, slot, clicked, cost, before, current, count, menu)
                safe_to_click(result, actual)
                if count is not None and count != count_before and reconcile is None:
                    raise TrialStopped("Placement count changed unexpectedly after click")
                spend_signal = before is not None and current is not None and before-current >= cost/2
                interrupted |= (preview != "valid" or spend_signal or
                                (reconcile is not None and (count is None or count != count_before)))
                safe_rejection &= not spend_signal and (
                    preview == "valid" or (preview == "invalid" and count_before is not None and count == count_before))
                if preview == "invalid" and count_before is not None and count == count_before:
                    invalid_with_same_count += 1
                if not interrupted and sample >= 1:
                    break
                if sample < 4:
                    self.guard.wait(.12 if interrupted else max(0., next_click-time.monotonic()))
            if interrupted:
                if safe_rejection and preview == "invalid" and invalid_with_same_count >= 2:
                    raise CandidateChanged("Candidate became invalid and placement count stayed unchanged")
                if reconcile is not None:
                    count, menu = reconcile(data, shot)
                    return self.placement_receipt(data, slot, clicked, cost, before, current, count, menu)
                raise TrialStopped("Placement outcome uncertain after click. Further clicks withheld")
            if max_attempts is not None and len(data["attempts"]) >= max_attempts:
                raise TrialStopped("Placement attempt limit reached without a verified purchase")
        raise PlacementUnfilled("Placement retry timed out without a verified purchase")

    def placement_receipt(self, data, slot, clicked, cost, before, current, count, menu):
        self.log["occupied_points"].append(data["point"])
        if slot is not None:
            self.log["completed_slots"].append(slot)
        net_spend = before-current if before is not None and current is not None else None
        data.update(verified=True, upgrade_panel=menu, count_after=count,
                    evidence=["upgrade-panel"] if menu else ["placement-count"],
                    clicked_at=clicked, currency_before=before, currency_after=current,
                    currency_net_spend=net_spend,
                    implied_income=cost-net_spend if net_spend is not None and net_spend <= cost else None)
        if "wave_1_first_seen_at" in self.log:
            data["seconds_from_wave_1_first_seen"] = round(clicked-self.log["wave_1_first_seen_at"], 3)
        return data

    def auto(self, milliseconds):
        self.move(self.pixels((.72, .68)), "auto-neutral-cursor")
        frame, result, _ = self.frame("auto-before")
        if result.state.name != "ACTIVE_MATCH" or not any(item.name == "UNIT_UPGRADE_MENU" for item in result.overlays):
            raise UpgradeUnverified("Auto-upgrade needs the unit panel and a verified Off state")
        status = result.fields.get("auto_upgrade")
        if status not in {"off", "on", "max"}:
            text = self.read_text(frame, {"auto_status": OCR_REGIONS["auto_status"]})
            status = parse_fields(text).get("auto_upgrade")
        if status in {"on", "max"}:
            self.log["auto"] = {"statuses": [status], "verified_on": status == "on",
                                "reached_max": status == "max", "already_enabled": True}
            return
        if status != "off":
            raise UpgradeUnverified("Auto-upgrade status is unreadable")
        self.check_upgrade_budget()
        self.key_press("auto-toggle-T-once", 0x54, milliseconds/1000, 0x14)
        reads = []
        for i, delay in enumerate((.06,.12,.25,.50)):
            self.guard.wait(delay)
            next_frame, result, _ = self.frame(f"auto-after-{i}")
            reads.append(result.fields.get("auto_upgrade"))
            if reads[-1] in {"on", "max"}:
                break
        if reads[-1] not in {"on", "max"}:
            words = self.read_text(next_frame, {"auto_status": OCR_REGIONS["auto_status"]})
            found = re.search(r"auto\s*:?\s*(on|off|max)", words.get("auto_status", ""), re.I)
            if found:
                reads.append(found[1].lower())
        self.log["auto"] = {"statuses": reads, "verified_on": "on" in reads,
                            "reached_max": "max" in reads}
        if not ({"on", "max"} & set(reads)):
            raise UpgradeUnverified("Auto-upgrade state did not verify after the single toggle")

    def check_upgrade_budget(self):
        pass

    def post_count(self, ground, milliseconds):
        """Read the count while the slot is selected. Send no ground click."""
        if self.frame("count-panel-before")[1].state.name != "ACTIVE_MATCH":
            raise TrialStopped("Match ended before post-placement count")
        slot = self.pixels(SLOT)
        self.move(slot, "count-slot")
        self.click("count-reselect-joan", slot, milliseconds/1000)
        self.frame("count-slot-click-after", slot)
        self.move(self.pixels(ground), "count-ground")
        reading, _ = self.collect_preview("count-preview", 1.5)
        if reading is not None:
            frame, _, _ = self.frame("post-placement-count")
            self.log["placement"]["count_after"] = self.count(frame)
            self.cancel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["preflight", "select", "manual", "place", "auto", "place-auto", "mouse-compare"])
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--key-ms", type=int, default=120)
    parser.add_argument("--mouse-ms", type=int, default=120)
    parser.add_argument("--keyboard", choices=["both", "virtual", "scan"], default="both")
    parser.add_argument("--ground", nargs=2, type=float)
    parser.add_argument("--selection", choices=["mouse", "scan", "virtual"], default="mouse")
    parser.add_argument("--clear-preview", action="store_true")
    parser.add_argument("--designate", action="store_true", help="Wait for a manual cyan preview, then use that point")
    parser.add_argument("--reset-camera", action="store_true", help="Survey both zoom limits before designation")
    parser.add_argument("--zoom-out-steps", type=int, choices=range(3, 13),
                        metavar="3–12", help="Use a counted outward endpoint after the inward zoom limit")
    parser.add_argument("--seconds", type=int, default=40)
    args = parser.parse_args()
    if not args.arm:
        parser.error("Run only after explicit approval. Pass --arm to acknowledge this trial.")
    if not (60 <= args.key_ms <= 500 and 60 <= args.mouse_ms <= 500 and 5 <= args.seconds <= 55):
        parser.error("Hold bounds are 60–500 ms and the manual window is 5–55 seconds")
    if args.designate and args.mode not in {"place", "place-auto"}:
        parser.error("--designate requires a placement trial")
    if args.reset_camera and (not args.designate or args.selection != "mouse" or args.ground is not None):
        parser.error("--reset-camera requires fresh --designate and mouse selection")
    if args.zoom_out_steps is not None and not args.reset_camera:
        parser.error("--zoom-out-steps requires --reset-camera")
    if args.mode in {"place", "place-auto", "mouse-compare"} and args.ground is None and not args.designate:
        parser.error("One explicit normalized ground point is required for placement")
    output = ROOT/"diagnostics"/f"input-validation-{args.mode}-{time.time_ns()}"
    output.mkdir(parents=True)
    capture, process = None, None
    info = {"mode": args.mode}
    try:
        capture = Capture()
        deadline = time.monotonic()+12
        while True:
            try:
                _, client = capture.grab()
                break
            except Unavailable:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.16)
        guard = Guard(capture.windows, client)
        with guard.monitor():
            process = Validation(capture, guard, output, args.mode)
            info = process.log
            process.check_match(allow_preview=(args.designate or args.clear_preview) and not args.reset_camera)
            if args.mode == "select":
                styles = ("virtual", "scan") if args.keyboard == "both" else (args.keyboard,)
                process.select([(style, args.key_ms) for style in styles], args.mouse_ms,
                               args.ground or (.416, .57))
            elif args.mode == "manual":
                process.manual(args.seconds)
            elif args.mode == "mouse-compare":
                process.compare_mouse(args.ground)
            elif args.mode in {"place", "place-auto"}:
                if args.reset_camera:
                    process.reset_camera(args.zoom_out_steps)
                ground = process.manual(args.seconds, hold=True) if args.designate else args.ground
                process.place(ground, args.mouse_ms, args.selection, args.key_ms,
                              args.clear_preview or args.designate)
                if args.mode == "place-auto":
                    process.auto(args.key_ms)
                    process.post_count(ground, args.mouse_ms)
            elif args.mode == "auto":
                process.auto(args.key_ms)
    except (TrialStopped, Unavailable, OSError, ValueError) as error:
        info["stop"] = str(error)
    finally:
        if capture:
            capture.close()
        (output/"report.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(output)
    print(json.dumps({name: value for name, value in info.items() if name != "captures"}, indent=2))
    return 1 if "stop" in info else 0


if __name__ == "__main__":
    raise SystemExit(main())

