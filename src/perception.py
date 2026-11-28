"""Reference-backed anchors and a separate, slower local text pass."""
from dataclasses import asdict, dataclass, field
import json
import re
import time

import cv2
import numpy as np

from .images import ROOT, crop, normalized, pixels, read_image
from .hud import MatchHUD
from .placement import contextual_validity, preview_delta

STATES = (
    "LOBBY", "COLLECTION", "STAGE_SELECTION", "WORLD_SKIP_CONFIRMATION",
    "MATCH_CONFIRMATION", "MATCH_LOADING", "PRE_MATCH_START", "ACTIVE_MATCH",
    "VICTORY", "DEFEAT", "ITEM_REWARD", "POST_MATCH_NAVIGATION", "DISCONNECTED", "UNKNOWN",
)
OVERLAYS = (
    "UNIT_PLACEMENT_PREVIEW", "UNIT_UPGRADE_MENU", "SKIP_WAVE_PROMPT",
    "CHAT_OPEN", "UNEXPECTED_POPUP",
)
SIZE = (960, 540)

# Boxes are fractions of client dimensions. Each template contains a stable UI label or icon.
ANCHORS = {
    "victory": ("victory", (.28, .23, .52, .31), (.17, .15, .63, .47)),
    "reward": ("item", (.435, .785, .57, .869), (.25, .64, .78, .94)),
    "world_skip": ("worldskipprompt", (.423, .425, .587, .464), (.27, .31, .71, .60)),
    "world_list": ("stageui", (.826, .259, .967, .301), (.72, .15, 1, .46)),
    "world_list_act": ("actualstageui", (.823, .264, .967, .30), (.72, .15, 1, .46)),
    "match_confirm": ("startui", (.402, .719, .542, .801), (.30, .61, .67, .92)),
    "vote_start": ("betterroundstartui", (.454, .072, .545, .111), (.33, .02, .68, .28)),
    "skip_wave": ("duringround", (.821, .361, .90, .396), (.71, .27, .98, .53)),
    "wave": ("duringround", (.222, .056, .264, .091), (.13, .015, .45, .15)),
    "lobby": ("playlo", (.014, .347, .102, .508), (0, .25, .19, .66)),
    "lobby_right": ("playlo", (.951, .662, .983, .721), (.86, .53, 1, .86)),
    "lobby_play": ("playui", (.306, .369, .681, .431), (.20, .28, .85, .55)),
    "chat": ("duringround", (.016, .039, .203, .067), (0, .01, .27, .23)),
    "chat_start": ("startui", (.013, .049, .168, .099), (0, .01, .31, .28)),
    "chat_reward": ("item", (.012, .102, .167, .164), (0, .03, .30, .30)),
    "skip_close": ("duringround", (.893, .342, .913, .371), (.86, .28, .96, .49)),
    "tournament_popup": ("@tournament-popup-title", (0, 0, 1, 1), (.70, .31, .97, .65)),
    "match_start_live": ("@live-hud/match-start", (0, 0, 1, 1), (.36, .69, .64, .85)),
    "teleporting": ("@live-hud/teleporting", (0, 0, 1, 1), (.36, .69, .64, .85)),
    "loading_logo": ("@live-hud/loading-logo", (0, 0, 1, 1), (.03, .74, .35, .98)),
    "wave_loading": ("@live-hud/wave-loading", (0, 0, 1, 1), (.60, .056, .76, .116)),
    "upgrade_target": ("@live-hud/upgrade-target", (0, 0, 1, 1), (0, .56, .13, .72)),
    "upgrade_target_alt": ("@live-hud/upgrade-target-alt", (0, 0, 1, 1), (0, .56, .13, .72)),
    "upgrade_damage": ("@live-hud/upgrade-damage", (0, 0, 1, 1), (0, .55, .15, .71)),
    "upgrade_sell": ("@live-hud/upgrade-sell", (0, 0, 1, 1), (.03, .56, .18, .72)),
    "auto_off": ("@live-hud/auto-off", (0, 0, 1, 1), (.095, .51, .27, .62)),
    "auto_off_alt": ("@live-hud/auto-off-alt", (0, 0, 1, 1), (.095, .51, .27, .62)),
    "auto_max": ("@live-hud/auto-max", (0, 0, 1, 1), (.095, .51, .27, .62)),
}
PLACEMENT_HINTS = {
    name: (f"@live-hud/{name}", (0, 0, 1, 1), (0, 0, 1, 1))
    for name in ("place-hint", "place-red-hint", "rotate-hint")
}
PRIMARY = {
    "victory": ("VICTORY", .68), "reward": ("ITEM_REWARD", .74),
    "world_skip": ("WORLD_SKIP_CONFIRMATION", .69),
    "world_list": ("STAGE_SELECTION", .73), "world_list_act": ("STAGE_SELECTION", .73),
    "match_confirm": ("MATCH_CONFIRMATION", .76), "vote_start": ("PRE_MATCH_START", .72),
    "match_start_live": ("MATCH_CONFIRMATION", .83),
    "teleporting": ("MATCH_LOADING", .79), "loading_logo": ("MATCH_LOADING", .78),
    "wave_loading": ("MATCH_LOADING", .82),
    "wave": ("ACTIVE_MATCH", .78), "lobby": ("LOBBY", .70), "lobby_play": ("LOBBY", .74),
    "lobby_right": ("LOBBY", .71),
}
OCR_ONLY = {
    "COLLECTION": ("equip", "collection"), "DEFEAT": ("defeat",),
    "POST_MATCH_NAVIGATION": ("next level", "replay", "return to lobby"),
    "DISCONNECTED": ("disconnected", "error code"),
    "MATCH_LOADING": ("teleporting", "please wait"),
}


@dataclass
class Detection:
    name: str
    confidence: float
    timestamp: float
    bbox: tuple | None = None
    evidence: tuple = ()
    text: str | None = None
    buttons: dict = field(default_factory=dict)


@dataclass
class Result:
    state: Detection
    overlays: list
    fields: dict = field(default_factory=dict)
    ocr: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def scaled(frame):
    return cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA)


def features(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_32F, ksize=1)


def load_templates(anchors):
    result = {}
    frames = {}
    for name, (source, box, search) in anchors.items():
        if source not in frames:
            if source.startswith("@"):
                frames[source] = read_image(ROOT/"references"/f"{source[1:]}.png")
            else:
                frames[source] = scaled(read_image(ROOT/"references"/f"{source}.png"))
        patch = features(crop(frames[source], box))
        templates = []
        for factor in (.88, .94, 1, 1.06, 1.14):
            templates.append(cv2.resize(patch, None, fx=factor, fy=factor))
        result[name] = (search, templates)
    return result


def find_anchor(image, templates):
    roi, variants = templates
    x, y, _, _ = pixels(roi, image.shape)
    scene = crop(image, roi)
    best = (-1., None)
    for patch in variants:
        if patch.shape[0] > scene.shape[0] or patch.shape[1] > scene.shape[1]:
            continue
        correlation = cv2.matchTemplate(scene, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(correlation)
        if score > best[0]:
            h, w = patch.shape
            best = (float(score), normalized((x+dx, y+dy, x+dx+w, y+dy+h), image.shape))
    return best


def popup_buttons(frame, search, timestamp):
    hsv = cv2.cvtColor(crop(frame, search), cv2.COLOR_BGR2HSV)
    buttons = {}
    bands = {"yes": [((36, 115, 85), (90, 255, 255))],
             "no": [((0, 140, 95), (12, 255, 255)), ((170, 140, 95), (179, 255, 255))]}
    left, top, _, _ = pixels(search, frame.shape)
    for name, ranges in bands.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in ranges:
            mask |= cv2.inRange(hsv, low, high)
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        shapes = [(x, y, w, h, area) for x, y, w, h, area in stats[1:]
                  if w >= 13 and 2 <= w / max(h, 1) <= 9 and area >= w * h * .5]
        if shapes:
            x, y, w, h, area = max(shapes, key=lambda item: item[-1])
            box = normalized((left+x, top+y, left+x+w, top+y+h), frame.shape)
            buttons[name] = asdict(Detection(name, min(.95, area / (w*h)), timestamp, box,
                                             ("colored button within vote panel",)))
    return buttons


class Detector:
    trace_placement = False
    placement_debug = None
    contextual_placement = False
    overhead_placement = False
    def __init__(self, confirm_frames=2):
        self.templates = load_templates(ANCHORS)
        self.placement_templates = load_templates(PLACEMENT_HINTS)
        self.hud = MatchHUD()
        config = json.loads((ROOT/"config/settings.json").read_text(encoding="utf-8"))
        self.unit_names = [unit["unit"] for unit in config["loadout"]]
        self.confirm_frames = max(1, confirm_frames)
        self.reset()

    def reset(self):
        self.last = ""
        self.streak = 0
        self.placement_baseline = None

    def detect_placement(self, image, frame, cursor, timestamp):
        if cursor is None or not all(0 <= coord < 1 for coord in cursor):
            return None, False
        x, y = cursor
        roi = (max(0, x-.025), max(0, y-.02), min(1, x+.15), min(1, y+.15))
        hints = {name: find_anchor(image, (roi, variants))
                 for name, (_, variants) in self.placement_templates.items()}
        first = max(hints["place-hint"], hints["place-red-hint"], key=lambda value: value[0])
        rotate = hints["rotate-hint"]
        score, box = max(first, rotate, key=lambda value: value[0])
        debug = None
        if self.trace_placement:
            debug = self.placement_debug = {
                "controls": {name: {"score": value[0], "bbox": value[1]} for name, value in hints.items()},
                "context_threshold": .65, "context_passed": score >= .65,
                "baseline_present": self.placement_baseline is not None, "reason": "controls-below-threshold",
            }
        if score < .65:
            return None, False
        # The contextual hint gates the color probe. A selected unit's range also glows
        # cyan, and restricted terrain can be bright red beside a valid placement.
        indication, preview = "unknown", None
        if debug is not None:
            debug["reason"] = "no-neutral-baseline"
        if self.placement_baseline is not None:
            before = self.placement_baseline
            previous = before[153:230, 490:620]
            current = frame[153:230, 490:620]
            scene_delta = float(np.median(cv2.absdiff(previous, current)))
            if debug is not None:
                debug.update(scene_delta=scene_delta, scene_threshold=13,
                             reason="cursor-outside-probe" if y >= .855 else "scene-difference")
            if y < .855 and scene_delta < 13:
                preview = preview_delta(before, frame, cursor, radius=48, ring=True,
                                        inspect_arc=self.contextual_placement, overhead=self.overhead_placement)
                indication = {"cyan": "valid", "red": "invalid"}.get(preview.indication, "unknown")
                place_score, red_score = hints["place-hint"][0], hints["place-red-hint"][0]
                reason = {"valid": "cyan-ring", "invalid": "red-ring",
                          "unknown": "ring-evidence-inconclusive"}[indication]
                if self.overhead_placement:
                    cyan, red = preview.overhead_cyan, preview.overhead_red
                    if cyan >= 5 and cyan-red >= 2:
                        indication, reason = "valid", "overhead-cyan-ground-ring"
                    elif red >= 5 and cyan <= 2:
                        indication, reason = "invalid", "overhead-red-ground-ring"
                    else:
                        indication, reason = contextual_validity(preview, place_score, red_score)
                        if reason == "red-place-control":
                            indication, reason = "unknown", "overhead-ground-ring-inconclusive"
                elif self.contextual_placement:
                    indication, reason = contextual_validity(preview, place_score, red_score)
                if debug is not None:
                    red, cyan, minimum = preview.red_pixels, preview.cyan_pixels, preview.minimum_pixels
                    debug.update(reason=reason,
                                 ring={"red_pixels": red, "cyan_pixels": cyan, "minimum_pixels": minimum,
                                       "dominance_factor": 2, "cyan_arc_sectors": preview.cyan_arc_sectors,
                                       "red_arc_sectors": preview.red_arc_sectors,
                                       "cyan_coherent_sectors": preview.cyan_run,
                                       "red_coherent_sectors": preview.red_run,
                                       "overhead_cyan_sectors": preview.overhead_cyan,
                                       "overhead_red_sectors": preview.overhead_red,
                                       "red_passed": red >= max(minimum, 2*cyan),
                                       "cyan_passed": cyan >= max(minimum, 2*red)})
        evidence = ("cursor-adjacent placement controls",)
        if preview:
            evidence += (f"local ring change: red={preview.red_pixels}, cyan={preview.cyan_pixels}",)
        return Detection("UNIT_PLACEMENT_PREVIEW", score, timestamp,
                         preview.bbox if preview else box, evidence, indication), True

    def detect(self, frame, timestamp=None, text=None, cursor=None):
        self.placement_debug = None
        timestamp = time.time() if timestamp is None else timestamp
        text = text or {}
        canonical = scaled(frame)
        image = features(canonical)
        matches = {name: find_anchor(image, self.templates[name]) for name in PRIMARY}
        candidates = {}
        for key, (name, minimum) in PRIMARY.items():
            score, box = matches[key]
            previous = candidates.get(name)
            if score >= minimum and (previous is None or score > previous.confidence):
                candidates[name] = Detection(name, score, timestamp, box, (f"reference:{key}",))
        fields = parse_fields(text, self.unit_names)
        wave = self.hud.wave(frame)
        if wave is not None:
            if wave > 0:
                candidates["ACTIVE_MATCH"] = Detection("ACTIVE_MATCH", .91, timestamp,
                                                       OCR_REGIONS["hud"], ("HUD wave digits and health bar",))
                fields["wave"] = wave
                candidates.pop("MATCH_LOADING", None)
            else:
                candidates["MATCH_LOADING"] = Detection("MATCH_LOADING", .91, timestamp,
                                                         OCR_REGIONS["hud"], ("HUD wave zero",))
        if "ACTIVE_MATCH" not in candidates and {"wave", "base_health"} <= fields.keys():
            candidates["ACTIVE_MATCH"] = Detection("ACTIVE_MATCH", .70, timestamp, OCR_REGIONS["hud"],
                                                   ("provisional OCR wave and health",), text.get("hud"))
        center = text.get("dialog", "").lower()
        for name, phrases in OCR_ONLY.items():
            if all(re.search(r"\b" + re.escape(phrase) + r"\b", center) for phrase in phrases):
                candidates[name] = Detection(name, .70, timestamp, OCR_REGIONS["dialog"],
                                             ("provisional OCR phrase match",), center)
        priority = ("VICTORY", "ITEM_REWARD", "WORLD_SKIP_CONFIRMATION",
                    "DISCONNECTED", "DEFEAT", "POST_MATCH_NAVIGATION", "PRE_MATCH_START",
                    "MATCH_LOADING", "MATCH_CONFIRMATION", "COLLECTION", "STAGE_SELECTION",
                    "ACTIVE_MATCH", "LOBBY")
        options = [candidates[name] for name in priority if name in candidates]
        detection = options[0] if options else Detection(
            "UNKNOWN", 0., timestamp, evidence=("no confirmed UI anchor",))
        visible = detection.name
        if visible in {"PRE_MATCH_START", "ACTIVE_MATCH", "MATCH_LOADING"}:
            cash = self.hud.currency(frame)
            if cash is not None:
                fields["currency"] = cash
        if visible in {"PRE_MATCH_START", "MATCH_LOADING"}:
            fields.pop("wave", None)
        if visible == "PRE_MATCH_START" and detection.bbox:
            x1, _, x2, bottom = detection.bbox
            detection.buttons = popup_buttons(canonical, (x1-.06, bottom+.015, x2+.06, bottom+.105), timestamp)
        if detection.name != self.last:
            self.last, self.streak = detection.name, 0
        self.streak += 1
        if detection.name != "UNKNOWN" and self.streak < self.confirm_frames:
            detection = Detection("UNKNOWN", 0., timestamp, evidence=("awaiting temporal confirmation",))
        overlays = []
        for key, name, threshold in (("skip_wave", "SKIP_WAVE_PROMPT", .67),
                                      ("chat", "CHAT_OPEN", .76),
                                      ("chat_start", "CHAT_OPEN", .76),
                                      ("chat_reward", "CHAT_OPEN", .76),
                                      ("tournament_popup", "UNEXPECTED_POPUP", .74)):
            if key == "skip_wave" and "ACTIVE_MATCH" not in candidates:
                continue
            score, box = find_anchor(image, self.templates[key])
            if (score >= threshold and (key != "skip_wave" or "ACTIVE_MATCH" in candidates)
                    and name not in {item.name for item in overlays}):
                buttons = {}
                if key == "skip_wave":
                    x1, y1, x2, y2 = box
                    buttons = popup_buttons(canonical, (max(0, x1-.04), y2, min(1, x2+.06),
                                                         min(1, y2+.085)), timestamp)
                    close_score, close_box = find_anchor(image, self.templates["skip_close"])
                    if close_score > .72:
                        buttons["close"] = asdict(Detection("close", close_score, timestamp, close_box,
                                                           ("reference:skip_close",)))
                overlays.append(Detection(name, score, timestamp, box, (f"reference:{key}",),
                                          buttons=buttons))
        menu_score = 0.
        auto_scores = {}
        if visible == "ACTIVE_MATCH":
            sell = find_anchor(image, self.templates["upgrade_sell"])[0]
            damage = find_anchor(image, self.templates["upgrade_damage"])[0]
            target, target_box = find_anchor(image, self.templates["upgrade_target"])
            if target < .85:
                target, target_box = max((target, target_box), find_anchor(image, self.templates["upgrade_target_alt"]),
                                         key=lambda match: match[0])
            menu_score = min(sell, max(target, damage))
            if menu_score < .72 and target >= .85:
                _, y1, x2, y2 = target_box
                # Sell text shifts with the changing price. Require the fixed
                # target control and the separate, adjacent red button shape.
                buttons = popup_buttons(canonical, (x2+.002, y1-.004, min(1., x2+.076), y2+.004), timestamp)
                if "no" in buttons:
                    menu_score = target
            if max(target, damage) >= .72:
                auto_scores = {label: find_anchor(image, self.templates[key])[0]
                               for key, label in (("auto_off", "off"), ("auto_max", "max"))}
                if auto_scores["off"] < .85:
                    auto_scores["off"] = max(auto_scores["off"], find_anchor(image, self.templates["auto_off_alt"])[0])
                menu_score = max(menu_score, min(max(target, damage), max(auto_scores.values())))
        if visible == "ACTIVE_MATCH" and menu_score >= .72:
            overlays.append(Detection("UNIT_UPGRADE_MENU", menu_score, timestamp,
                                      OCR_REGIONS["upgrade"], ("upgrade-panel controls",)))
            states = sorted((score, label) for label, score in auto_scores.items())
            if states[-1][0] >= .74 and states[-1][0]-states[0][0] >= .05:
                fields["auto_upgrade"] = states[-1][1]
            elif fields.get("auto_upgrade") != "on":
                fields.pop("auto_upgrade", None)
        else:
            fields.pop("auto_upgrade", None)
            if visible == "ACTIVE_MATCH":
                overlay, is_preview = self.detect_placement(image, canonical, cursor, timestamp)
                if overlay:
                    overlays.append(overlay)
                    fields["placement_validity"] = overlay.text
                if not is_preview and cursor is not None:
                    self.placement_baseline = canonical
            elif visible == "PRE_MATCH_START":
                self.placement_baseline = canonical
            else:
                self.placement_baseline = None
        return Result(detection, overlays, fields, text)


OCR_REGIONS = {
    "hud": (.20, 0, .78, .12),
    "enemies": (.83, .18, 1, .40),
    "currency": (.445, .80, .555, .925),
    "hotbar": (.31, .865, .69, .972),
    "upgrade": (.012, .542, .29, .674),
    "auto_status": (.148, .545, .211, .580),
    "dialog": (.26, .20, .77, .80),
}


def parse_fields(text, unit_names=()):
    hud = text.get("hud", "")
    fields = {}
    patterns = (
        ("act", hud, r"act\s*(\d+)"),
        ("wave", hud, r"\bwave\s*(\d+)"),
        ("enemies", text.get("enemies", ""), r"enemies\s*remaining\s*:?\s*[x×]?\s*(\d+)"),
        ("currency", text.get("currency", ""), r"(?<!\w)([\d,]+)\s*[¥￥y](?!\w)"),
    )
    for name, region, pattern in patterns:
        match = re.search(pattern, region, re.I)
        if match:
            fields[name] = int(match[1].replace(",", ""))
    health = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", hud)
    if health:
        value, maximum = map(float, health.groups())
        if 0 <= value <= maximum and maximum > 0:
            fields["base_health"] = [value, maximum]
    chapter = re.search(r"^([a-z][a-z '.-]+?)\s*[:| -]*act\s*\d+", hud, re.I | re.M)
    if chapter:
        fields["chapter"] = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", chapter[1].strip())
    hotbar = text.get("hotbar", "")
    names = [name for name in unit_names if re.search(r"\b"+re.escape(name)+r"\b", hotbar, re.I)]
    if names:
        fields["observed_units"] = names
    auto = re.search(r"\bauto\s*[: -]?\s*(on|off|max)\b", text.get("auto_status", text.get("upgrade", "")), re.I)
    if auto:
        fields["auto_upgrade"] = auto[1].lower()
    return fields


class OCR:
    def __init__(self):
        from rapidocr_onnxruntime import RapidOCR
        self.engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)

    def read(self, frame, regions=OCR_REGIONS):
        text = {}
        for name, box in regions.items():
            patch = crop(frame, box)
            h, w = patch.shape[:2]
            if h == 0 or w == 0:
                continue
            if name == "currency":
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                yellow = cv2.inRange(hsv, (15, 100, 130), (47, 255, 255))
                patch = cv2.cvtColor(255-yellow, cv2.COLOR_GRAY2BGR)
            if name in ("hud", "enemies", "currency", "hotbar", "auto_status") or name.startswith("slot-"):
                patch = cv2.resize(patch, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
            results, _ = self.engine(patch, use_cls=False)
            text[name] = "\n".join(line for _, line, score in results or [] if score >= .55)
        return text

    def locate(self, frame, box):
        """Return confidently read words with normalized client-space bounds."""
        x1, y1, x2, y2 = pixels(box, frame.shape)
        patch = frame[y1:y2, x1:x2]
        results, _ = self.engine(patch, use_cls=False)
        h, w = frame.shape[:2]
        for points, line, score in results or []:
            if score >= .65:
                x, y, bw, bh = cv2.boundingRect(np.float32(points))
                yield line, ((x1+x)/w, (y1+y)/h, (x1+x+bw)/w, (y1+y+bh)/h)
