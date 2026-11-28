import json

import cv2
import numpy as np
import pytest

from src.images import ROOT, read_image
from src.perception import Detector, parse_fields


MANIFEST = json.loads((ROOT / "references/manifest.json").read_text())
DETECTOR = Detector(confirm_frames=1)


@pytest.mark.parametrize("case", MANIFEST, ids=[case["image"] for case in MANIFEST])
def test_fixture(case):
    result = DETECTOR.detect(read_image(ROOT / "references" / case["image"]))
    assert result.state.name == case["state"]
    assert {d.name for d in result.overlays} == set(case["overlays"])


def test_resize_brightness_and_partial_obstruction():
    frame = read_image(ROOT / "references/betterroundstartui.png")
    reduced = cv2.resize(frame, (1280, 720))
    reduced = cv2.convertScaleAbs(reduced, alpha=.75, beta=8)
    reduced[240:390, 0:350] = 35
    assert DETECTOR.detect(reduced).state.name == "PRE_MATCH_START"


def test_confirmation_unknown_and_vote_buttons():
    detector = Detector()
    frame = read_image(ROOT / "references/duringround.png")
    assert detector.detect(frame).state.name == "UNKNOWN"
    result = detector.detect(frame)
    assert result.state.name == "ACTIVE_MATCH"
    prompt = next(item for item in result.overlays if item.name == "SKIP_WAVE_PROMPT")
    assert set(prompt.buttons) == {"yes", "no", "close"}
    assert detector.detect(np.zeros_like(frame)).state.name == "UNKNOWN"


def test_hud_parsing_and_upgrade_text_without_visible_menu():
    text = {"hud": "Planet Greenie Act 1\nWave 3\n76.5/90.0", "currency": "1,170¥",
            "enemies": "Enemies Remaining x 8", "upgrade": "Upgrade\nSell\nAuto: Off"}
    assert parse_fields(text) == {"chapter": "Planet Greenie", "act": 1, "wave": 3,
                                   "base_health": [76.5, 90.0], "currency": 1170,
                                   "enemies": 8, "auto_upgrade": "off"}
    assert parse_fields({"hud": "92/90", "currency": "170"}) == {}
    result = DETECTOR.detect(np.zeros((540, 960, 3), np.uint8), text=text)
    assert not result.overlays and "auto_upgrade" not in result.fields
