"""Golden checks from the user's actual match. Original recording stays local."""
import json

import pytest

from src.images import ROOT, read_image
from src.perception import Detector
from src.recording import Replay, replay_ocr

LABELS = json.loads((ROOT/"tests"/"recorded_session.json").read_text(encoding="utf-8"))
PROPS = ("currency", "wave", "placement_validity", "auto_upgrade")


@pytest.fixture(scope="module")
def outcomes():
    folder = ROOT/"recordings"/LABELS["session"]
    if not (folder/"session.jsonl").exists():
        pytest.skip("Local live gameplay regression recording is unavailable")
    rows = Replay(folder).frames
    detector = Detector(confirm_frames=1)
    result = {}
    for case in LABELS["samples"]:
        index = case["frame"]
        frame = read_image(folder/rows[index]["file"])
        # Core results must come from the pixels. Do not reuse original HUD output.
        result[index] = detector.detect(frame, timestamp=rows[index]["timestamp"], cursor=rows[index]["cursor"])
    return result


@pytest.mark.parametrize("expected", LABELS["samples"], ids=lambda row: f'frame-{row["frame"]:06}')
def test_live_recorded_state_and_values(outcomes, expected):
    result = outcomes[expected["frame"]]
    assert result.state.name == expected["state"]
    for field in PROPS:
        if field in expected:
            assert result.fields.get(field) == expected[field], field
    overlays = {item.name for item in result.overlays}
    if "buttons" in expected:
        assert set(result.state.buttons) == set(expected["buttons"])
        assert "SKIP_WAVE_PROMPT" not in overlays
    if expected.get("no_wave"):
        assert "wave" not in result.fields
    if "placement_validity" in expected:
        assert "UNIT_PLACEMENT_PREVIEW" in overlays
    if expected.get("no_preview"):
        assert "UNIT_PLACEMENT_PREVIEW" not in overlays
    if "auto_upgrade" in expected:
        assert "UNIT_UPGRADE_MENU" in overlays
    if expected.get("no_upgrade"):
        assert "UNIT_UPGRADE_MENU" not in overlays and "auto_upgrade" not in result.fields


def test_replay_ignores_old_recorded_currency_and_wave():
    row = {"result": {"ocr": {"currency": "900Y", "hud": "Planet Greenie Act 2\nWave 2\n90.0/90.0"}}}
    assert replay_ocr(row) == {"hud": "Planet Greenie Act 2\n90.0/90.0"}
