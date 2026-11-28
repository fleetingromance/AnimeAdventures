import cv2
import numpy as np
import pytest
from types import SimpleNamespace

from src.placement import placement_evidence, preview_delta


def test_local_placement_preview_requires_a_new_local_signal():
    before = np.zeros((360, 640, 3), np.uint8)
    after = before.copy()
    after[:, :100] = (0, 0, 255)
    assert preview_delta(before, after, (.5, .5)).indication == "unknown"
    cv2.circle(after, (320, 180), 14, (255, 255, 0), -1)
    assert preview_delta(before, after, (.5, .5)).indication == "cyan"
    assert preview_delta(after, after, (.5, .5)).indication == "unknown"


def test_ground_ellipse_rejects_filled_interior_and_keeps_contiguous_arc():
    from src.placement import ellipse_support

    ground = np.zeros((100, 100), np.uint8)
    cv2.ellipse(ground, (50, 49), (29, 15), 0, 0, 260, 1, 2)
    assert ellipse_support(ground != 0, (50, 50), 48) >= 6
    solid = np.ones_like(ground, dtype=bool)
    assert ellipse_support(solid, (50, 50), 48) == 0


def test_static_restriction_mask_excludes_a_moving_red_effect():
    from tools.preview_audit import static_restrictions

    before = np.zeros((540, 960, 3), np.uint8)
    first, second = before.copy(), before.copy()
    for frame in (first, second):
        frame[200:270, 300:440] = (25, 15, 245)
    first[280:320, 510:625] = (25, 15, 245)
    second[280:320, 675:790] = (25, 15, 245)
    mask = static_restrictions(before, first, second)
    assert mask[230, 350]
    assert not mask[300, 550]
    assert not mask[300, 700]


def test_contextual_preview_replay_preserves_good_sites_and_rejects_red_ghoul_sites():
    from tools.preview_audit import ARCHIVE, replay

    if not (ARCHIVE/"report.json").is_file():
        pytest.skip("Independent live trace is not present in this workspace")
    comparable = [row for row in replay() if "comparison_limit" not in row]
    assert {row["unit"] for row in comparable} >= {"Joan", "Shinobi", "Ghoul"}
    assert all(row["observed"] == row["expected"] for row in comparable)
    ghoul = [row for row in comparable if row["unit"] == "Ghoul"]
    assert {row["observed"] for row in ghoul} == {"valid", "invalid"}
    assert any(row["old"] == "invalid" and row["observed"] == "valid" for row in ghoul)


def test_confirmed_live_red_arc_vetoes_the_normal_place_prompt():
    import json

    from src.images import ROOT
    from src.placement import Preview, contextual_validity

    path = ROOT/"diagnostics/stage2-preview-live-1795829325663307500/red-followup/report.json"
    if not path.is_file():
        pytest.skip("Read-only red preview trace is not present in this workspace")
    for row in json.loads(path.read_text(encoding="utf-8"))["captures"]:
        observed = row["placement_diagnostics"]
        ring = observed["ring"]
        preview = Preview("unknown", (), ring["red_pixels"], ring["cyan_pixels"],
                          ring["minimum_pixels"], ring["cyan_arc_sectors"], ring["red_arc_sectors"])
        hints = observed["controls"]
        assert contextual_validity(preview, hints["place-hint"]["score"],
                                   hints["place-red-hint"]["score"])[0] == "invalid"


def test_continuous_trial_ghoul_ring_distinguishes_tinted_prompt_from_red_ground():
    import json

    from src.images import ROOT, read_image
    from src.perception import Detector, scaled

    path = ROOT/"diagnostics/stage2-live-1795830033694304700"
    if not (path/"report.json").is_file():
        pytest.skip("Stage 2 multi-copy live trace is not present in this workspace")
    report = json.loads((path/"report.json").read_text(encoding="utf-8"))
    detector = Detector(1)
    detector.contextual_placement = True
    for index, expected in ((189, "valid"), (193, "valid"), (218, "invalid")):
        row = next(row for row in report["captures"] if int(row["image"].split("-")[0]) == index)
        baseline = next(item["capture"] for item in reversed(report["placement_baselines"])
                        if int(item["capture"].split("-")[0]) < index)
        detector.placement_baseline = scaled(read_image(path/baseline))
        x, y = row["cursor"]["client_px"]
        result = detector.detect(read_image(path/row["image"]), cursor=(x/1920, y/1080))
        assert result.fields["placement_validity"] == expected


def test_fishi_lost_precheck_frames_replay_with_same_cursor_and_baseline():
    import json
    from src.images import ROOT, read_image
    from src.perception import Detector, scaled

    path = ROOT/"diagnostics/stage2-live-1795837895019324100"
    report = json.loads((path/"report.json").read_text(encoding="utf-8"))
    detector = Detector(1)
    detector.contextual_placement = detector.trace_placement = True
    for frames in ((139, 140), (519, 520)):
        baseline = next(item["capture"] for item in reversed(report["placement_baselines"])
                        if int(item["capture"].split("-")[0]) < frames[0])
        detector.placement_baseline = scaled(read_image(path/baseline))
        for index in frames:
            capture = report["captures"][index]
            frame = read_image(path/capture["image"])
            x, y = capture["cursor"]["client_px"]
            result = detector.detect(frame, cursor=(x/frame.shape[1], y/frame.shape[0]))
            assert result.fields["placement_validity"] == "valid"
        assert report["captures"][frames[1]]["fields"]["placement_validity"] == "invalid"
        assert detector.placement_debug["reason"] == "coherent-cyan-ground-arc"


@pytest.mark.parametrize("axes, offset", [((13, 5), (-3, 2)), ((34, 22), (3, -6)), ((28, 11), (0, 6))])
def test_flexible_ground_ring_with_colored_model_interior(axes, offset):
    from src.placement import coherent_ellipse_support

    center = (50, 50)
    shifted = tuple(a+b for a, b in zip(center, offset))
    image = np.zeros((101, 101, 3), np.uint8)
    cv2.ellipse(image, shifted, axes, 0, 0, 300, (255, 255, 0), 2)
    cv2.circle(image, shifted, 3, (0, 0, 255), -1)
    assert coherent_ellipse_support(image[:, :, 0] > 0, center, 48) >= 5
    assert coherent_ellipse_support(image[:, :, 2] > 0, center, 48) < 3


def test_placement_signals_are_exposed_individually():
    signals = placement_evidence({"currency": 900, "unit_markers": 2},
                                 {"currency": 650, "unit_markers": 3, "upgrade_visible": True}, 250)
    assert len(signals) == 3
    assert len(placement_evidence({"currency": 900}, {"currency": 650}, 250)) == 1


@pytest.mark.parametrize(("first", "second"), [
    ("valid", "invalid"), ("invalid", "valid"), ("unknown", "valid"),
])
def test_preview_transition_uses_the_neutral_frame_at_each_cursor(monkeypatch, first, second):
    from src import perception
    from tools.input_validation import Validation
    from tools.stage17 import DeploymentTrial

    neutral = np.zeros((540, 960, 3), np.uint8)
    # A persistent red patch near the second point is terrain, not a fresh ring.
    neutral[290:312, 704:721] = (100, 110, 255)
    colors = {"valid": (255, 255, 0), "invalid": (100, 110, 255)}
    images = iter((first, second))
    trial = object.__new__(DeploymentTrial)
    trial.detector = perception.Detector(1)
    trial.neutral_placement_frame = neutral
    monkeypatch.setattr(perception, "find_anchor", lambda *_: (.9, (0, 0, 1, 1)))

    def observe(self, label, point):
        frame = neutral.copy()
        state = next(images)
        if state in colors:
            cv2.ellipse(frame, point, (27, 16), 0, 0, 360, colors[state], 4)
        cursor = (point[0]/960, point[1]/540)
        overlay, _ = self.detector.detect_placement(frame, frame, cursor, 0)
        # Emulate a transient frame incorrectly treated as the new baseline.
        self.detector.placement_baseline = frame
        frame[:] = 127
        return overlay.text

    monkeypatch.setattr(Validation, "frame", observe)
    assert trial.frame(expected=(410, 300)) == first
    assert trial.frame(expected=(680, 300)) == second


def test_preview_loss_before_commit_has_no_ground_click():
    from types import SimpleNamespace

    from tools.input_validation import CandidateChanged, Validation

    trial = object.__new__(Validation)
    trial.guard = SimpleNamespace(wait=lambda _: None)
    trial.log = {}
    readings = iter(("valid", "unknown"))
    trial.frame = lambda *_: (None, SimpleNamespace(state=SimpleNamespace(name="ACTIVE_MATCH"),
                                                    fields={"placement_validity": next(readings),
                                                            "currency": 1000}, overlays=[]),
                              {"error_px": 0, "over_roblox": True})
    trial.click = lambda *_: pytest.fail("Unstable preview must not reach the ground click")
    with pytest.raises(CandidateChanged):
        trial.commit_placement((400, 300), 120)


def test_distinct_candidates_prefer_clear_ground_without_discarding_border_points():
    from types import SimpleNamespace

    from tools.stage17 import preview_candidates

    mask = np.zeros((1080, 100), np.uint8)
    mask[:, :20] = 255
    plans = [SimpleNamespace(corrections=[(22, 40), (60, 40)]),
             SimpleNamespace(corrections=[(60, 40), (65, 50)])]
    assert preview_candidates(plans, mask) == [(60, 40), (65, 50), (22, 40)]


@pytest.fixture
def latest_deployment_recording():
    import json

    from src.images import ROOT

    directory = ROOT/"diagnostics/stage17-live-1795813835328735400"
    if not (directory/"report.json").is_file():
        pytest.skip("Live Stage 1.7 recording is not present in this workspace")
    report = json.loads((directory/"report.json").read_text(encoding="utf-8"))
    return directory, report


def test_live_joan_and_shinobi_final_previews_pass_with_their_own_neutral_frames(latest_deployment_recording):
    from src.images import read_image
    from src.perception import Detector, scaled

    directory, report = latest_deployment_recording
    detector = Detector(1)
    detector.trace_placement = True
    for unit, final_image in (("joan", "57-final-pre-click.png"), ("shinobi", "89-final-pre-click.png")):
        clean = next(row["image"] for row in report["captures"] if row["image"].endswith(f"-{unit}-slot-check.png"))
        neutral = read_image(directory/clean)
        detector.detect(neutral, cursor=(.73, .52))
        assert not detector.placement_debug["context_passed"]
        detector.placement_baseline = scaled(neutral)
        sample = next(row for row in report["captures"] if row["image"] == final_image)
        x, y = sample["cursor"]["client_px"]
        result = detector.detect(read_image(directory/final_image), cursor=(x/1920, y/1080))
        assert result.fields["placement_validity"] == "valid"
        assert detector.placement_debug["context_passed"]
        assert detector.placement_debug["ring"]["cyan_passed"]


def test_live_shinobi_income_change_does_not_delay_first_click(latest_deployment_recording):
    from types import SimpleNamespace
    from tools.input_validation import Validation

    _, report = latest_deployment_recording
    captures = {row["image"]: row for row in report["captures"]}
    first, second, final = (captures[name] for name in (
        "87-placement-before-0.png", "88-placement-before-1.png", "89-final-pre-click.png"))
    assert [row["fields"]["currency"] for row in (first, second, final)] == [1641, 1641, 1650]
    trial = object.__new__(Validation)
    trial.guard = SimpleNamespace(wait=lambda _: None)
    trial.log = {}
    observed = []
    rows = iter((first, second, final))

    def frame(label, point=None):
        observed.append(label)
        if label.startswith("placement-after"):
            # Simulate the receipt. The live run stopped before this click.
            result = SimpleNamespace(state=SimpleNamespace(name="ACTIVE_MATCH"), fields={"currency": 1320},
                                     overlays=[SimpleNamespace(name="UNIT_UPGRADE_MENU")])
            return None, result, {}
        row = next(rows)
        return None, SimpleNamespace(state=SimpleNamespace(name=row["state"]), fields=row["fields"],
                                     overlays=[]), row["cursor"]

    trial.frame = frame
    trial.count = lambda *_: 0
    clicks = []
    trial.click = lambda _, point, duration: clicks.append(point) or {"sent_at": 100.}
    entry = trial.commit_placement((705, 473), 120, cost=350)
    assert observed == ["placement-before-0", "placement-before-1", "final-pre-click", "placement-after-0"]
    assert clicks == [(705, 473)]
    assert entry["currency_before"] == 1650
    assert entry["implied_income"] == 20
    assert entry["verified"]


def test_live_joan_count_probe_is_off_the_occupied_point(latest_deployment_recording):
    from types import SimpleNamespace
    from tools.stage17 import DeploymentTrial, settings

    _, report = latest_deployment_recording
    entry = dict(report["deployments"][0]["placement"])
    ground = entry["point"]
    original_clicks = [row for row in report["interactions"] if row["action"] == "one-ground-placement"]
    assert [row["click_cursor"]["client_px"] for row in original_clicks] == [ground]
    trial = object.__new__(DeploymentTrial)
    trial.pixels = lambda p: (round(1920*p[0]), round(1080*p[1]))
    trial.select_unit = lambda *_: None
    trial.active = lambda *_: (None, None, None)
    trial.collect_preview = lambda *_, **__: ("unknown", ["unknown"])
    trial.count = lambda *_: entry["count_before"]+1
    trial.cancel = lambda: None
    trial.click = lambda *_: pytest.fail("Count verification cannot click the ground")
    positions = []
    trial.move = lambda point, _: positions.append(point)
    probe = trial.verify_deployment_count(settings()["loadout"][0], "joan", entry)
    assert probe["intent"] == "read-only"
    assert positions == [probe["point"]]
    assert list(probe["point"]) != ground


def scripted_placement(monkeypatch, frames):
    from types import SimpleNamespace
    from tools import input_validation

    trial = object.__new__(input_validation.Validation)
    trial.log = {}
    rows = iter(frames)
    elapsed = [0.]
    timeline = []

    def advance(seconds):
        elapsed[0] += seconds

    def observe(label, point):
        preview, currency, count, panel = next(rows)
        advance(.05)
        timeline.append((label, point, elapsed[0]))
        result = SimpleNamespace(state=SimpleNamespace(name="ACTIVE_MATCH"), fields={"currency": currency},
                                 overlays=[SimpleNamespace(name="UNIT_UPGRADE_MENU")] if panel else [])
        if preview is not None:
            result.fields["placement_validity"] = preview
        return count, result, {"over_roblox": True, "error_px": 0}

    def click(label, point, duration):
        sent = elapsed[0]
        timeline.append((label, point, sent))
        advance(duration)
        return {"sent_at": sent}

    monkeypatch.setattr(input_validation.time, "monotonic", lambda: elapsed[0])
    trial.guard = SimpleNamespace(wait=advance)
    trial.frame = observe
    trial.count = lambda frame, *_: frame
    trial.click = click
    return trial, timeline


def test_continuously_increasing_income_does_not_gate_retries(monkeypatch):
    trial, timeline = scripted_placement(monkeypatch, [
        ("valid", n, 0, False) for n in (210, 220, 230, 240, 250)
    ] + [(None, 265, None, True)])
    entry = trial.commit_placement((400, 300), 120)
    clicks = [t for name, _, t in timeline if name == "placement-attempt"]
    assert len(clicks) == 2
    assert clicks[1]-clicks[0] >= .25
    assert entry["evidence"] == ["upgrade-panel"]
    assert entry["currency_net_spend"] == -15


def test_game_enforces_affordability_even_when_ocr_is_missing(monkeypatch):
    valid = lambda yen: ("valid", yen, 0, False)
    trial, timeline = scripted_placement(monkeypatch, [valid(None), valid(200), valid(200),
        valid(200), valid(200), valid(220), valid(250), (None, 20, None, True)])
    entry = trial.commit_placement((400, 300), 120)
    assert [shot["currency_before"] for shot in entry["attempts"]] == [200, 200, 250]
    assert entry["verified"]
    assert sum(name == "placement-attempt" for name, *_ in timeline) == 3


def test_lost_preview_waits_for_panel_and_stops_after_success(monkeypatch):
    from src.trial_input import TrialStopped

    point = (400, 300)
    trial, timeline = scripted_placement(monkeypatch, [
        ("valid", 249, None, False)] * 3 + [(None, 249, None, False), (None, 249, None, True)])
    assert trial.commit_placement(point, 120, slot=1)["verified"]
    assert trial.log["occupied_points"] == [point]
    assert trial.log["completed_slots"] == [1]
    assert sum(name == "placement-attempt" for name, *_ in timeline) == 1
    with pytest.raises(TrialStopped, match="occupied or completed"):
        trial.commit_placement(point, 120, slot=2)
    with pytest.raises(TrialStopped, match="occupied or completed"):
        trial.commit_placement((500, 300), 120, slot=1)
    assert sum(name == "placement-attempt" for name, *_ in timeline) == 1


def test_fresh_precheck_recovers_with_two_later_consecutive_valid_frames(monkeypatch):
    valid = ("valid", 900, 2, False)
    trial, timeline = scripted_placement(monkeypatch, [valid, ("unknown", 900, 2, False),
                                                        valid, valid, (None, 550, None, True)])
    trial.placement_precheck_frames = 4
    entry = trial.commit_placement((400, 300), 120, cost=350, expected_count=2, reuse_verified_count=True)
    assert entry["verified"]
    assert [name for name, *_ in timeline] == ["placement-before-0", "placement-before-1", "placement-before-2",
                                                "placement-before-3", "placement-attempt", "placement-after-0"]


def test_count_increase_without_a_panel_stops_after_one_click(monkeypatch):
    trial, timeline = scripted_placement(monkeypatch, [
        ("valid", None, 0, False)] * 3 + [("valid", None, 1, False)])
    entry = trial.commit_placement((400, 300), 120)
    assert entry["evidence"] == ["placement-count"]
    assert entry["count_after"] == 1
    assert sum(name == "placement-attempt" for name, *_ in timeline) == 1


def test_preview_disappearance_without_receipt_never_reclicks(monkeypatch):
    from src.trial_input import TrialStopped

    trial, timeline = scripted_placement(monkeypatch, [
        ("valid", 900, 0, False)] * 3 + [(None, 900, None, False)] + [("valid", 900, 0, False)] * 4)
    with pytest.raises(TrialStopped, match="uncertain"):
        trial.commit_placement((400, 300), 120)
    assert sum(name == "placement-attempt" for name, *_ in timeline) == 1
    assert trial.log["occupied_points"] == []


@pytest.mark.parametrize(("precheck", "counts", "expected", "clicks"), [
    (True, [], "insufficient-funds-before-click", 0),
    (False, [(2, 6), (2, 6)], "insufficient-funds-after-click", 1),
    (False, [None, None], "purchase-unresolved-slot-quarantined", 1),
    (False, [(3, 6), (3, 6)], "verified", 1),
])
def test_stage2_replays_failed_shinobi_and_continues_safely(monkeypatch, precheck, counts, expected, clicks):
    import json
    import math
    from src.images import ROOT
    from tools import stage2, stage17

    path = ROOT/"diagnostics/stage2-live-1795836591564475600/report.json"
    archive = json.loads(path.read_text(encoding="utf-8-sig"))
    original = archive["placement"]["attempts"][0]
    last_frames = archive["captures"][-7:]
    before = [(sample["fields"]["placement_validity"], sample["fields"]["currency"], None, False)
              for sample in last_frames[:2]]
    after = [(sample["preview"], sample["currency"], sample["count"], sample["upgrade_panel"])
             for sample in original["observations"]]
    trial, timeline = scripted_placement(monkeypatch, before+after)
    trial.__class__ = stage2.CombatTrial
    trial.check_fresh_affordability = precheck
    trial.counts = {1: 3, 2: 2}
    trial.cancel = lambda: None
    trial.active = lambda *_: (None, SimpleNamespace(overlays=[]), None)
    trial.probe_slot_count = lambda *_: counts
    trial.timed = lambda _, method, *args, **kwargs: method(*args, **kwargs)
    loadout = stage2.configured_loadout(stage17.settings(), None, [3])
    point = tuple(archive["placement"]["point"])
    if expected == "verified":
        assert trial.commit_unit(loadout[1], point, (), 250, 12)["count_after"] == 3
        assert trial.log["occupied_points"] == [point]
    else:
        with pytest.raises(stage2.PlacementUnfilled, match=expected):
            trial.commit_unit(loadout[1], point, (), 250, 12)
        assert trial.log["occupied_points"] == [] and trial.counts[2] == 2
    assert sum(name == "placement-attempt" for name, *_ in timeline) == clicks
    assert stage2.likely_unaffordable(original, 350)
    policy = stage17.settings()["stage2"]
    quarantined = 2 in trial.log.get("quarantined_slots", {})
    assert quarantined == (expected == "purchase-unresolved-slot-quarantined")
    retry = {2: math.inf if quarantined else 1}
    assert stage2.next_action(loadout, trial.counts, [], retry, 250, 0, policy) == ("deploy", loadout[0])
    if not quarantined and expected != "verified":
        assert stage2.next_action(loadout, trial.counts, [], retry, 350, 2, policy) == ("deploy", loadout[1])


def test_invalid_candidate_can_be_followed_by_valid_unoccupied_candidate(monkeypatch):
    from tools.input_validation import CandidateChanged

    valid = ("valid", 900, 0, False)
    trial, timeline = scripted_placement(monkeypatch, [valid] * 3 + [("invalid", 900, 0, False)] * 5
                                         + [valid] * 3 + [(None, 650, None, True)])
    with pytest.raises(CandidateChanged):
        trial.commit_placement((400, 300), 120, slot=1)
    assert trial.commit_placement((500, 300), 120, slot=1)["verified"]
    assert trial.log["occupied_points"] == [(500, 300)]
    assert [p for name, p, _ in timeline if name == "placement-attempt"] == [(400, 300), (500, 300)]


def test_valid_but_unaffordable_attempts_stop_at_timeout(monkeypatch):
    from src.trial_input import TrialStopped

    trial, timeline = scripted_placement(monkeypatch, [("valid", 10, None, False)] * 30)
    with pytest.raises(TrialStopped, match="timed out"):
        trial.commit_placement((400, 300), 120, timeout_seconds=1)
    clicks = [at for name, _, at in timeline if name == "placement-attempt"]
    assert 1 < len(clicks) <= 4
    assert max(clicks)-min(clicks) < 1


def test_focus_or_f8_interrupts_retry_before_another_click(monkeypatch):
    from src.trial_input import TrialStopped

    trial, timeline = scripted_placement(monkeypatch, [("valid", 10, None, False)] * 8)

    def interrupted(_):
        raise TrialStopped("F8 emergency stop")

    trial.guard.wait = interrupted
    with pytest.raises(TrialStopped, match="F8"):
        trial.commit_placement((400, 300), 120)
    assert sum(name == "placement-attempt" for name, *_ in timeline) == 1


def test_stage2_consecutive_copies_keep_count_limit_and_distinct_occupancy(monkeypatch):
    from tools.stage2 import CombatTrial, TrialStopped

    frames = []
    for count in (0, 1):
        frames.extend([("valid", 1000, count, False)]*(3 if count == 0 else 2)
                      + [(None, 670, None, True)])
    trial, _ = scripted_placement(monkeypatch, frames)
    trial.counts = {3: 0}
    trial.timed = lambda _, operation, *args, **kwargs: operation(*args, **kwargs)
    unit = {"slot": 3, "placement_cost": 400, "placement_limit": 5, "run_limit": 2}
    first = CombatTrial.commit_unit(trial, unit, (400, 300), (), 250, 12)
    second = CombatTrial.commit_unit(trial, unit, (520, 300), (), 250, 12)
    assert [first["copy"], second["copy"]] == [1, 2]
    assert trial.log["occupied_points"] == [(400, 300), (520, 300)]
    assert trial.log["completed_slots"] == ["3:1", "3:2"]
    with pytest.raises(TrialStopped, match="allowance"):
        CombatTrial.commit_unit(trial, unit, (640, 300), (), 250, 12)
