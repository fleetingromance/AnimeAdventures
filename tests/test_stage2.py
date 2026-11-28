from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.images import ROOT, read_image
from src.minimap import Minimap
from src.trial_input import TrialStopped
from tools import stage2, stage17, story_progression


POLICY = {"retry_seconds": 9, "upgrade_after_units": 3, "upgrade_reserve_yen": 600,
          "upgrade_wait_seconds": 14}


def test_economy_prioritizes_missing_unit_recovers_failure_and_resumes_copies():
    loadout = stage2.configured_loadout(stage17.settings(), 2)
    counts = {1: 1, 2: 1, 3: 0}
    rows = [{"unit": "Joan", "placement": {"clicked_at": 1, "verified": True}}]
    assert stage2.next_action(loadout, counts, rows, {}, 1800, 15, POLICY) == ("deploy", loadout[2])
    assert stage2.next_action(loadout, counts, rows, {3: 24}, 1800, 14, POLICY) == ("deploy", loadout[0])
    assert stage2.next_action(loadout, counts, rows, {3: 24}, 120, 15, POLICY) == ("wait", None)
    assert stage2.next_action(loadout, counts, rows, {3: 24}, 1800, 25, POLICY) == ("deploy", loadout[2])
    counts[3] = 1
    assert stage2.next_action(loadout, counts, rows, {}, 1800, 26, POLICY) == ("deploy", loadout[0])
    cooldown = {1: 35, 2: 35, 3: 35}
    assert stage2.next_action(loadout, counts, rows, cooldown, 999, 26, POLICY) == ("wait", None)
    assert stage2.next_action(loadout, counts, rows, cooldown, 1000, 26, POLICY) == ("upgrade", rows[0])
    assert stage2.next_action(loadout, counts, rows, cooldown | {"upgrade": 25}, 1000, 26, POLICY) == ("wait", None)
    assert stage2.next_action(loadout, dict.fromkeys(counts, 2), rows, {}, 50, 26, POLICY) == ("upgrade", rows[0])


def test_upgrade_budget_rechecks_wallet_on_open_panel():
    trial = object.__new__(stage2.CombatTrial)
    trial.auto_balance_floor = 950
    result = SimpleNamespace(fields={"currency": 70}, overlays=[SimpleNamespace(name="UNIT_UPGRADE_MENU")])
    trial.active = lambda: (None, result, None)
    with pytest.raises(stage2.UpgradeUnverified, match="deployment-reserve"):
        trial.check_upgrade_budget()
    result.fields["currency"] = 950
    trial.check_upgrade_budget()


def test_roster_discovers_replacement_and_reports_exclusion_and_unknown_slots():
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.active = lambda *_: (None, SimpleNamespace(fields={}), None)
    trial.read_text = lambda *_: {"slot-1": "Lv.8\n250￥\nJoan", "slot-2": "Lv.8\n350\nShinobi",
                                  "slot-3": "Lv.1\n1300\n￥\nFishi", "slot-4": "Lv.1\n250\nA Unit",
                                  "slot-6": "Lv.\n5\n1,050\nAnother Unit"}
    probes = []
    trial.probe_slot_count = lambda unit, _: probes.append(unit["slot"]) or [(0, 4), (0, 4)]
    roster = trial.discover_roster(stage17.settings()["loadout"], [4], 3)
    assert probes == []
    assert trial.log["roster"][2]["reason"] == "deferred-for-opening-defense"
    trial.loadout, trial.counts, trial.cached_plans = roster, {1: 0, 2: 0}, {}
    assert trial.retry_roster_probe(2000, []) and trial.retry_roster_probe(2000, [])
    assert probes == [3, 6]
    assert [(u["unit"], u["placement_cost"], u["placement_limit"], u["run_limit"]) for u in roster] == [
        ("Joan", 250, 6, 3), ("Shinobi", 350, 6, 3), ("Fishi", 1300, 4, 3), ("Another Unit", 1050, 4, 3)]
    assert trial.log["roster"][3]["reason"] == "command-line"
    assert trial.log["roster"][4]["reason"] == "empty-or-unreadable-tile"
    trial.probe_slot_count = lambda *_: [(0, 4), None]
    assert [u["slot"] for u in trial.discover_roster(stage17.settings()["loadout"], [3, 4], None)] == [1, 2]
    assert trial.log["roster"][2]["reason"] == "command-line"
    assert trial.log["roster"][5]["reason"] == "deferred-for-opening-defense"
    assert trial.retry_roster_probe(2000, [])
    assert trial.log["roster"][5]["reason"] == "zero-count-and-limit-unverified"


def test_replacement_without_starting_funds_is_enabled_after_a_read_only_probe(monkeypatch):
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.active = lambda *_: (None, SimpleNamespace(fields={"currency": 70}), None)
    trial.read_text = lambda *_: {"slot-3": "Lv.1\n1300\n￥\nFishi"}
    probes = []
    trial.probe_slot_count = lambda unit, _: probes.append(unit["slot"]) or [(0, 2), (0, 2)]
    monkeypatch.setattr(stage2.time, "monotonic", lambda: 10)
    trial.loadout = trial.discover_roster(stage17.settings()["loadout"], [], None)
    trial.counts, trial.cached_plans = {}, {}
    assert trial.loadout == [] and probes == []
    assert trial.log["roster"][2]["reason"] == "awaiting-funds-for-count-probe"
    monkeypatch.setattr(stage2.time, "monotonic", lambda: 17)
    assert not trial.retry_roster_probe(1250, [])
    assert trial.retry_roster_probe(1300, [])
    assert trial.loadout[0]["placement_limit"] == 2 and probes == [3]
    assert trial.counts[3] == 0 and trial.pending_slots == {}


def test_six_slot_loadout_and_native_limits():
    original = stage17.settings()["loadout"][0]
    loadout = stage2.configured_loadout({"loadout": [dict(original, slot=i) for i in range(1, 7)]}, 9)
    assert [u["slot"] for u in loadout] == list(range(1, 7))
    assert all(u["run_limit"] == original["placement_limit"] for u in loadout)


@pytest.mark.parametrize(("initial", "moves"), [(3.34, []), (5., ["W", "S"])])
def test_normalization_skips_small_error_and_reverses_bad_move(monkeypatch, initial, moves):
    base = stage17.CANONICAL+np.array([initial, 0])
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.active = lambda *_, **__: (None, None, None)
    trial.guard = SimpleNamespace(wait=lambda _: None)
    keys = []
    trial.key_press = lambda _, vk, *__: keys.append(chr(vk))
    positions = iter((base, base, base+[4, 0], base+[4, 0], base))
    monkeypatch.setattr(stage17, "avatar_ground", lambda *_: next(positions))
    monkeypatch.setattr(stage17, "landmark_positions", lambda *_: {})
    trial.normalize(None, None, None, True)
    assert keys == moves
    assert trial.log["normalization"]["after_displacement_map_px"] == pytest.approx(initial)


def test_terminal_result_and_session_timeout_stop_before_any_further_input(monkeypatch):
    trial = object.__new__(stage2.CombatTrial)
    trial.combat_active = True
    trial.deadline = 10
    trial.log = {}
    captures = []
    monkeypatch.setattr(stage2.time, "monotonic", lambda: 1)
    monkeypatch.setattr(stage17.Validation, "frame", lambda _, label, expected=None:
                        (captures.append(label), SimpleNamespace(state=SimpleNamespace(name="VICTORY")), None))
    with pytest.raises(stage2.MatchFinished, match="VICTORY"):
        trial.frame()
    assert captures == [None, "combat-outcome"]
    monkeypatch.setattr(stage2.time, "monotonic", lambda: 10)
    with pytest.raises(stage2.MatchFinished, match="session-timeout"):
        trial.frame()
    assert len(captures) == 2


def test_verified_hotbar_identity_is_reused():
    trial = object.__new__(stage2.CombatTrial)
    readings = []
    trial.read_text = lambda frame, regions: readings.append(frame) or {"hotbar": "Ghoul 400"}
    unit = {"slot": 3, "unit": "Ghoul", "placement_cost": 400}
    assert trial.hotbar_text(unit, "neutral", ()) == "Ghoul 400"
    assert trial.hotbar_text(unit, "next-clean-frame", ()) == "Ghoul 400"
    assert readings == ["neutral"]


def test_preview_poll_moves_on_after_two_invalid_samples():
    trial = object.__new__(stage2.CombatTrial)
    trial.detector = SimpleNamespace(placement_debug={"ring": {"red_arc_sectors": 6, "cyan_arc_sectors": 1}})
    states = iter(("invalid", "invalid", "valid"))
    waits = []
    trial.guard = SimpleNamespace(wait=waits.append)
    trial.frame = lambda *_: (
        None, SimpleNamespace(state=SimpleNamespace(name="ACTIVE_MATCH"),
                              fields={"placement_validity": next(states)}),
        {"over_roblox": True, "error_px": 0})
    verdict, samples = trial.poll_preview("site", 10, True, (200, 300))
    assert verdict == "invalid"
    assert samples == ["invalid", "invalid"]
    assert waits == [.025]


def test_poll_waits_through_prompt_only_rejection_for_coherent_ring():
    trial = object.__new__(stage2.CombatTrial)
    states = iter(("invalid", "invalid", "valid"))
    trial.guard = SimpleNamespace(wait=lambda _: None)
    trial.frame = lambda *_: (None, SimpleNamespace(state=SimpleNamespace(name="ACTIVE_MATCH"),
                                                   fields={"placement_validity": next(states)}),
                              {"over_roblox": True, "error_px": 0})
    assert trial.poll_preview("site", .42, True, (200, 300)) == ("valid", ["invalid", "invalid", "valid"])


def test_slot_backoff_persists_and_allows_other_placements_and_upgrades():
    loadout = stage2.configured_loadout(stage17.settings(), 2)
    search_failures, retry_at, failure = {}, {}, {"deferred_reason": "preview-rejected"}
    counts = {1: 1, 2: 2, 3: 0}
    row = {"placement": {"verified": True, "clicked_at": 1}}
    for now, delay in zip((100, 109, 127, 163, 235), (9, 18, 36, 72, 72)):
        stage2.record_slot_attempt(3, failure, search_failures, retry_at, now, 9)
        assert retry_at[3] == now+delay
        assert stage2.next_action(loadout, counts, [row], retry_at, 2000, now+1, POLICY) == ("deploy", loadout[0])
    counts[1] = 2
    assert stage2.next_action(loadout, counts, [row], retry_at, 2000, 245, POLICY) == ("upgrade", row)
    assert stage2.next_action(loadout, counts, [], retry_at, 2000, 245, POLICY) == ("wait", None)
    assert stage2.next_action(loadout, counts, [row], retry_at, 2000, 307, POLICY) == ("deploy", loadout[2])
    stage2.record_slot_attempt(3, {}, search_failures, retry_at, 308, 9)
    assert 3 not in search_failures and 3 not in retry_at


def test_candidate_budget_includes_setup_and_pointer_recovery(monkeypatch):
    trial = object.__new__(stage2.CombatTrial)
    clock = [0.]
    monkeypatch.setattr(stage2.time, "monotonic", lambda: clock[0])
    scene = np.zeros((540, 960, 3), np.uint8)
    trial.active = lambda: (None, SimpleNamespace(fields={}), None)

    def setup(*args, **kwargs):
        clock[0] += 4.2
        return scene

    def recover(_):
        clock[0] += .4
        return True

    def preview(label, *args, **kwargs):
        trial.check_search_deadline(trial.search_deadline)
        return None, [None]

    trial.select_unit = setup
    trial.restricted_ground = lambda *args: scene[:, :, 0].copy()
    trial.deployment_plans = lambda *args: [stage2.Plan((300, 300), "test", 1, [(300, 300), (500, 300)])]
    trial.order_candidates = lambda *args: [(300, 300), (500, 300)]
    trial.move = lambda *_: {"error_px": 0}
    trial.collect_preview = preview
    trial.nudge_pointer = recover
    cancels = []
    trial.cancel = lambda: cancels.append(trial.search_deadline)
    reports = []
    unit = stage17.settings()["loadout"][0]
    trial.try_deployment(unit, scene, None, None, None, None, [], [], reports, 18, 250, 12)
    assert reports[0]["candidate_hovers"] == 1
    assert reports[0]["deferred_reason"] == "candidate-search-timeout"
    assert cancels == [None]


def test_mismatched_upgrade_panel_is_closed_without_sending_toggle():
    trial = object.__new__(stage2.CombatTrial)
    roster = stage2.configured_loadout(stage17.settings(), None)
    row = {"slot": 1, "unit": "Joan", "placement": {"point": (710, 620), "verified": True}}
    opens = iter(([], [SimpleNamespace(name="UNIT_UPGRADE_MENU")]))
    trial.active = lambda *_: (None, SimpleNamespace(overlays=next(opens)), None)
    trial.read_text = lambda *_: {"unit": "Shinobi"}
    trial.move = lambda *_: None
    clicks = []
    trial.click = lambda label, *_: clicks.append(label)
    trial.auto = lambda *_: pytest.fail("Mismatched panel must never toggle")
    finished = []
    trial.dismiss_upgrade_panel = lambda unit, *_: finished.append(unit["slot"]) or len(finished) == 2
    trial.enable_batch_upgrades(roster, [row], leave_neutral=True)
    assert clicks == ["joan-open-upgrade-panel"]
    assert finished == [1, 1] and row["auto_error"] == "Opened Shinobi instead of Joan"
    assert row["upgrade_cleanup"]["neutral_verified"]


def test_latest_incomplete_history_never_blacklists_or_blocks_affordable_slot():
    import json
    from src.registration import Registration

    path = ROOT/"diagnostics/stage2-live-1795839478834830300/report.json"
    trial = object.__new__(stage2.CombatTrial)
    trial.log = json.loads(path.read_text(encoding="utf-8"))
    roster = stage2.configured_loadout(stage17.settings(), None)
    unit = roster[1]
    assert any("outcome" not in p for row in trial.log["deployments"] for p in row["previews"])
    area = np.zeros((1080, 1920), np.uint8)
    points = [(560, 400), (620, 700)]
    plan = stage2.Plan(points[0], "test", 1, points)
    assert set(trial.order_candidates(unit, [plan], area, np.ones_like(area), Registration())) == set(points)
    assert (560, 400) not in trial.previous_rejections(unit, trial.log["deployments"])
    counts = {1: 5, 2: 3, 3: 5}
    action, chosen = stage2.next_action(roster, counts, [], {1: 50}, 5313, 49, POLICY)
    assert action == "deploy" and chosen["slot"] == 2


def test_strategy_prioritizes_bend_and_shifts_to_uncovered_road():
    horizontal = np.array([(x, 500) for x in range(260, 1230, 12)])
    vertical = np.array([(455, y) for y in range(340, 500, 12)])
    road = np.vstack((horizontal, vertical))
    bend = (455, 500)
    # The first candidate sees both legs. The second is less congested after
    # several nearby deployments. The third has no meaningful road reach.
    shortlist = [(400, 448), (950, 548), (850, 780)]
    coverage = stage2.strategic_scores(shortlist, road, [bend], [], 1080)
    assert coverage[shortlist[0]] > coverage[shortlist[1]] > coverage[shortlist[2]]
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.road_samples, trial.road_bends = road, [bend]
    area = np.zeros((1080, 1920), np.uint8)
    area[448, 400] = 255  # existing footprint made the preferred site unavailable
    plan = stage2.Plan(shortlist[0], "test", 1, shortlist)
    unit = {"slot": 1, "unit": "Any"}
    assert trial.order_candidates(unit, [plan], area, np.ones_like(area),
                                  SimpleNamespace(accepted=False)) == shortlist[1:]
    left, right = (500, 550), (1000, 550)
    line = np.array([(x, 500) for x in range(250, 1251, 10)])
    crowded = stage2.strategic_scores([left, right], line, [], [(500, 535), (470, 560)], 1080,
                                      occupied_radii=[145, 110])
    assert crowded[right] > crowded[left]


def test_archived_range_circle_and_neutral_minimap():
    path = ROOT/"diagnostics/stage2-live-1795839478834830300"
    minimap = Minimap()
    neutral = minimap.observe(read_image(path/"290-fishi-reopen-before.png"))
    panel = minimap.observe(read_image(path/"291-fishi-reopen-after.png"))
    assert stage2.native_range_radius(neutral.image) is None
    assert stage2.native_range_radius(panel.image) == pytest.approx(51, abs=4)


def test_act6_geometry_gates_zero_coverage_before_alternate_slot():
    from src.combat_geometry import archived_coverage, coverage_distance, reference_screen_range
    from src.registration import Registration

    reference, matrix, hull, error = archived_coverage()
    _, _, fit, geometry = stage17.inputs()
    assert reference_screen_range(fit, 13.1) == pytest.approx(99.5, abs=2)
    projection = matrix, hull, error
    wasted, useful, unknown = (1240, 400), (580, 680), (1340, 460)
    assert coverage_distance(wasted, geometry.path, projection) == pytest.approx(26.6, abs=1)
    assert coverage_distance(useful, geometry.path, projection) < 13.1
    assert coverage_distance(unknown, geometry.path, projection) is None
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {"native_ranges": {1: {"radius_map_px": 13.1}}, "deployments": [{"slot": 1, "previews": []}]}
    trial.fit = fit
    trial.route_for_scoring = geometry.path
    trial.coverage_projection = projection
    area = np.zeros(reference.shape[:2], np.uint8)
    plan = stage2.Plan(wasted, "open-ground-region", 1, [wasted, useful, unknown])
    unit = {"slot": 1, "unit": "Joan"}
    assert set(trial.order_candidates(unit, [plan], area, np.ones_like(area), Registration())) == {useful, unknown}
    assert trial.log["deployments"][0]["strategic_rejections"][0]["point"] == wasted
    assert wasted in trial.order_candidates(dict(unit, role="economy"), [plan], area, np.ones_like(area), Registration())


def test_archived_fishi_effects_are_stationary_but_act5_pose_is_distinct():
    from src.combat_geometry import archived_coverage, static_landmarks

    reference = archived_coverage()[0]
    path = ROOT/"diagnostics/stage2-live-1795841052870202300"
    effects = [read_image(next(path.glob(f"{i}-*.png"))) for i in (225, 226, 227, 228)]
    assert all(static_landmarks(reference, image)["verified"] for image in effects)
    act5 = read_image(ROOT/"diagnostics/stage2-live-1795840350725274500/37-deployment-ready.png")
    assert not static_landmarks(reference, act5)["verified"]
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.guard = SimpleNamespace(wait=lambda _: None)
    samples = iter(effects)
    trial.active = lambda *_: (next(samples), SimpleNamespace(overlays=[]), None)
    trial.verify_ground_view(reference, effects[-1], lambda _: pytest.fail("stationary view should not reproject"))
    assert trial.log["view_revalidations"][0]["result"] == "stationary-landmarks"


def test_fx_states_and_active_panel_from_labeled_screenshots():
    from src.perception import Detector

    folder = ROOT/"diagnostics/stage2-fx-labeled"
    for path in folder.glob("*.png"):
        reading = stage2.read_fx_control(read_image(path))
        assert reading["visual_state"] == path.stem.split("-")[0]
        assert reading["glyph_center_normalized"] == pytest.approx((.960, .030), abs=.004)
    assert stage2.read_fx_control(np.zeros((540, 960, 3), np.uint8))["visual_state"] == "unknown"
    active = Detector(1).detect(read_image(folder/"disabled-active-upgrade.png"))
    assert active.state.name == "ACTIVE_MATCH" and active.fields["currency"] == 1000
    assert any(item.name == "UNIT_UPGRADE_MENU" for item in active.overlays)
    assert active.fields["auto_upgrade"] == "off"


def test_fx_disabled_persists_through_archived_victory():
    from src.perception import Detector

    directory = ROOT/"diagnostics/stage2-live-1795847528866762400"
    for name in ("00-fx-preparation.png", "29-fx-active-handoff.png", "399-combat-outcome.png"):
        frame = read_image(directory/name)
        assert stage2.read_fx_control(frame)["visual_state"] == "disabled"
    assert Detector(1).detect(frame).state.name == "VICTORY"


def test_overhead_reference_is_isolated_and_native_preview_cues_replay():
    from src.combat_geometry import archived_coverage, static_landmarks
    from src.perception import Detector, features, scaled

    path = ROOT/"diagnostics/stage2-overhead-sample"
    reference, _, _, _ = archived_coverage("overhead")
    angled = archived_coverage()[0]
    assert not static_landmarks(reference, angled)["verified"]
    detector = Detector(1)
    detector.contextual_placement = True
    detector.placement_baseline = scaled(reference)
    good = read_image(path/"valid-preview.png")
    canonical = scaled(good)
    preview, _ = detector.detect_placement(features(canonical), canonical, (850/1920, 579/1077), 0)
    assert preview and preview.text == "valid"
    bad = read_image(path/"invalid-preview.png")
    native = stage17.native_restrictions(bad, 0)
    assert stage17.placement_exclusion(reference, [], stage17.settings()["loadout"][0], 18, native)[626, 851]
    canonical = scaled(bad)
    preview, _ = detector.detect_placement(features(canonical), canonical, (851/1920, 626/1080), 0)
    assert preview and preview.text != "valid"


def test_manual_overhead_requires_a_matching_pose_before_play():
    from src.combat_geometry import archived_coverage

    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.ensure_unselected = lambda **_: None
    checked = []
    trial.check_match = lambda: checked.append(True)
    frame = archived_coverage("overhead")[0]
    state = SimpleNamespace(state=SimpleNamespace(name="PRE_MATCH_START"))
    trial.active = lambda *args, **kwargs: (frame, state, None)
    assert not trial.initialize_manual_overhead(None)[2].accepted
    assert trial.log["pre_round"]["manual_pose_verified"] and checked == [True]
    frame = archived_coverage()[0]
    with pytest.raises(TrialStopped, match="Overhead pose"):
        trial.initialize_manual_overhead(None)
    assert checked == [True]


def test_automatic_overhead_runs_once_then_hands_off_to_map_registration(monkeypatch):
    directory = ROOT/"diagnostics/stage2-live-1795893287937310900"
    before = read_image(directory/"01-overhead-automatic-before.png")
    after = read_image(directory/"fast-overhead-outward-1.png")
    trial = object.__new__(stage2.CombatTrial)
    trial.log, trial.deadline = {}, None
    trial.camera_profile, trial.auto_overhead = "overhead", True
    events, guard_waits = [], []
    state = SimpleNamespace(overlays=[], state=SimpleNamespace(name="PRE_MATCH_START"))

    def active(label, **_):
        events.append(label)
        return (before if label == "overhead-automatic-before" else after), state, {}

    trial.active = active
    trial.guard = SimpleNamespace(wait=guard_waits.append, check=lambda: None)
    trial.coordinate = lambda _: {"over_roblox": True, "error_px": 0}
    trial.pixels = lambda point: point
    trial.sender = SimpleNamespace(move=lambda _: None,
                                   send=lambda batch: events.append(("pitch", batch[0].data.mouse.y)))
    trial.send_zoom_burst = lambda *args: events.append(args)
    trial.ensure_fx_disabled = lambda label, _: events.append(label)
    trial.ensure_unselected = lambda **_: None
    trial.check_match = lambda: events.append("map-registration")
    trial.read_text = lambda *_: {}
    monkeypatch.setattr(stage2, "matches_camera_profile", lambda *_: pytest.fail("Dedicated endpoint check ran"))

    route = stage17.inputs()[3]
    config = stage17.settings()
    scene, _, registration, _ = trial.initialize(None, None, None, route, config, False, "wheel")
    assert scene is after and not registration.accepted
    assert trial.coverage_projection is None
    assert events == (["preparation", "overhead-automatic-before"] + [(120, 4, "burst-wheel")]*6
                      + [("pitch", 1536)] + [(-120, 4, "burst-wheel")]*7
                      + ["overhead-profile-check", "map-registration", "deployment-ready", "active-handoff"])
    assert guard_waits == [.15, .12, .32]
    assert trial.log["camera_reset"]["movement_completed"]


def test_overhead_handoff_reuses_ground_after_older_account_vote_disappears():
    directory = ROOT/"diagnostics/stage2-live-1795896764250780700"
    vote = read_image(directory/"02-overhead-profile-check.png")
    active = read_image(directory/"05-deployment-ready.png")
    trial = object.__new__(stage2.CombatTrial)
    trial.camera_profile, trial.auto_overhead, trial.log = "overhead", True, {}
    trial.reference_route, trial.map_reader = stage17.inputs()[3], Minimap()
    trial.ensure_unselected = lambda **_: None
    trial.read_text = lambda *_: {}
    state = SimpleNamespace(state=SimpleNamespace(name="PRE_MATCH_START"))
    trial.active = lambda label, **_: ((vote if label == "overhead-profile-check" else active), state, None)
    def check_match():
        assert trial.matches_active_map(active, {"chapter": "Planet Greenie", "act": 1})

    trial.check_match = check_match
    assert not stage2.static_landmarks(vote, active)["verified"]
    unit = stage17.settings()["loadout"][0]
    scene, _, _, plans = trial.initialize_manual_overhead(trial.reference_route, unit)
    proof = trial.log["pre_round"]["handoff_registration"]
    assert scene is active and plans and trial.log["pre_round"]["pre_round_plan_reused"]
    assert proof["verified"] and proof["stationary"] > 30
    assert not stage2.static_landmarks(vote, np.roll(active, 28, axis=1), match_transition=True)["verified"]


@pytest.mark.parametrize(("states", "clicks", "stops"), [
    (("disabled",), 0, False), (("unknown",), 0, True),
    (("enabled", "enabled", "disabled"), 1, False),
    (("enabled", "unknown"), 0, True), (("enabled",)*6, 1, True),
])
def test_fx_preparation_requires_verified_state_and_at_most_one_click(states, clicks, stops):
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    reads = iter(states)
    trial.observe_fx_control = lambda *_: ({"visual_state": next(reads), "glyph_center_normalized": (.96, .03)},
                                           {"client_px": (500, 500)})
    trial.pixels = lambda p: (round(1920*p[0]), round(1080*p[1]))
    trial.move = lambda *_: None
    trial.ensure_unselected = lambda **_: None
    trial.guard = SimpleNamespace(wait=lambda _: None)
    sent = []
    trial.click = lambda *args: sent.append(args)
    if stops:
        with pytest.raises(TrialStopped, match="FX"):
            trial.ensure_fx_disabled("preparation", ("PRE_MATCH_START",))
    else:
        trial.ensure_fx_disabled("preparation", ("PRE_MATCH_START",))
    assert len(sent) == clicks


@pytest.mark.parametrize("control", ["burst-wheel", "burst-keys"])
def test_burst_zoom_groups_observations_and_checks_final_response(control):
    from tools.input_validation import Validation, ZoomUnverified

    for deltas, succeeds in (([0, 10, 20, 20, 20, 30, 40, 40], True),
                             ([0, 10, 20, 20, 20, 30, 30, 30], False)):
        trial = object.__new__(Validation)
        trial.log = {}
        trial.ensure_unselected = lambda **_: None
        trial.move = lambda *_: None
        trial.pixels = lambda point: point
        waits, bursts = [], []
        trial.guard = SimpleNamespace(wait=waits.append)
        trial.send_zoom_burst = lambda delta, count, mode: bursts.append((delta, count, mode))
        frames = iter(deltas[:1]+[value for delta in deltas[1:] for value in [delta]*3])
        state = SimpleNamespace(state=SimpleNamespace(name="ACTIVE_MATCH"), overlays=[])
        trial.frame = lambda _: (np.full((100, 100, 3), next(frames), np.uint8), state, None)
        if succeeds:
            trial.reset_camera(8, control=control)
            assert waits == [.08]*21 and len(bursts) == 6
            assert not trial.log["camera_reset"]["outward_detents_verified"]
        else:
            with pytest.raises(ZoomUnverified, match="unverified step"):
                trial.reset_camera(8, control=control)


def test_late_wheel_first_person_and_key_outward_mismatch_replay():
    wheel = ROOT/"diagnostics/stage2-live-1795849392932304000"
    keys = ROOT/"diagnostics/stage2-live-1795849261511491500"
    assert stage2.known_first_person(read_image(wheel/"09-reset-zoom_in-burst-5.png"))
    assert not stage2.known_first_person(read_image(wheel/"08-reset-zoom_in-burst-4.png"))
    outward = read_image(keys/"10-reset-zoom_out-burst-2.png")
    assert not stage2.known_first_person(outward)
    assert not stage2.matches_camera_profile(outward, "angled")


def test_live_overhead_joan_range_and_coverage_replay():
    from src.combat_geometry import archived_coverage, coverage_distance, static_landmarks

    directory = ROOT/"diagnostics/stage2-live-1795848738088702600"
    source, matrix, hull, uncertainty = archived_coverage("overhead")
    vote = read_image(next(directory.glob("*overhead-profile-check.png")))
    scene = read_image(directory/"04-deployment-ready.png")
    assert static_landmarks(source, vote)["verified"] and static_landmarks(vote, scene)["verified"]
    minimap = Minimap()
    now = minimap.observe(read_image(directory/"37-joan-receipt-state.png")).image
    old = minimap.observe(read_image(directory/"30-joan-slot-check.png")).image
    assert stage2.native_range_radius(now) is None
    radius = stage2.native_range_radius(now, old)
    assert radius == pytest.approx(14.2, abs=1)
    expected = stage2.project(matrix, [(840, 420)])[0]
    assert stage2.native_range_radius(now, old, expected_center=expected, center_tolerance=9) == radius
    assert stage2.native_range_radius(now, old, expected_center=(160, 50), center_tolerance=9) is None
    route = stage17.inputs()[3].path
    projection = matrix, hull, uncertainty
    assert coverage_distance((840, 420), route, projection, support_margin=0) < radius
    assert coverage_distance((1080, 400), route, projection, support_margin=0) > radius+uncertainty

    trial = object.__new__(stage2.CombatTrial)
    trial.camera_profile = "overhead"
    trial.log = {"native_ranges": {1: {"radius_map_px": radius}}}
    trial.coverage_projection, trial.route_for_scoring = projection, route
    known_a, known_b, unmeasured = (840, 420), (800, 620), (1780, 600)
    assert coverage_distance(unmeasured, route, projection, support_margin=0) is None
    plans = [stage2.Plan(known_a, "test", 1, [known_a, known_b, unmeasured])]
    area = np.zeros(scene.shape[:2], np.uint8)
    order = trial.order_candidates({"unit": "Joan", "slot": 1}, plans, area, np.ones_like(area),
                                   stage2.Registration())
    assert set(order[:2]) == {known_a, known_b}
    assert order[-1] == unmeasured


def test_key_zoom_burst_has_only_key_hold_and_releases_on_stop():
    from tools.input_validation import Validation

    trial = object.__new__(Validation)
    pressed, released, waits = [], [], []
    trial.key_is_down = lambda _: False
    trial.sender = SimpleNamespace(send=lambda *args: pressed.append(args),
                                   _send=lambda events: released.append(events) or 1)
    trial.guard = SimpleNamespace(check=lambda: None, wait=waits.append)
    trial.send_zoom_burst(120, 4, "burst-keys")
    assert len(pressed) == len(released) == 4 and waits == [.045]*4

    def emergency(_):
        raise TrialStopped("F8 emergency stop")

    trial.guard.wait = emergency
    with pytest.raises(TrialStopped, match="F8"):
        trial.send_zoom_burst(-120, 4, "burst-keys")
    assert len(pressed) == len(released) == 5


@pytest.mark.parametrize(("stamp", "selection", "prechecks", "expected"), [
    ("1795839478834830300", 75, (77, 78, 195, 196, 211, 212), ("valid",)*6),
    ("1795840350725274500", 183, (186, 187, 188, 272, 273),
     ("invalid", "invalid", "invalid", "unknown", "unknown")),
])
def test_fishi_replay_preserves_preview_checks_and_explores_another_region(stamp, selection, prechecks, expected):
    import json
    import math
    from src.perception import Detector, scaled
    from src.registration import Registration

    path = ROOT/f"diagnostics/stage2-live-{stamp}"
    report = json.loads((path/"report.json").read_text(encoding="utf-8"))
    captures = report["captures"]
    detector = Detector(1)
    detector.contextual_placement = True
    for index, verdict in zip(prechecks, expected):
        capture = captures[index]
        baseline = next(row["capture"] for row in reversed(report["placement_baselines"])
                        if int(row["capture"].split("-")[0]) < index)
        detector.placement_baseline = scaled(read_image(path/baseline))
        frame = read_image(path/capture["image"])
        x, y = capture["cursor"]["client_px"]
        assert detector.detect(frame, cursor=(x/frame.shape[1], y/frame.shape[0])).fields.get("placement_validity") == verdict

    trial = object.__new__(stage2.CombatTrial)
    trial.fit = stage17.inputs()[2]
    index = next(i for i, row in enumerate(report["deployments"]) if row["unit"] == "Fishi")
    attempt = report["deployments"][index]
    trial.log = {"deployments": report["deployments"][:index],
                 "native_ranges": {int(slot): value for slot, value in report.get("native_ranges", {}).items()}}
    occupied = [row["placement"]["point"] for row in trial.log["deployments"] if "placement" in row]
    unit = next(row for row in report["roster"] if row["slot"] == 3)
    scene = read_image(path/"37-deployment-ready.png")
    native = stage17.native_restrictions(read_image(path/captures[selection]["image"]), padding_px=0)
    restricted = trial.restricted_ground(scene, occupied, unit, 18, native)
    clearance = cv2.distanceTransform((restricted == 0).astype(np.uint8), cv2.DIST_L2, 5)
    plans = [stage2.Plan(tuple(row["projected"]), row["strategy"], row["coverage_proxy"],
                         list(map(tuple, row["correction_candidates"]))) for row in attempt["plans"]]
    ordered = trial.order_candidates(unit, plans, restricted, clearance, Registration())
    assert math.dist(*ordered[:2]) >= 500
    assert all(not restricted[y, x] for x, y in ordered[:2])
    if "placement" in attempt:
        assert tuple(attempt["placement"]["point"]) in ordered[:2]
    else:
        hovered = {tuple(row["point"]) for row in attempt["previews"]}
        assert ordered[1] not in hovered
        assert attempt["deferred_reason"] == "candidate-search-timeout"


def test_view_recovery_reprojects_and_rebuilds_only_inside_supported_ground(monkeypatch):
    from src.registration import Registration

    trial = object.__new__(stage2.CombatTrial)
    hull = np.float32([(100, 100), (600, 100), (600, 450), (100, 450)])
    old = Registration(matrix=np.eye(3), current_points=hull, inliers=10)
    shifted = np.eye(3)
    shifted[0, 2], shifted[1, 2] = 25, 15
    new = Registration(matrix=shifted, current_points=hull+[25, 15], inliers=10)
    capture = np.zeros((540, 960, 3), np.uint8)
    trial.log = {"occupied_points": [(300, 200)], "quarantined_slots": {3: (400, 200)},
                 "deployments": [{"placement": {"verified": True, "point": (300, 200)}}],
                 "confirmed_rejection_sites": [(250, 200)]}
    trial.loadout = [{"slot": 1}]
    trial.map_reader = SimpleNamespace(analyze=lambda _: None)
    trial.reference_route = None
    trial.active = lambda *_: (capture, SimpleNamespace(overlays=[], fields={}), None)
    fit = SimpleNamespace(project=lambda _: np.empty((0, 2)), viewport=np.ones(2))
    monkeypatch.setattr(stage2, "active_route_matches", lambda *_: True)
    monkeypatch.setattr(stage2, "register_ground", lambda *_: {})
    monkeypatch.setattr(stage2, "select_ground_registration", lambda *_: new)
    _, registration, initial = trial.recover_ground_view(capture, capture, capture, fit,
                                                        SimpleNamespace(corners=[]), old)
    assert registration is new and not initial
    assert trial.log["occupied_points"] == [(325, 215)]
    assert trial.log["quarantined_slots"] == {3: (425, 215)}
    assert trial.log["deployments"][0]["placement"]["original_point"] == (300, 200)
    assert trial.cached_plans == {1: []} and "confirmed_rejection_sites" not in trial.log
    assert stage2.reproject_positions(old, new, [(30, 30)], capture.shape) is None


def test_act4_panel_stays_detected_when_price_changes():
    from src.perception import Detector

    target = ROOT/"diagnostics/stage2-live-1795838822699595900"
    detector = Detector(1)
    for index, expected in ((36, False), (206, False), (213, True), (215, True), (218, True), (221, True)):
        frame = read_image(next(target.glob(f"{index}-*.png")))
        result = detector.detect(frame)
        assert ("UNIT_UPGRADE_MENU" in {o.name for o in result.overlays}) == expected


def test_act4_count_probe_remains_pending_and_accumulates_valid_reads(monkeypatch):
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.loadout, trial.counts, trial.cached_plans = [], {}, {}
    row = {"slot": 3, "unit": "Fishi", "placement_cost": 1300, "status": "pending",
           "count_reads": [], "retry_count_reads": [[None, (0, 3)], []]}
    trial.pending_slots = {3: {"unit": {"slot": 3, "unit": "Fishi", "placement_cost": 1300},
                               "row": row, "cap": None, "attempts": 2, "retry_at": 10}}
    clock = [10]
    monkeypatch.setattr(stage2.time, "monotonic", lambda: clock[0])
    reads = iter(([], [None, (0, 3)]))
    trial.probe_slot_count = lambda *_: next(reads)
    assert trial.retry_roster_probe(4321, [])
    assert row["reason"] == "count-probe-backoff" and 3 in trial.pending_slots
    clock[0] = 54
    assert not trial.retry_roster_probe(4321, [])
    clock[0] = 55
    assert trial.retry_roster_probe(4321, [])
    assert row["status"] == "enabled" and trial.loadout[0]["run_limit"] == 3


def test_combat_watchdog_recovers_panel_and_logs_affordable_pending_slot(monkeypatch):
    trial = object.__new__(stage2.CombatTrial)
    clock = [0]
    monkeypatch.setattr(stage2.time, "time", lambda: clock[0])
    monkeypatch.setattr(stage2.time, "monotonic", lambda: clock[0])
    trial.guard = SimpleNamespace(wait=lambda _: None, check=lambda: None)
    trial.loadout = [{"slot": 2, "unit": "Shinobi", "placement_cost": 350, "run_limit": 6}]
    trial.pending_slots = {3: {"unit": {"slot": 3, "placement_cost": 1300}, "retry_at": 90}}
    trial.log = {"deployment_counts": {2: 6}, "roster": [
        {"slot": 2, "status": "enabled", "placement_cost": 350, "target": 6},
        {"slot": 3, "status": "pending", "placement_cost": 1300, "reason": "count-probe-backoff"}]}
    frames = iter(((1, []), (13, [SimpleNamespace(name="UNIT_UPGRADE_MENU")]), (14, [])))

    def observe():
        item = next(frames, None)
        if item is None:
            raise stage2.MatchFinished("VICTORY")
        clock[0], overlays = item
        return None, SimpleNamespace(state=SimpleNamespace(name="ACTIVE_MATCH"),
                                     fields={"currency": 4321, "wave": 10}, overlays=overlays), None

    trial.frame = observe
    trial.read_text = lambda *_: {}
    trial.active = lambda *_: (None, None, None)
    dismissed = []
    trial.dismiss_upgrade_panel = lambda unit, _: dismissed.append(unit["slot"]) or True
    with pytest.raises(stage2.MatchFinished, match="VICTORY"):
        trial.run_combat(None, None, None, None, None, [], {})
    assert dismissed == [2]
    assert trial.log["combat_recoveries"] == [{"at": 13, "reason": "no-progress", "idle_seconds": 12,
            "slots": {2: "placement-limit-reached", 3: "count-probe-backoff"}, "result": "upgrade-panel-cleared"}]
    assert trial.log["deployment_decisions"][-1]["slots"][3] == "count-probe-backoff"


def test_ground_view_waits_out_transient_effect_but_stops_on_persistent_change(monkeypatch):
    trial = object.__new__(stage2.CombatTrial)
    trial.guard = SimpleNamespace(wait=lambda _: None)
    monkeypatch.setattr(stage2, "ground_view_changed", lambda scene, frame: frame != scene)
    steady = iter(("effect", "reference", "reference"))
    trial.active = lambda *_: (next(steady), SimpleNamespace(overlays=[]), None)
    trial.verify_ground_view("reference", "effect")
    trial.active = lambda *_: ("different-camera", SimpleNamespace(overlays=[]), None)
    with pytest.raises(TrialStopped, match="Ground view changed"):
        trial.verify_ground_view("reference", "different-camera")


def test_act_three_archive_requires_chapter_route_and_expected_act():
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.reference_route = stage17.inputs()[3]
    trial.map_reader = Minimap()
    directory = ROOT/"diagnostics/stage2-live-1795831966863872500"
    frame = read_image(directory/"33-match-recheck.png")
    fields = {"chapter": "Planet Greenie", "act": 3}
    assert trial.matches_active_map(frame, fields)
    assert not trial.matches_active_map(frame, dict(fields, chapter="Walled City"))
    assert not trial.matches_active_map(np.zeros_like(frame), fields)
    trial.expected_act = 2
    assert not trial.matches_active_map(frame, fields)


def test_configured_roster_skips_disabled_empty_and_excluded_and_fills_limits():
    config = stage17.settings()
    first, second, third = config["loadout"]
    config["loadout"] = [first, dict(second, priority=2), third, {"slot": 4},
                         dict(first, slot=5, enabled=False), dict(first, slot=6, placement_limit=2)]
    roster = stage2.configured_loadout(config, None, [3])
    assert [u["slot"] for u in roster] == [2, 1, 6]
    counts = dict.fromkeys((2, 1, 6), 0)
    deferred = {2: 5}
    for tick in range(14):
        action, unit = stage2.next_action(roster, counts, [], deferred, 3000, tick, POLICY)
        assert action == "deploy"
        assert tick >= 5 or unit["slot"] != 2
        counts[unit["slot"]] += 1
    assert counts == {2: 6, 1: 6, 6: 2}
    assert stage2.next_action(roster, counts, [], deferred, 3000, 20, POLICY) == ("wait", None)


def test_unpainted_cliff_faces_are_blocked_without_using_their_color():
    native = np.zeros((540, 960), np.uint8)
    native[160:178, 240:288] = 255
    native[254:267, 300:700] = 255
    road = np.zeros_like(native)
    road[250:272, 300:700] = 255
    for face in ((72, 54, 45), (35, 110, 120)):
        scene = np.full((*native.shape, 3), 145, np.uint8)
        scene[160:202, 240:288] = face
        mask = stage2.elevated_restrictions(scene, road, native)
        assert mask[192, 261]
        assert not mask[220, 261] and not mask[279, 410]


def test_red_combat_effect_is_not_a_defeat_banner(monkeypatch):
    trial = object.__new__(stage2.CombatTrial)
    monkeypatch.setattr(stage2.time, "monotonic", lambda: 1)
    trial.read_text = lambda *_: {"banner": "Enemies Remaining\n2"}
    assert not trial.confirm_red_defeat(None)
    trial.defeat_probe_at = 0
    trial.read_text = lambda *_: {"banner": "DEFEAT!!!\nTotal Time"}
    assert trial.confirm_red_defeat(None)


def test_repeated_confirmed_rejection_marks_region_only_with_ground_evidence():
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.last_terrain_evidence = False
    shape = (1080, 1920)
    for point in [(640, 360), (650, 390)]:
        trial.record_preview({"point": point, "outcome": "invalid", "readings": ["invalid"]*2}, shape)
    assert not trial.log
    trial.last_terrain_evidence = True
    for point in [(640, 360), (640, 360), (650, 390)]:
        sample = {"point": point, "outcome": "invalid", "readings": ["invalid"]*2}
        trial.record_preview(sample, shape)
    assert sample["rejected_region"] == (645, 375)
    assert trial.log["rejected_terrain_regions"] == [(645, 375)]


def test_open_ground_search_spreads_and_finds_other_regions_after_occupancy():
    road = np.zeros((540, 960), np.uint8)
    road[285:302, 115:852] = 255
    blocked = cv2.dilate(road, np.ones((31, 31), np.uint8))
    distance = cv2.distanceTransform(255-road, cv2.DIST_L2, 5)

    def proposals(mask, occupied):
        clearance = cv2.distanceTransform(255-mask, cv2.DIST_L2, 5)
        return [p.point for p in stage2.open_ground_plans(distance, mask, occupied, clearance)]

    before = proposals(blocked, [])
    for point in [p for p in before if p[0] < 480]:
        cv2.circle(blocked, point, 34, 255, -1)
    after = proposals(blocked, before[:3])
    assert max(x for x, _ in after)-min(x for x, _ in after) > 400
    assert all(not blocked[y, x] for x, y in after)
    assert len(set(after)-set(before)) > 3


def test_watchdog_cancels_and_defers_without_a_purchase():
    trial = object.__new__(stage2.CombatTrial)
    trial.candidate_search_attempts = 1
    trial.active = lambda: (None, SimpleNamespace(fields={}), None)
    scene = np.zeros((540, 960, 3), np.uint8)
    trial.select_unit = lambda *a, **kw: scene
    trial.restricted_ground = lambda *args: scene[:, :, 0].copy()
    trial.deployment_plans = lambda *args: [stage2.Plan((300, 300), "test", 1, [(300, 300), (450, 300)])]
    trial.order_candidates = lambda *args: [(300, 300), (450, 300)]
    trial.move = lambda *_: {"error_px": 0}
    trial.collect_preview = lambda *a, **kw: ("unknown", ["unknown"])
    trial.last_terrain_evidence = False
    cancel = []
    trial.cancel = lambda: cancel.append("Q")
    reports = []
    trial.try_deployment(stage17.settings()["loadout"][0], scene, None, None, None, None, [], [], reports, 18, 250, 12)
    assert cancel == ["Q"] and reports[0]["cancel_verified"]
    assert reports[0]["deferred_reason"] == "candidate-hover-limit"
    assert "placement" not in reports[0]


def test_progression_stable_buttons_and_declines_world_skip():
    phases = [("VICTORY", "Next"), ("ITEM_REWARD", "Continue"),
              ("UNKNOWN", "Next Level"), ("WORLD_SKIP_CONFIRMATION", "Cancel"), ("PRE_MATCH_START", "")]
    trial = SimpleNamespace(log={}, guard=SimpleNamespace(wait=lambda _: None), hud={}, combat_active=True)
    clicks = []
    box = (.4, .5, .5, .55)

    def capture(*args):
        state, caption = phases[len(clicks)]
        frame = np.zeros((200, 200, 3), np.uint8)
        frame[90:122, 72:109] = (0, 0, 225) if caption == "Cancel" else (0, 180, 0)
        return frame, SimpleNamespace(state=SimpleNamespace(name=state, bbox=(.38, .35, .52, .47)), overlays=[]), None

    trial.ocr = SimpleNamespace(locate=lambda *_: [(phases[len(clicks)][1], box), ("Replay", (.6,.5,.7,.55))])
    trial.frame = capture
    trial.pixels = lambda p: tuple(round(v*200) for v in p)
    trial.move = lambda *_: None
    trial.click = lambda name, *_: clicks.append(name)
    story_progression.advance(trial)
    assert clicks == ["story-next", "story-dismiss-reward", "story-next-level", "story-decline-world-skip"]


def test_progression_does_not_click_unverified_next_level():
    trial = SimpleNamespace(log={}, hud={}, combat_active=False, ocr=object())
    with pytest.raises(TrialStopped, match="Timed out"):
        story_progression.advance(trial, seconds=0)
    assert trial.log["story_navigation"] == []


def test_recorded_story_screens_expose_distinct_navigation_controls():
    from src.perception import Detector, OCR

    detector, ocr = Detector(1), OCR()
    victory = read_image(ROOT/"diagnostics/stage2-live-1795848738088702600/391-combat-outcome.png")
    assert detector.detect(victory).state.name == "VICTORY"
    labels = list(ocr.locate(victory, story_progression.DIALOG))
    assert story_progression.labeled_button(victory, labels, {"next"}) == pytest.approx((.40, .69), abs=.02)
    assert story_progression.labeled_button(victory, labels, {"next level"}) is None
    reward = read_image(ROOT/"references/item.png")
    assert detector.detect(reward).state.name == "ITEM_REWARD"
    assert story_progression.reward_dismissal(reward, list(ocr.locate(reward, story_progression.DIALOG))) is not None
    skip = read_image(ROOT/"references/worldskipprompt.png")
    state = detector.detect(skip).state
    assert state.name == "WORLD_SKIP_CONFIRMATION"
    x1, _, x2, y2 = state.bbox
    labels = list(ocr.locate(skip, (x1-.10, y2, x2+.10, y2+.18)))
    assert story_progression.labeled_button(skip, labels, {"cancel"}, red=True) == pytest.approx((.57, .57), abs=.02)


def test_progression_waits_through_stale_active_hud_until_next_act():
    trial = SimpleNamespace(log={}, guard=SimpleNamespace(wait=lambda _: None), hud={}, combat_active=True)
    box = (.4, .5, .5, .55)
    clicks = []
    reads = iter([("VICTORY", None)]*2 + [("ACTIVE_MATCH", 1), ("ACTIVE_MATCH", 1)]
                 + [("UNKNOWN", None)]*2 + [("ACTIVE_MATCH", 1)]*3 + [("MATCH_LOADING", None)]
                 + [("ACTIVE_MATCH", 2)]*3)
    image = np.zeros((200, 200, 3), np.uint8)
    image[90:122, 72:109] = (0, 180, 0)

    def capture(*_):
        state, act = next(reads)
        return image, SimpleNamespace(state=SimpleNamespace(name=state), overlays=[], fields={"act": act}), None

    trial.frame = capture
    trial.ocr = SimpleNamespace(locate=lambda *_: [("Next" if not clicks else "Next Level", box),
                                                  ("Replay", (.6,.5,.7,.55))])
    trial.pixels = lambda p: tuple(round(v*200) for v in p)
    trial.move = lambda *_: None
    trial.click = lambda name, *_: clicks.append(name)
    story_progression.advance(trial, expected_act=2)
    assert clicks == ["story-next", "story-next-level"]
    assert trial.log["story_arrival"] == {"state": "ACTIVE_MATCH", "act": 2, "expected_act": 2, "loading_seen": True}


def test_chained_act_defers_start_vote_until_identity_can_verify():
    trial = object.__new__(stage2.CombatTrial)
    trial.expected_act = 2
    trial.log = {"pre_round": {"vote_sent": False}}
    trial.vote_yes(None)
    assert trial.log["pre_round"] == {"vote_sent": False, "vote_deferred": "next-act-identity-unverified"}


def test_archived_fishi_clean_probe_resolves_earlier_conflicting_ocr(monkeypatch):
    import json

    path = ROOT/"diagnostics/stage2-live-1795847528866762400/report.json"
    archived = json.loads(path.read_text(encoding="utf-8"))
    row = next(r for r in archived["roster"] if r["slot"] == 3)
    history = row["retry_count_reads"]
    row["retry_count_reads"] = [[tuple(pair) if pair is not None else None for pair in history[0]]]
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.loadout, trial.counts, trial.cached_plans = [], {}, {}
    unit = {"slot": 3, "unit": "Fishi", "placement_cost": 1300}
    trial.pending_slots = {3: {"unit": unit, "row": row, "cap": None, "attempts": 1, "retry_at": 10}}
    monkeypatch.setattr(stage2.time, "monotonic", lambda: 10)
    trial.probe_slot_count = lambda *_: list(map(tuple, history[1]))
    assert trial.retry_roster_probe(2000, [])
    assert trial.loadout[0]["placement_limit"] == 3 and trial.pending_slots == {}
    assert trial.starting_limit_from_probes([[(0, 3)]*2, [(0, 4)]*2]) is None


def test_archived_low_wallet_defers_before_selecting_or_moving():
    import json

    path = ROOT/"diagnostics/stage2-live-1795848738088702600/report.json"
    archived = json.loads(path.read_text(encoding="utf-8"))
    balance = next(r["available_yen"] for r in archived["deployments"]
                   if r["unit"] == "Joan" and r.get("deferred_reason") == "insufficient-funds-before-click")
    trial = object.__new__(stage2.CombatTrial)
    trial.active = lambda: (None, SimpleNamespace(fields={"currency": balance}), None)
    trial.select_unit = lambda *a, **kw: pytest.fail("Unaffordable slot must not be selected")
    trial.cancel = lambda: pytest.fail("No input was sent to cancel")
    reports = []
    trial.try_deployment(stage17.settings()["loadout"][0], None, None, None, None, None, [], [], reports, 18, 250, 12)
    assert reports[0]["deferred_reason"] == "insufficient-funds-before-selection"
    assert reports[0]["previews"] == []


def test_unit_index_advises_role_without_overriding_live_cost_or_limit():
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.active = lambda *_: (None, SimpleNamespace(fields={"currency": 900}), None)
    trial.read_text = lambda *_: {"slot-1": "Lv.1\n850\nBulma", "slot-2": "Lv.1\n600\nCyborg",
                                  "slot-3": "Lv.1\n350\nNew Unit"}
    trial.probe_slot_count = lambda *_: [(0, 2), (0, 2)]
    trial.loadout = trial.discover_roster([], [], None)
    farm, hill = trial.loadout
    trial.counts, trial.cached_plans = {1: 0, 2: 0}, {}
    assert trial.retry_roster_probe(900, [])
    unknown = trial.loadout[-1]
    assert (farm["canonical_unit"], farm["role"], farm["placement_cost"], farm["placement_limit"]) == (
        "Bulby", "farm", 850, 2)
    assert trial.log["roster"][0]["catalog"]["cost_hint"] == 800
    assert stage2.terrain_category(hill) == "hill" and hill["placement_limit"] == 2
    assert "canonical_unit" not in unknown
    assert stage2.next_action([farm, hill, unknown], {1: 0, 2: 0, 3: 0}, [], {}, 900, 0, POLICY) == (
        "deploy", hill)


def test_older_account_hotbar_reads_full_variants_and_queues_live_count_checks():
    from src.perception import OCR

    directory = ROOT/"diagnostics/stage2-live-1795897180282862100"
    frame = read_image(directory/"06-roster-startup.png")
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.active = lambda *_: (frame, SimpleNamespace(fields={"currency": 1200}), None)
    trial.read_text = OCR().read
    probes = []
    trial.probe_slot_count = lambda unit, _: probes.append(unit["slot"]) or [(0, 6), (0, 6)]
    loadout = trial.discover_roster(stage17.settings()["loadout"], (), None)
    roster = trial.log["roster"]
    assert [row["unit"] for row in roster] == ["Spirit Reaper", "C.E.O.", "Somber (Buzzsaw)",
                                               "Cyborg", "Captain (Timeskip)", "Elfy (Sylph)"]
    assert probes == [1] and len(loadout) == 1
    assert roster[2]["reason"] == "awaiting-funds-for-count-probe"
    assert roster[4]["reason"] == roster[5]["reason"] == "deferred-for-opening-defense"
    assert trial.verified_hotbar[5] == "Captain (Timeskip)\n1000"
    assert trial.pending_slots[2]["unit"]["farm_auto_upgrade"]
    assert trial.pending_slots[4]["unit"]["terrain"] == "hill"
    assert trial.pending_slots[5]["unit"]["requires_path_coverage"]
    assert not trial.pending_slots[6]["unit"]["requires_path_coverage"]
    assert roster[5]["role"] == "support" and roster[5]["terrain"] == "hybrid"
    assert not stage2.read_slot_tile("Lv.100\n1400\nomber\n(Buzzsaw)")


def test_verified_farm_auto_upgrade_waits_for_first_combat_copy():
    ceo = {"unit": "C.E.O.", "slot": 2, "placement_cost": 550, "role": "farm", "run_limit": 3}
    somber = {"unit": "Somber (Buzzsaw)", "slot": 3, "placement_cost": 1400, "run_limit": 4}
    receipt = {"role": "farm", "farm_auto_upgrade": True, "placement": {"verified": True, "clicked_at": 0}}
    roster = [ceo, somber]
    cooldown = {3: 80}
    assert stage2.next_action(roster, {2: 3, 3: 0}, [receipt], cooldown, 2739, 60, POLICY) == ("wait", None)
    assert stage2.next_action(roster, {2: 3, 3: 1}, [receipt], cooldown, 1300, 60, POLICY) == ("wait", None)
    assert stage2.next_action(roster, {2: 3, 3: 1}, [receipt], cooldown, 2739, 60, POLICY) == ("upgrade", receipt)


def test_archived_somber_missing_closing_parenthesis_can_queue_live_verification():
    import json

    path = ROOT/"diagnostics/stage2-live-1795899699588163000/report.json"
    rows = json.loads(path.read_text(encoding="utf-8"))["roster_at_startup"]
    text = rows[2]["tile_text"]
    assert text.endswith("(Buzzsaw")
    assert stage2.read_slot_tile(text) == ("Somber (Buzzsaw)", 1400)
    assert stage2.read_slot_tile(text.replace("1400", "1000")) is None
    assert stage2.read_slot_tile(text.replace("Somber", "omber")) is None

    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.active = lambda *_: (None, SimpleNamespace(fields={"currency": 900}), None)
    trial.read_text = lambda *_: {"slot-3": text}
    trial.probe_slot_count = lambda *_: pytest.fail("The archived opening wallet cannot afford Somber")
    assert not trial.discover_roster([], (), None)
    pending = trial.pending_slots[3]
    assert pending["row"]["reason"] == "awaiting-funds-for-count-probe"
    assert pending["unit"]["canonical_unit"] == "Somber (Buzzsaw)"
    assert "placement_limit" not in pending["unit"]


def test_archived_cyborg_prefers_green_verified_hill_region_without_reusing_occupied_point():
    directory = ROOT/"diagnostics/stage2-live-1795899699588163000"
    scene = read_image(next(directory.glob("*-deployment-ready.png")))
    selected = read_image(directory/"54-cyborg-select-after.png")
    trial = object.__new__(stage2.CombatTrial)
    trial.camera_profile, trial.cached_plans = "overhead", {}
    trial.neutral_source_frame = read_image(directory/"45-cyborg-slot-check.png")
    used, far = (520, 680), (1420, 720)
    trial.log = {"deployments": [{"slot": 4, "placement": {"point": used, "verified": True},
                                  "strategic_click_checks": [{"point": far, "verified": False,
                                                             "source": "native-preview-solid-rim"}]}]}
    unit = {"unit": "Cyborg", "slot": 4, "role": "offensive", "terrain": "hill"}
    restricted = trial.deployment_restrictions(scene, [used], unit, 18, selected,
                                                stage17.native_restrictions(selected, 0))
    clearance = cv2.distanceTransform((restricted == 0).astype(np.uint8), cv2.DIST_L2, 5)
    registration = stage2.Registration()
    plans = trial.deployment_plans(unit, scene, None, None, stage17.inputs()[3], registration, [], [used], restricted)
    points = trial.order_candidates(unit, plans, restricted, clearance, registration)
    labels = trial.live_hill_surfaces
    home = labels[used[1], used[0]]
    assert home and labels[far[1], far[0]] not in (0, home)
    assert used not in points and all(labels[y, x] == home for x, y in points[:2])
    trial.authorize_offensive_click(unit, used, read_image(directory/"113-final-pre-click.png"))
    with pytest.raises(stage2.StrategicCoverageUnverified, match="road interior"):
        trial.authorize_offensive_click(unit, far, read_image(directory/"139-placement-before-1.png"))


def test_terrain_rejections_are_scoped_by_placement_category(monkeypatch):
    trial = object.__new__(stage2.CombatTrial)
    trial.log, trial.last_terrain_evidence = {}, {}
    monkeypatch.setattr(stage2, "confirmed_rejection", lambda _: True)
    for category, offset in (("ground", 100), ("hill", 300)):
        for x in (offset, offset+20):
            trial.record_preview({"point": (x, 200), "terrain_category": category}, (1080, 1920))
    assert trial.log["rejected_terrain_regions"] == [(110, 200)]
    assert trial.log["category_terrain_rejections"]["hill"]["regions"] == [(310, 200)]


def test_latest_manual_overhead_reuses_countdown_plan_after_verified_handoff():
    from src.combat_geometry import coverage_distance

    directory = ROOT/"diagnostics/stage2-live-1795886803456316400"
    before = read_image(directory/"01-overhead-profile-check.png")
    after = read_image(directory/"04-deployment-ready.png")
    route = stage17.inputs()[3]
    trial = object.__new__(stage2.CombatTrial)
    trial.camera_profile, trial.log = "overhead", {}
    trial.ensure_unselected = lambda **_: None
    trial.check_match = lambda: None
    trial.read_text = lambda *_: {}
    trial.active = lambda label, **_: ((before if label == "overhead-profile-check" else after),
                                       SimpleNamespace(state=SimpleNamespace(name="PRE_MATCH_START")), {})
    unit = stage17.settings()["loadout"][0]
    scene, _, registration, plans = trial.initialize_manual_overhead(route, unit)
    assert scene is after and plans and trial.log["pre_round"]["pre_round_plan_reused"]

    # The archived first Joan purchase can be saved only while the current view
    # and native minimap range support its map-relative position.
    row = {"unit": "Joan", "slot": 1, "placement": {"verified": True, "point": (840, 420)}}
    trial.profile = {"validated_positions": []}
    trial.route_for_scoring = route.path
    assert coverage_distance(row["placement"]["point"], route.path, trial.coverage_projection) < 14.2
    trial.log["native_ranges"] = {1: {"radius_map_px": 14.2}}
    trial.remember_regions([row], registration, scene.shape)
    saved, = trial.profile["validated_positions"]
    assert saved["camera_profile"] == "overhead" and saved["successful_purchases"] == 1
    area = np.zeros(scene.shape[:2], np.uint8)
    clearance = np.full_like(area, 35)
    assert (840, 420) in trial.order_candidates(unit, plans, area, clearance, registration)
    area[420, 840] = 255
    assert (840, 420) not in trial.order_candidates(unit, plans, area, clearance, registration)


@pytest.mark.parametrize("interrupt", ["F8 emergency stop", "Roblox lost focus"])
def test_automatic_overhead_interrupts_before_pitch(tmp_path, interrupt):
    from src.combat_geometry import archived_coverage

    trial = object.__new__(stage2.CombatTrial)
    trial.log, trial.output, trial.deadline = {}, tmp_path, None
    before = archived_coverage("angled")[0]
    trial.active = lambda *args, **kwargs: (before, SimpleNamespace(overlays=[]), {})
    trial.pixels = lambda point: point
    trial.coordinate = lambda _: {"over_roblox": True, "error_px": 0}
    events = []
    trial.sender = SimpleNamespace(move=lambda _: None, send=lambda _: events.append("pitch"))
    trial.send_zoom_burst = lambda *args: events.append(args)

    def stop_on_settle(_):
        raise TrialStopped(interrupt)

    trial.guard = SimpleNamespace(wait=stop_on_settle, check=lambda: None)
    with pytest.raises(TrialStopped, match=interrupt):
        trial.prepare_automatic_overhead(("PRE_MATCH_START",))
    assert events == [(120, 4, "burst-wheel")]*6
    assert not trial.log["camera_reset"].get("movement_completed")


def test_overhead_registration_replays_previously_rejected_final_frames():
    directory = ROOT/"diagnostics/stage2-live-1795888542202277000"
    for pose in ("01-overhead-automatic-before.png", "fast-overhead-outward-1.png",
                 "fast-overhead-outward-2.png"):
        assert stage2.matches_camera_profile(read_image(directory/pose), "overhead")


def test_countdown_roster_replays_named_tiles_and_rechecks_changed_tiles():
    directory = ROOT/"diagnostics/stage2-live-1795886803456316400"
    before = read_image(directory/"01-overhead-profile-check.png")
    current = read_image(directory/"06-roster-startup.png")
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {}
    trial.active = lambda *_: (current, SimpleNamespace(fields={"currency":1500}), None)
    trial.pre_round_hotbar = (before, {"slot-1": "250\nJoan", "slot-2": "350\nShinobi", "slot-3": "1300\nFishi"})
    reads = []
    trial.read_text = lambda _, regions: reads.append(list(regions)) or {}
    trial.probe_slot_count = lambda *_: pytest.fail("Fishi's discovery must not delay Joan")
    assert [u["unit"] for u in trial.discover_roster(stage17.settings()["loadout"], (), None)] == ["Joan", "Shinobi"]
    assert reads == [["slot-4", "slot-5", "slot-6"]]
    assert trial.log["roster_handoff"]["reused_tiles"] == ["slot-1", "slot-2", "slot-3"]
    region = stage17.hotbar({"slot": 1})[1]
    h, w = current.shape[:2]
    x1, y1, x2, y2 = [round(x*dim) for x, dim in zip(region, (w,h,w,h))]
    current[y1:y2, x1:x2] = 0
    assert not stage2.matching_hotbar_tile(before, current, region)


def test_expanded_catalog_distinguishes_terrain_role_and_missing_cost():
    index = stage2.unit_catalog()
    assert len({unit["name"] for unit in index.values()}) == 581
    assert index["orwin"] is index["commander"]
    assert index["commander"]["support_target"] == "allies"
    assert "terrain" not in index["captain (god)"] or index["captain (god)"]["terrain"] == "hybrid"
    assert index["golden tyrant (emperor)"]["terrain"] == "hill"
    assert "placement_cost" not in index["golden tyrant (emperor)"]


def test_hill_proposals_require_category_mask_and_current_clearance():
    restricted = np.zeros((200, 320), np.uint8)
    cap = np.zeros_like(restricted)
    cap[52:82, 86:126] = 255
    distance = np.full(restricted.shape, 25, np.float32)
    clearance = distance.copy()
    restricted[60:73, 93:107] = 255
    plans = stage2.open_ground_plans(distance, restricted, [], clearance, candidate_mask=cap)
    assert plans
    assert all(cap[y, x] and not restricted[y, x] for x, y in (plan.point for plan in plans))


def test_ally_support_prefers_a_buildable_position_near_deployed_offense():
    trial = object.__new__(stage2.CombatTrial)
    trial.log = {"deployments": [{"slot": 1, "placement": {"point": (410, 420), "verified": True}}]}
    area = np.zeros((1080, 1920), np.uint8)
    clearance = np.full_like(area, 32)
    near, far = (480, 420), (840, 420)
    plans = [stage2.Plan(far, "test", 1, [far, near])]
    unit = {"slot": 2, "unit": "Commander", "role": "support", "support_target": "allies"}
    assert trial.order_candidates(unit, plans, area, clearance, stage2.Registration())[0] == near


def test_two_act_runner_replaces_match_state_and_reuses_chapter_profile(tmp_path, monkeypatch):
    from contextlib import nullcontext
    import sys

    trials = []

    class Trial:
        def __init__(self, *_):
            self.detector = SimpleNamespace()
            self.log = {}
            self.pending_slots = {}
            trials.append(self)

        def initialize(self, *_):
            assert not self.pending_slots and "occupied_points" not in self.log
            return None, None, None, []

        def discover_roster(self, *_):
            return []

        def run_combat(self, *_):
            act = len(trials)
            self.log.update(map_verification={"act": act}, occupied_points=[(200, 300)])
            self.pending_slots[3] = object()
            if act == 1:
                self.profile["validated_positions"].append({"unit": "Joan"})
            else:
                assert self.expected_act == 2
                assert self.profile["validated_positions"] == [{"unit": "Joan"}]
            raise stage2.MatchFinished("VICTORY")

    monkeypatch.setattr(sys, "argv", ["stage2", "--live", "--arm", "--progress-matches", "2"])
    monkeypatch.setattr(stage2, "ROOT", tmp_path)
    monkeypatch.setattr(stage2, "PROFILE", tmp_path/"profile.json")
    monkeypatch.setattr(stage2, "LEGACY_PROFILE", tmp_path/"legacy.json")
    monkeypatch.setattr(stage2, "settings", lambda: {"loadout": []})
    monkeypatch.setattr(stage2, "inputs", lambda: (None,)*4)
    monkeypatch.setattr(stage2, "saved_reset", lambda _: None)
    capture = SimpleNamespace(windows=None, grab=lambda: (None, None), close=lambda: None)
    monkeypatch.setattr(stage2, "Capture", lambda: capture)
    monkeypatch.setattr(stage2, "Guard", lambda *_: SimpleNamespace(monitor=nullcontext))
    monkeypatch.setattr(stage2, "CombatTrial", Trial)
    advanced = []
    monkeypatch.setattr(stage2, "advance", lambda trial, *, expected_act: advanced.append((trial, expected_act)))
    assert stage2.main() == 0
    assert len(trials) == 2 and advanced == [(trials[0], 2)]


def test_archived_joan_candidate_needs_coverage_at_the_final_click():
    import json

    directory = ROOT/"diagnostics/stage2-live-1795893624445316500"
    report = json.loads((directory/"report.json").read_text(encoding="utf-8"))
    first, second = [row for row in report["deployments"] if row["unit"] == "Joan"][:2]
    misses = tuple(first["placement"]["point"])
    reaches = tuple(second["placement"]["point"])
    assert misses == (1080, 560) and list(misses) in first["candidate_shortlist"]
    scene = read_image(directory/"05-deployment-ready.png")
    trial = object.__new__(stage2.CombatTrial)
    trial.camera_profile = "overhead"
    trial.log, trial.counts = {"deployments": [{"slot": 1}]}, {1: 0}
    trial.route_for_scoring = stage17.inputs()[3].path
    unit = {"unit": "Joan", "role": "offensive", "slot": 1, "placement_cost": 250,
            "run_limit": 6, "placement_limit": 6}
    restricted = trial.restricted_ground(scene, [], unit, 18, None)
    plans = [stage2.Plan(point, "archived", 1, [point]) for point in (misses, reaches)]
    order = trial.order_candidates(unit, plans, restricted, np.full_like(restricted, 35), stage2.Registration())
    assert set(order) == {misses, reaches}

    previews = {misses: read_image(directory/"21-final-pre-click.png"),
                reaches: read_image(directory/"48-placement-before-1.png")}
    clicks = []
    trial.count = lambda *_: 0

    def frame(label, point):
        is_receipt = label.startswith("placement-after")
        result = SimpleNamespace(state=SimpleNamespace(name="ACTIVE_MATCH"),
                                 fields={"currency": 950 if is_receipt else 1200,
                                         "placement_validity": None if is_receipt else "valid"},
                                 overlays=[SimpleNamespace(name="UNIT_UPGRADE_MENU")] if is_receipt else [])
        return previews[point], result, {"over_roblox": True, "error_px": 0}

    trial.frame = frame
    trial.click = lambda _, point, __: clicks.append(point) or {"sent_at": 1.}
    with pytest.raises(stage2.StrategicCoverageUnverified, match="road interior"):
        trial.commit_unit(unit, misses, stage17.hotbar(unit)[2], 250, 2)
    assert not clicks and trial.counts[1] == 0
    assert trial.commit_unit(unit, reaches, stage17.hotbar(unit)[2], 250, 2)["verified"]
    assert clicks == [reaches] and trial.counts[1] == 1
    false, positive = trial.log["deployments"][0]["strategic_click_checks"]
    assert false["road_core_samples"] == 0 and positive["road_core_samples"] >= 3


@pytest.mark.parametrize(("baseline", "frames", "point", "expected"), [
    ("47-fishi-slot-check.png", ("50-placement-before-0.png", "51-placement-before-1.png",
                                 "52-final-pre-click.png"), (700, 580), "valid"),
    ("47-fishi-slot-check.png", ("59-placement-before-0.png", "60-placement-before-1.png"),
     (600, 580), "valid"),
    ("67-joan-slot-check.png", ("74-placement-before-0.png", "75-placement-before-1.png",
                                 "76-placement-before-2.png"), (700, 580), "valid"),
    ("47-fishi-slot-check.png", ("56-relative-pointer-nudge-after.png",), (1300, 800), "invalid"),
])
def test_automatic_overhead_replays_native_local_ring_and_click_coverage(baseline, frames, point, expected):
    from src.perception import Detector, features, scaled

    directory = ROOT/"diagnostics/stage2-live-1795895419496419000"
    detector = Detector(1)
    detector.contextual_placement = detector.overhead_placement = True
    detector.placement_baseline = scaled(read_image(directory/baseline))
    trial = object.__new__(stage2.CombatTrial)
    trial.camera_profile, trial.log = "overhead", {}
    trial.ground = stage2.ground_image(read_image(directory/"05-deployment-ready.png"))
    for name in frames:
        frame = read_image(directory/name)
        canonical = scaled(frame)
        cursor = point[0]/frame.shape[1], point[1]/frame.shape[0]
        reading, _ = detector.detect_placement(features(canonical), canonical, cursor, 0)
        assert reading.text == expected
        if expected == "valid":
            trial.authorize_offensive_click({"slot": 1}, point, frame)
            assert trial.log["strategic_click_checks"][-1]["verified"]
