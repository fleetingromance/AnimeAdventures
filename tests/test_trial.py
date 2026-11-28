from types import SimpleNamespace
import threading

import pytest

from src.trial import Plan, choose_preview, improve_framing, local_samples, verify_placement
from src.trial_input import Guard, TrialInput, TrialStopped
from src.capture import FocusUnavailable


def test_preview_moves_on_from_invalid_and_requires_second_valid():
    plan = Plan((100, 100), "registered-minimap", 40, [(100, 100), (112, 100), (100, 112)])
    responses = iter(("invalid", "valid", "unknown", "valid", "valid"))
    point, attempts = choose_preview(plan, lambda _: next(responses))
    assert point == (100, 112)
    assert len(attempts) == 5
    assert len(local_samples((100, 100), 12)) == 13


def test_verification_requires_independent_unit_cue():
    before = dict(currency=900, unit_markers=0, upgrade_visible=False)
    assert not verify_placement(before, dict(currency=650, unit_markers=1), 250)[0]
    assert verify_placement(before, dict(currency=650, upgrade_visible=True), 250)[0]


def test_camera_search_restores_a_worse_view_and_bounds_actions():
    states = iter((.45, .30, .45, .60))
    moves = []
    result = improve_framing(lambda: {"score": next(states)}, moves.append)
    assert moves == [42, -42, -42]
    assert result["score"] == .60


def test_unarmed_sender_and_latched_focus_stop():
    client = SimpleNamespace(hwnd=42)
    foreground = [client]
    windows = SimpleNamespace(foreground=lambda: foreground[0], unobscured=lambda _: True)
    guard = Guard(windows, client, stop=lambda: False)
    with pytest.raises(TrialStopped, match="arming"):
        TrialInput(guard)
    foreground[0] = object()
    with pytest.raises(TrialStopped, match="focus"):
        guard.check()
    foreground[0] = client
    with pytest.raises(TrialStopped, match="focus"):
        guard.check()


def test_monitor_latches_f8_while_work_is_in_progress():
    pressed = threading.Event()
    sampled = threading.Event()
    client = SimpleNamespace(hwnd=42)
    def stop():
        hit = pressed.is_set()
        if hit:
            sampled.set()
        return hit
    windows = SimpleNamespace(user=SimpleNamespace(GetForegroundWindow=lambda: 42))
    guard = Guard(windows, client, stop=stop)
    with guard.monitor():
        pressed.set()
        assert sampled.wait(.5)
    pressed.clear()
    with pytest.raises(TrialStopped, match="F8"):
        guard.check()


def test_transient_null_focus_pauses_dispatch_until_original_window_is_verified(monkeypatch):
    from src import trial_input

    client = SimpleNamespace(hwnd=42)
    foreground = [None]
    dispatches = []

    def verified_foreground():
        if foreground[0] is None:
            raise FocusUnavailable("No foreground window", None)
        return client

    def identity(hwnd):
        return {"hwnd": hwnd, "pid": 9 if hwnd else None, "title": "Roblox" if hwnd else None,
                "exists": bool(hwnd)}

    windows = SimpleNamespace(last_process=(42, 9), foreground=verified_foreground, unobscured=lambda _: True,
                              window_pid=lambda _: 9, window_identity=identity,
                              user=SimpleNamespace(GetForegroundWindow=lambda: foreground[0]))
    guard = Guard(windows, client, stop=lambda: False)
    sender = object.__new__(TrialInput)
    sender.guard = guard
    sender.send_input = lambda count, *_: dispatches.append(foreground[0]) or count

    def restore(_):
        assert not dispatches
        assert guard.focus_events[-1]["status"] == "null-foreground"
        foreground[0] = 42

    monkeypatch.setattr(trial_input.time, "sleep", restore)
    sender.send([trial_input.mouse(0x0800, data=120)])
    assert dispatches == [42]
    paused, resumed = guard.focus_events
    assert paused["expected"]["hwnd"] == 42 and paused["foreground"]["pid"] is None
    assert resumed["foreground"] == {"hwnd": 42, "pid": 9, "title": "Roblox", "exists": True}


def test_stale_roblox_handle_is_logged_and_never_rebound():
    client = SimpleNamespace(hwnd=42)
    replacement = SimpleNamespace(hwnd=43)
    windows = SimpleNamespace(last_process=(42, 9), foreground=lambda: replacement, unobscured=lambda _: True,
                              window_identity=lambda hwnd: {"hwnd": hwnd, "pid": 9 if hwnd == 43 else None,
                                                            "title": "Roblox" if hwnd == 43 else None,
                                                            "exists": hwnd == 43})
    guard = Guard(windows, client, stop=lambda: False)
    guard.focus_grace_seconds = 0
    with pytest.raises(TrialStopped, match="focus"):
        guard.check()
    assert guard.client is client
    assert guard.focus_events[0]["status"] == "expected-handle-stale-or-unverified"
    assert guard.focus_events[-1]["phase"] == "terminated"
    assert guard.dispatch(lambda: pytest.fail("Released over a replacement window"), release=True) == 0


def test_camera_rejection_does_not_approve_unknown_preview():
    plan = Plan((1,1), "screen-road-bend", 30, [(1,1), (2,2)])
    assert choose_preview(plan, lambda _: "unknown")[0] is None


def test_hotbar_selection_is_distinct_and_ground_click_cannot_repeat():
    sender = object.__new__(TrialInput)
    sender.selected = sender.clicked = False
    sender.guard = SimpleNamespace(client=SimpleNamespace(width=1920, height=1080), wait=lambda _: None)
    sender.move = lambda _: None
    clicked = []
    sender._click_here = clicked.append
    with pytest.raises(TrialStopped):
        sender.place_once((800, 600))
    sender.slot_one()
    sender.place_once((800, 600))
    assert clicked == [(664, 986), (800, 600)]
    with pytest.raises(TrialStopped):
        sender.place_once((801, 600))


def test_cursor_move_uses_virtual_desktop_coordinates():
    sender = object.__new__(TrialInput)
    desktop = {"left": -1920, "top": 0, "width": 3840, "height": 1080}
    sender.guard = SimpleNamespace(client=SimpleNamespace(x=0, y=0, width=1920, height=1080),
                                   windows=SimpleNamespace(virtual_monitor=lambda: desktop))
    moves = []
    sender.send = moves.extend
    sender.move((664, 986))
    absolute = moves[0].data.mouse
    assert absolute.flags == 0xc001
    assert absolute.x == round(2584*65535/3839)
    assert absolute.y == round(986*65535/1079)


def test_stage17_corrects_only_when_measured_pulse_predicts_progress():
    from tools.stage17 import CANONICAL, next_movement

    pulses = {"W": (0, -2), "S": (0, 2), "A": (-2, 0), "D": (2, 0)}
    assert next_movement(CANONICAL+[5, 0], pulses) == "A"
    assert next_movement(CANONICAL+[0, -5], pulses) == "S"
    assert next_movement(CANONICAL, pulses) is None


def test_stage17_applies_clearance_to_native_restriction_overlay():
    import numpy as np

    from tools.stage17 import native_restrictions

    frame = np.zeros((1080, 1920, 3), np.uint8)
    assert native_restrictions(frame) is None
    frame[400:530, 610:820] = (40, 0, 245)
    blocked = native_restrictions(frame)
    assert blocked[455, 600]   # Ground just outside the red edge needs clearance.
    assert blocked[455, 675]
    assert not blocked[455, 540]


@pytest.mark.parametrize(("preview", "expected"), [
    ("unknown", ["key"]), (None, ["key", "cancel", "hotbar"]),
])
def test_stage17_slot_key_requires_preview_before_accepting_selection(preview, expected):
    import numpy as np

    from tools.stage17 import DeploymentTrial

    trial = object.__new__(DeploymentTrial)
    frame = np.zeros((540, 960, 3), np.uint8)
    trial.log = {"captures": [{"image": "clean.png"}]}
    trial.guard = SimpleNamespace(wait=lambda _: None)
    trial.pixels = lambda p: tuple(round(v*size) for v, size in zip(p, (960, 540)))
    trial.active = lambda *_, **__: (frame, SimpleNamespace(overlays=[]), {"error_px": 0})
    trial.read_text = lambda *_: {"hotbar": "Shinobi 350"}
    trial.move = lambda *_: None
    sends = []
    trial.key_press = lambda _, key, duration, scan: sends.append(("key", key, scan))
    trial.cancel = lambda: sends.append(("cancel",))
    trial.click = lambda *_: sends.append(("hotbar",))
    trial.collect_preview = lambda *_, **__: (preview, [preview])
    trial.select_unit({"slot": 2, "unit": "Shinobi", "placement_cost": 350},
                      "shinobi", preserve_baseline=True)
    assert sends[0] == ("key", ord("2"), 0x03)
    assert [call[0] for call in sends] == expected


@pytest.mark.parametrize(("seconds", "ready_state", "expected"), [
    (18, "PRE_MATCH_START", ["reset", "normalize", "plan", "vote", "verify-active"]),
    (18, "UNKNOWN", ["reset", "normalize", "plan", "verify-active"]),
    (3, "ACTIVE_MATCH", ["verify-active", "normalize", "plan"]),
])
def test_stage17_initialization_precedes_vote_when_time_permits(monkeypatch, seconds, ready_state, expected):
    import numpy as np

    from tools import stage17

    trial = object.__new__(stage17.DeploymentTrial)
    trial.log = {}
    frame = np.zeros((540, 960, 3), np.uint8)
    vote = SimpleNamespace(state=SimpleNamespace(name="PRE_MATCH_START"), overlays=[])
    ready = SimpleNamespace(state=SimpleNamespace(name=ready_state), overlays=[])
    trial.active = lambda *_, **__: (frame, vote, {})
    trial.frame = lambda label, *_, **__: (frame, ready if label == "initialization-ready" else vote, {})
    trial.read_text = lambda *_: {"vote": f"Starts in: {seconds}", "hotbar": "Joan 250"}
    trial.verify_slot = lambda _: None
    operations = []
    trial.check_match = lambda **_: operations.append("verify-active")
    trial.reset_camera = lambda *_, **__: operations.append("reset")
    trial.vote_yes = lambda _: operations.append("vote")

    def normalize(*_, **__):
        operations.append("normalize")
        trial.log["normalization"] = {"after_displacement_map_px": 0}
        return frame

    trial.normalize = normalize
    route = SimpleNamespace(corners=[])
    fit = SimpleNamespace(project=lambda _: np.empty((0, 2)), viewport=(960, 540))
    monkeypatch.setattr(stage17, "Minimap", lambda: SimpleNamespace(analyze=lambda _: route))
    monkeypatch.setattr(stage17, "matching_route", lambda *_: True)
    monkeypatch.setattr(stage17, "register_ground", lambda *_: operations.append("calibrate"))
    monkeypatch.setattr(stage17, "select_ground_registration",
                        lambda *_: SimpleNamespace(accepted=False, reason="test"))
    monkeypatch.setattr(stage17, "plans_for_unit",
                        lambda *_: operations.append("plan") or [SimpleNamespace(corrections=[(400, 300)])])
    trial.initialize(frame, frame, fit, route, {"loadout": [{}]}, True, "keys")
    assert operations == expected


def test_restricted_road_fallback_searches_open_floor_beyond_bend_offsets(monkeypatch):
    import numpy as np
    from src import trial

    road = np.zeros((1080, 1920), np.uint8)
    road[495:505, 230:750] = 255
    floor = np.zeros_like(road)
    floor[550:585, 400:555] = 255
    monkeypatch.setattr(trial, "direct_bends", lambda _: [(250, 500)])
    assert trial.direct_plan(road, floor) is None
    plan = trial.direct_plan(road, floor, restricted=True)
    assert plan is not None
    assert all(floor[y, x] for x, y in plan.corrections)


def test_stage17_upgrades_completed_units_before_retrying_deferred_ghoul():
    from tools import stage17

    attempt = object.__new__(stage17.DeploymentTrial)
    attempt.log = {}
    units = stage17.settings()["loadout"]
    events = []

    def deploy_unit(unit, *args):
        occupied, reports = args[6:8]
        slot = unit["slot"]
        events.append(f"deploy-{slot}")
        row = {"slot": slot, "wave": 1}
        reports.append(row)
        if slot == 3 and events.count("deploy-3") == 1:
            raise stage17.UnitDeferred("candidate-exhaustion")
        row.update(deployment_state="complete", placement={"verified": True})
        occupied.append((slot, 10))
        attempt.log["completed_slots"].append(slot)

    def upgrades(_, reports, **__):
        for row in reports:
            if row.get("placement", {}).get("verified") and not row.get("auto_attempted"):
                events.append(f"upgrade-{row['slot']}")
                row["auto_attempted"] = True

    attempt.deploy_unit = deploy_unit
    attempt.enable_batch_upgrades = upgrades
    attempt.cancel = lambda: None
    attempt.wait_for_retry_wave = lambda wave: wave == 1
    attempt.deploy(None, None, None, None, units, None, [], 18)
    assert events == ["deploy-1", "deploy-2", "deploy-3", "upgrade-1", "upgrade-2", "deploy-3", "upgrade-3"]
    assert attempt.log["occupied_points"] == [(1, 10), (2, 10), (3, 10)]


def test_start_transition_polls_without_reinitializing(monkeypatch):
    from tools.stage17 import DeploymentTrial, Validation

    attempt = object.__new__(DeploymentTrial)
    attempt.starting_transition = True
    attempt.log = {"pre_round": {}}
    waits = []
    attempt.guard = SimpleNamespace(wait=waits.append)
    states = iter(["UNKNOWN", "MATCH_LOADING", "ACTIVE_MATCH"])
    monkeypatch.setattr(Validation, "frame",
                        lambda *_, **__: (None, SimpleNamespace(state=SimpleNamespace(name=next(states))), None))
    assert attempt.frame("initialization-ready")[1].state.name == "ACTIVE_MATCH"
    assert waits == [.12, .12]

