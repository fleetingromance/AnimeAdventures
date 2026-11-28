import numpy as np
import pytest

from src.capture import Client
from src.perception import Detection, Detector, Result
from src.recording import Recorder, Replay, compare


def test_replay_redaction_chat_withholding_and_differences(tmp_path):
    recorder = Recorder(tmp_path)
    client = Client(6, 0, 0, 320, 240, 96)
    frame = np.full((240, 320, 3), 190, np.uint8)
    hidden = Result(Detection("LOBBY", 1., 1.), [Detection("CHAT_OPEN", 1., 1.)])
    recorder.frame(frame, client, hidden)
    result = Result(Detection("LOBBY", 1., 1.), [], ocr={"dialog": "private", "currency": "0"})
    recorder.frame(frame, client, result, (.5, .5))
    recorder.frame(frame, client, result)
    recorder.close()
    replay = Replay(tmp_path)
    saved, row = replay.step()
    assert len(replay.frames) == 2
    assert saved[24, 24].max() <= 5
    assert saved[200, 200].min() >= 180
    assert row["result"]["ocr"] == {"currency": "0"}
    assert row["cursor"] == [.5, .5]
    assert replay.delay_ms(4) >= 1
    with pytest.raises(ValueError):
        replay.delay_ms(0)
    assert compare(tmp_path, Detector())["changed"][0]["now"][0] == "UNKNOWN"
