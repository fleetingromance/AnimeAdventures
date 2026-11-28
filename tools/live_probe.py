from collections import Counter
from datetime import datetime
from pathlib import Path
import json
import time

from src.capture import Capture, Unavailable
from src.perception import Detector
from src.recording import redact
from src.images import ROOT, save_image
from src.minimap import Minimap

capture = Capture()
detector = Detector()
minimap = Minimap()
directory = ROOT/"diagnostics"/("live-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
counts = Counter()
examples = {}
start = time.perf_counter()
attempt = 0
try:
    while time.perf_counter()-start < 12:
        next_frame = time.perf_counter()+.095
        attempt += 1
        try:
            frame, client = capture.grab()
            found = detector.detect(frame)
            name = found.state.name
            counts[name] += 1
            if name not in examples:
                example = {"confidence": round(found.state.confidence, 3),
                           "overlay": [item.name for item in found.overlays],
                           "width": client.width, "height": client.height, "dpi": client.dpi}
                if name in {"PRE_MATCH_START", "ACTIVE_MATCH"}:
                    map_ = minimap.analyze(frame)
                    example["map_ordered"] = bool(map_ is not None and map_.ordered)
                examples[name] = example
                save_image(directory/f"{name}.png", redact(frame, found.overlays))
        except (Unavailable, OSError) as error:
            counts[str(error)] += 1
        time.sleep(max(0., next_frame-time.perf_counter()))
finally:
    capture.close()
elapsed = time.perf_counter()-start
result = {"attempts": attempt, "seconds": round(elapsed, 2), "counts": counts, "examples": examples}
directory.mkdir(parents=True, exist_ok=True)
(directory/"report.json").write_text(json.dumps(result, indent=2))
print(directory)
print(json.dumps(result))

