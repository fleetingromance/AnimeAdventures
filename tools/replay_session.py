"""Re-run the real perception pipeline against a local recording."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from src.gui import Pipeline
from src.images import ROOT
from src.recording import Replay, replay_ocr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    settings = json.loads((ROOT/"config/settings.json").read_text(encoding="utf-8"))
    pipeline = Pipeline(settings)
    session = Replay(args.directory)
    rows = []
    started = time.perf_counter()
    while (entry := session.step()) is not None:
        frame, original = entry
        result, minimap, _ = pipeline.process(frame, original["timestamp"], replay_ocr(original),
                                              cursor=original.get("cursor"))
        rows.append({"file": original["file"], "offset": original["offset"],
                     "state": result.state.name, "buttons": sorted(result.state.buttons),
                     "fields": result.fields, "overlays": [item.name for item in result.overlays],
                     "evidence": {item.name: item.evidence for item in result.overlays},
                     "ordered_minimap": bool(minimap and minimap.ordered)})
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "frames": len(rows),
        "elapsed_seconds": round(time.perf_counter()-started, 2),
        "states": Counter(row["state"] for row in rows),
        "overlays": Counter(item for row in rows for item in row["overlays"]),
        "wave": Counter(row["fields"].get("wave") for row in rows if row["state"] == "ACTIVE_MATCH"),
        "placement_validity": Counter(row["fields"]["placement_validity"] for row in rows
                                      if "placement_validity" in row["fields"]),
        "auto_upgrade": Counter(row["fields"]["auto_upgrade"] for row in rows
                                if "auto_upgrade" in row["fields"]),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
