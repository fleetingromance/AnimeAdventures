"""Inspect a screenshot and export local visual evidence without Windows capture."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .images import ROOT, read_image, save_image
from .minimap import Minimap, draw_map
from .perception import Detector, OCR
from .planning import candidates
from .recording import sanitized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    frame = read_image(args.image)
    detector = Detector(1)
    words = OCR().read(frame) if args.ocr else {}
    result = detector.detect(frame, text=words)
    target = ROOT/"diagnostics"/f"inspect-{args.image.stem}-{time.time_ns()}"
    target.mkdir(parents=True)
    minimap = Minimap().analyze(frame)
    report = sanitized(result)
    if minimap is not None:
        settings = json.loads((ROOT/"config/settings.json").read_text(encoding="utf-8"))
        ranked = candidates(minimap.path, settings["candidate_radius_minimap_px"],
                            minimap.markers["units"], settings["candidate_weights"]) if minimap.ordered else []
        save_image(target/"minimap.png", minimap.image)
        save_image(target/"geometry.png", draw_map(minimap, ranked))
        for stage, mask in minimap.masks.items():
            save_image(target/f"{stage}.png", mask)
        report["map"] = {"box": minimap.box, **minimap.geometry()}
        report["candidates"] = [vars(value) for value in ranked]
        summary = f" · {len(minimap.path)} path points · {len(minimap.gaps)} gaps · {len(ranked)} candidates"
    else:
        summary = ""
    (target/"result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{result.state.name} ({result.state.confidence:.3f}){summary}\n{target}")


if __name__ == "__main__":
    main()
