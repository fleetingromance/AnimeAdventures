"""Check a saved camera against a second screenshot using only the saved holdouts."""
import argparse
import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from src.calibration import check_saved_camera
from src.gui import fit_image
from src.images import ROOT, read_image
from src.minimap import Minimap
from src.profiles import get_calibration, load_profile


class CameraCheck:
    def __init__(self, root, fit, frame, minimap, image_path):
        self.fit, self.frame, self.image_path = fit, frame, image_path
        self.targets = []
        self.holdouts = fit.pairs[fit.training_count:]
        root.title("Check camera repeatability")
        marked = minimap.image.copy()
        for i, (source, _) in enumerate(self.holdouts, 1):
            x, y = map(round, source)
            cv2.circle(marked, (x, y), 6, (255, 90, 255), 2)
            cv2.putText(marked, str(i), (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX,
                        .53, (255, 90, 255), 2, cv2.LINE_AA)
        self.map_img = fit_image(marked, (256, 256))
        self.frame_img = fit_image(frame, (max(360, min(1350, root.winfo_screenwidth()-315)),
                                          max(300, min(770, root.winfo_screenheight()-150))))
        row = ttk.Frame(root, padding=8)
        row.pack()
        ttk.Label(row, image=self.map_img).pack(side="left", anchor="n", padx=6)
        self.canvas = tk.Canvas(row, width=self.frame_img.width(), height=self.frame_img.height(),
                                highlightthickness=0)
        self.canvas.pack(side="left")
        self.canvas.create_image(0, 0, image=self.frame_img, anchor="nw")
        self.canvas.bind("<Button-1>", self.click)
        self.status = tk.StringVar()
        ttk.Label(root, textvariable=self.status, padding=8).pack(anchor="w")
        ttk.Button(root, text="Undo last point", command=self.undo).pack(anchor="w", padx=8, pady=(0, 8))
        self.render()

    def click(self, event):
        width, height = self.frame_img.width(), self.frame_img.height()
        if len(self.targets) < len(self.holdouts) and 0 <= event.x < width and 0 <= event.y < height:
            self.targets.append([event.x/width, event.y/height])
            self.render()

    def undo(self):
        if self.targets:
            self.targets.pop()
            self.render()

    def render(self):
        self.canvas.delete("marks")
        w, h = self.frame_img.width(), self.frame_img.height()
        for i, (u, v) in enumerate(self.targets, 1):
            x, y = u*w, v*h
            self.canvas.create_oval(x-5, y-5, x+5, y+5, outline="cyan", width=2, tags="marks")
            self.canvas.create_text(x+9, y-8, text=i, fill="cyan", tags="marks")
        if len(self.targets) < len(self.holdouts):
            self.status.set(f"Click ground landmark {len(self.targets)+1} in the right image.")
            return
        try:
            result = check_saved_camera(self.fit, self.targets, self.frame.shape[1::-1])
        except ValueError as error:
            self.status.set(str(error))
            return
        for u, v in self.fit.project([pair[0] for pair in self.holdouts]):
            x, y = u*w, v*h
            self.canvas.create_line(x-6, y, x+6, y, fill="yellow", width=2, tags="marks")
            self.canvas.create_line(x, y-6, x, y+6, fill="yellow", width=2, tags="marks")
        result["screenshot"] = str(self.image_path)
        target = ROOT/"diagnostics"/f"camera-check-{time.time_ns()}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2), encoding="utf-8")
        self.status.set(f"Held-out RMSE {result['rmse_px']:.1f} px · max {result['max_px']:.1f} px"
                        f" · saved {target.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--profile", type=Path, default=ROOT/"profiles/planet-greenie.json")
    parser.add_argument("--camera", default="match-a")
    args = parser.parse_args()
    try:
        fit = get_calibration(load_profile(args.profile), args.camera)
        frame = read_image(args.image)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if fit is None:
        parser.error(f"Profile has no camera named {args.camera}")
    frame = read_image(args.image)
    if not fit.compatible(frame.shape):
        parser.error("Capture match B at the same client resolution as match A")
    minimap = Minimap().analyze(frame)
    if minimap is None:
        parser.error("Capture match B with a visible minimap")
    root = tk.Tk()
    CameraCheck(root, fit, frame, minimap, args.image)
    root.mainloop()


if __name__ == "__main__":
    main()
