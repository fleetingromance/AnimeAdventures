"""Windows desktop diagnostics, offline replay and manual point calibration."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from queue import Empty, Queue
from threading import Event, Thread
import time
import tkinter as tk
from tkinter import filedialog, ttk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

from .calibration import calibrate, diagnostics
from .capture import Capture, Unavailable, stop_pressed
from .images import ROOT, crop, pixels, read_image, save_image
from .minimap import Minimap, draw_map
from .perception import Detector, OCR, OCR_REGIONS
from .planning import candidates
from .profiles import get_calibration, load_profile, save_profile
from .recording import Recorder, Replay, redact, replay_ocr


@dataclass
class Snapshot:
    frame: np.ndarray
    result: object
    minimap: object
    ranked: list
    captured: float
    latency_ms: float = 0
    fps: float = 0
    client: object = None
    cursor: object = None


class Pipeline:
    def __init__(self, settings, confirm_frames=2):
        self.settings = settings
        self.detector = Detector(confirm_frames)
        self.minimap = Minimap()
        self.map = None
        self.ranked = []
        self.last_map = -float("inf")
        self.map_geometry = None
        self.last_match_phase = None

    def process(self, frame, timestamp, text=None, force_map=False, cursor=None):
        result = self.detector.detect(frame, timestamp=timestamp, text=text, cursor=cursor)
        state = result.state.name
        match = state in {"PRE_MATCH_START", "ACTIVE_MATCH", "VICTORY", "ITEM_REWARD"}
        if (state in {"LOBBY", "STAGE_SELECTION", "MATCH_CONFIRMATION", "WORLD_SKIP_CONFIRMATION", "DISCONNECTED"}
                or (state == "PRE_MATCH_START" and self.last_match_phase not in {None, state})):
            self.map_geometry = None
            self.last_match_phase = None
            self.last_map = -float("inf")
        if match:
            self.last_match_phase = state
        if match and (force_map or timestamp-self.last_map >= self.settings["minimap_interval_seconds"]):
            self.last_map = timestamp
            if state == "PRE_MATCH_START" and self.map_geometry is None:
                self.map = self.minimap.analyze(frame)
                if self.map is not None and self.map.ordered:
                    self.map_geometry = self.map
            else:
                self.map = self.minimap.observe(frame, self.map_geometry)
            self.ranked = (candidates(self.map.path, self.settings["candidate_radius_minimap_px"],
                                      self.map.markers["units"], self.settings["candidate_weights"])
                           if self.map is not None and self.map.ordered else [])
        elif not match:
            self.map, self.ranked = None, []
            self.last_map = -float("inf")
        return result, self.map, self.ranked


class Live:
    def __init__(self, settings):
        self.settings = settings
        self.stop = Event()
        self.events = Queue(maxsize=1)
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def publish(self, item):
        try:
            self.events.get_nowait()
        except Empty:
            pass
        self.events.put_nowait(item)

    def run(self):
        capture = None
        future = None
        last_read = -float("inf")
        ocr = None
        text = {}
        ocr_frame = text_frame = None
        previous_state = None
        layout = None
        ocr_state = None
        fps = 0.
        previous_frame = None
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            capture = Capture()
            pipeline = Pipeline(self.settings)
            def read_text(frame, state):
                nonlocal ocr
                if ocr is None:
                    ocr = OCR()
                keys = {"hud", "enemies", "currency", "auto_status", "hotbar"} if state == "ACTIVE_MATCH" else {
                    "hud", "enemies", "currency", "hotbar"} if state == "PRE_MATCH_START" else {
                    "hud", "dialog", "hotbar"}
                return ocr.read(frame, {key: OCR_REGIONS[key] for key in keys})
            while not self.stop.is_set():
                start = time.monotonic()
                if stop_pressed():
                    self.stop.set()
                    self.publish(("stop", "Emergency stop (F8)"))
                    return
                try:
                    frame, client = capture.grab()
                    current_layout = (client.hwnd, frame.shape)
                    if current_layout != layout:
                        layout, text, ocr_state = current_layout, {}, None
                        text_frame = None
                    if future is not None and future.done():
                        try:
                            if ocr_state is not None and ocr_state == previous_state and start-last_read <= 6:
                                text, text_frame = future.result(), ocr_frame
                        finally:
                            future = None
                    stamp = time.time()
                    cursor = capture.windows.cursor(client)
                    current_text = text.copy()
                    for key in ("currency", "hud", "auto_status"):
                        if key in current_text and text_frame is not None:
                            delta = cv2.absdiff(crop(frame, OCR_REGIONS[key]), crop(text_frame, OCR_REGIONS[key]))
                            if delta.mean() > 2.5:
                                current_text.pop(key)
                    result, minimap, ranked = pipeline.process(frame, stamp, current_text, cursor=cursor)
                    state = result.state.name
                    if (state != previous_state and result.state.evidence
                            and "provisional OCR" not in result.state.evidence[0]):
                        text = {}
                    previous_state = state
                    if future is None and start-last_read >= self.settings["ocr_interval_seconds"]:
                        last_read = start
                        ocr_state = state
                        ocr_frame = frame
                        future = pool.submit(read_text, frame, state)
                    if previous_frame:
                        instantaneous = 1 / max(.001, start-previous_frame)
                        fps = instantaneous if not fps else .8*fps + .2*instantaneous
                    previous_frame = start
                    self.publish(("frame", Snapshot(frame, result, minimap, ranked, start,
                                                    (time.monotonic()-start)*1000, fps,
                                                    client, cursor)))
                except (Unavailable, OSError) as error:
                    text, previous_state, layout, ocr_state = {}, None, None, None
                    pipeline.detector.reset()
                    previous_frame, fps = None, 0.
                    self.publish(("waiting", str(error)))
                self.stop.wait(max(0, 1/self.settings["target_fps"] - (time.monotonic()-start)))
        except Exception as error:
            self.publish(("error", f"{type(error).__name__}: {error}"))
        finally:
            if capture:
                capture.close()
            pool.shutdown(wait=False, cancel_futures=True)


def fit_image(frame, max_size):
    w, h = max_size
    scale = min(w/frame.shape[1], h/frame.shape[0], 1)
    size = (max(1, round(frame.shape[1]*scale)), max(1, round(frame.shape[0]*scale)))
    preview = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)))


class CalibrationDialog(tk.Toplevel):
    def __init__(self, parent, frame, minimap, callback):
        super().__init__(parent)
        self.title("Camera calibration")
        self.frame, self.minimap, self.callback = frame, minimap, callback
        self.pairs, self.pending, self.fit = [], None, None
        self.camera = tk.StringVar(value="Planet Greenie overhead")
        self.model = tk.StringVar(value="homography")
        self.holdouts = tk.StringVar(value="2")
        self.status = tk.StringVar(value="Click a landmark on the minimap, then its ground point in the frame.")
        controls = ttk.Frame(self)
        controls.pack(fill="x", padx=10, pady=8)
        for label, widget in (
            ("Camera label", ttk.Entry(controls, textvariable=self.camera, width=25)),
            ("Model", ttk.Combobox(controls, textvariable=self.model, values=["affine","homography"],
                                  state="readonly", width=13)),
            ("Held-out pairs at end", ttk.Entry(controls, textvariable=self.holdouts, width=4)),
        ):
            ttk.Label(controls, text=label).pack(side="left", padx=4)
            widget.pack(side="left", padx=4)
        for name, command in (("Undo", self.undo), ("Fit", self.solve),
                              ("Use calibration", self.accept)):
            ttk.Button(controls, text=name, command=command).pack(side="left", padx=3)
        images = ttk.Frame(self)
        images.pack(padx=10, pady=6)
        self.images = [fit_image(minimap.image, (256, 256)),
                       fit_image(frame, (min(1000, self.winfo_screenwidth()-320), 610))]
        self.canvases = []
        for index, image in enumerate(self.images):
            canvas = tk.Canvas(images, width=image.width(), height=image.height(), highlightthickness=0)
            canvas.pack(side="left", anchor="n", padx=4)
            canvas.create_image(0, 0, image=image, anchor="nw")
            canvas.bind("<Button-1>", lambda event, idx=index: self.click(idx, event))
            self.canvases.append(canvas)
        ttk.Label(self, textvariable=self.status, padding=8).pack(fill="x")
        self.transient(parent)
        self.grab_set()

    def click(self, index, event):
        image = self.images[index]
        if not (0 <= event.x < image.width() and 0 <= event.y < image.height()):
            return
        self.fit = None
        pos = (event.x/image.width(), event.y/image.height())
        if index == 0:
            self.pending = tuple(p*255 for p in pos)
            self.status.set("Click the corresponding ground point in the right image.")
        elif self.pending is not None:
            self.pairs.append((self.pending, pos))
            self.pending = None
            self.status.set(f"{len(self.pairs)} pair(s) saved. Click another minimap landmark.")
        self.redraw()

    def redraw(self):
        for canvas in self.canvases:
            canvas.delete("marks")
        for idx, (source, target) in enumerate(self.pairs, 1):
            for pane, point in enumerate((np.asarray(source)/255., target)):
                canvas, image = self.canvases[pane], self.images[pane]
                x, y = point[0]*image.width(), point[1]*image.height()
                canvas.create_oval(x-4, y-4, x+4, y+4, outline="cyan", tags="marks")
                canvas.create_text(x+8, y-8, text=idx, fill="cyan", tags="marks")
        if self.pending is not None:
            p, q = self.pending
            self.canvases[0].create_oval(p-4, q-4, p+4, q+4, outline="yellow", tags="marks")
        if self.fit is not None:
            canvas, image = self.canvases[1], self.images[1]
            for point in self.fit.project([pair[0] for pair in self.pairs]):
                x, y = point[0]*image.width(), point[1]*image.height()
                canvas.create_line(x-5, y, x+5, y, fill="yellow", tags="marks")
                canvas.create_line(x, y-5, x, y+5, fill="yellow", tags="marks")

    def undo(self):
        if self.pending is not None:
            self.pending = None
        elif self.pairs:
            self.pairs.pop()
        self.fit = None
        self.status.set(f"{len(self.pairs)} pair(s). Click a minimap landmark.")
        self.redraw()

    def solve(self):
        self.fit = None
        try:
            count = len(self.pairs)-int(self.holdouts.get())
            self.fit = calibrate(self.pairs, count, self.frame.shape[1::-1],
                                 self.model.get(), self.camera.get())
            fit = self.fit
            self.status.set(f"Train RMSE {fit.train_rmse_px:.1f} px · held-out RMSE "
                            f"{fit.holdout_rmse_px:.1f} px · held-out max {fit.holdout_max_px:.1f} px")
        except ValueError as error:
            self.status.set(str(error))
        self.redraw()

    def accept(self):
        self.solve()
        if self.fit is not None:
            self.callback(self.fit)
            self.destroy()


def annotate(snapshot, fit=None):
    frame = snapshot.frame.copy()
    for item in [snapshot.result.state, *snapshot.result.overlays]:
        for detection in [vars(item), *item.buttons.values()]:
            if detection["bbox"]:
                x, y, right, bottom = pixels(detection["bbox"], frame.shape)
                label = f'{detection["name"]} {detection["confidence"]:.2f}'
                cv2.rectangle(frame, (x, y), (right, bottom), (45, 230, 165), 2)
                cv2.putText(frame, label, (x, max(18, y-5)), cv2.FONT_HERSHEY_SIMPLEX,
                            .54, (45, 230, 165), 1, cv2.LINE_AA)
    if fit is not None and fit.compatible(frame.shape):
        points = fit.project([item.position for item in snapshot.ranked[:12]])
        for i, (x, y) in enumerate(points, 1):
            if 0 <= x < 1 and 0 <= y < 1:
                point = (round(x*frame.shape[1]), round(y*frame.shape[0]))
                cv2.circle(frame, point, 7, (255, 80, 255), 2)
                cv2.putText(frame, str(i), point, cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (255, 80, 255), 1, cv2.LINE_AA)
    return frame


class App:
    def __init__(self, root):
        self.root = root
        self.settings = json.loads((ROOT/"config/settings.json").read_text(encoding="utf-8"))
        self.root.title("Anime Adventures Diagnostics")
        self.root.geometry("1320x805")
        self.live = self.snapshot = self.recorder = self.replay = self.replay_timer = None
        self.offline_pipeline = self.fit = self.profile = self.profile_path = None
        self.calibration_source = None
        self.next_record = self.next_evidence = 0.
        self.messages = deque(maxlen=6)
        self.visualize = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Paused. Start perception or open a replay.")
        self.chapter = tk.StringVar()
        self.camera = tk.StringVar()
        self.speed = tk.StringVar(value="1")
        self.details = tk.StringVar()
        self.map_status = tk.StringVar()
        self.log = tk.StringVar()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.bind("<F8>", lambda _: self.emergency())
        self.build()
        self.root.after(50, self.tick)

    def build(self):
        bar = ttk.Frame(self.root, padding=8)
        bar.pack(fill="x")
        for name, command in (
            ("Start perception", self.start), ("Pause", self.pause),
            ("Diagnostic screenshot", self.save_diagnostic), ("Start recording", self.record),
            ("Stop recording", self.stop_record), ("Load replay", self.load_replay),
            ("Calibrate camera", self.begin_calibration), ("Emergency stop (F8)", self.emergency),
        ):
            ttk.Button(bar, text=name, command=command).pack(side="left", padx=2)
        second = ttk.Frame(self.root, padding=(8, 0, 8, 6))
        second.pack(fill="x")
        ttk.Label(second, text="Chapter").pack(side="left")
        ttk.Entry(second, width=17, textvariable=self.chapter).pack(side="left", padx=4)
        ttk.Label(second, text="Camera").pack(side="left")
        ttk.Entry(second, width=16, textvariable=self.camera).pack(side="left", padx=4)
        for name, command in (("Save profile", self.write_profile), ("Load profile", self.read_profile),
                              ("Replay", self.start_play), ("Step", self.step_once)):
            ttk.Button(second, text=name, command=command).pack(side="left", padx=2)
        ttk.Combobox(second, state="readonly", values=("1", "2", "4"), width=4,
                     textvariable=self.speed).pack(side="left", padx=4)
        ttk.Checkbutton(second, text="Annotations", variable=self.visualize,
                        command=self.render).pack(side="left", padx=4)
        ttk.Label(second, text="Gameplay inputs disabled").pack(side="right")
        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(expand=True, fill="both", padx=10)
        main, side = ttk.Frame(body), ttk.Frame(body)
        body.add(main, weight=5)
        body.add(side, weight=2)
        self.frame_label = ttk.Label(main, anchor="center")
        self.frame_label.pack(expand=True, fill="both")
        ttk.Label(side, textvariable=self.details, justify="left", wraplength=365).pack(
            anchor="w", padx=6)
        self.map_label = ttk.Label(side)
        self.map_label.pack(anchor="w", padx=6, pady=4)
        ttk.Label(side, textvariable=self.map_status, wraplength=370, justify="left").pack(
            anchor="w", padx=6)
        ttk.Label(self.root, textvariable=self.status, padding=7).pack(anchor="w")
        ttk.Label(self.root, textvariable=self.log, padding=(7, 0, 7, 5), wraplength=1200).pack(anchor="w")

    def message(self, message):
        self.status.set(message)
        if not self.messages or self.messages[-1] != message:
            self.messages.append(message)
            self.log.set("   ·   ".join(self.messages))

    def start(self):
        if self.live is not None:
            return
        self.pause()
        self.replay = None
        self.live = Live(self.settings)
        self.message("Return focus to Roblox. Keep this diagnostics window beside the client.")

    def pause(self):
        if self.live is not None:
            self.live.stop.set()
            self.live = None
        if self.replay_timer is not None:
            self.root.after_cancel(self.replay_timer)
            self.replay_timer = None
        self.message("Paused")

    def emergency(self):
        self.pause()
        self.stop_record()
        self.message("Emergency stop. Perception and recording stopped.")

    def close(self):
        self.emergency()
        self.root.destroy()

    def tick(self):
        if self.live is not None:
            try:
                kind, data = self.live.events.get_nowait()
            except Empty:
                pass
            else:
                if kind == "frame":
                    self.status.set("Live Roblox client")
                    self.snapshot = data
                    self.render()
                    self.record_frame(data)
                elif kind == "stop":
                    self.emergency()
                else:
                    if self.status.get() != data and self.recorder is not None:
                        self.recorder.event("capture unavailable", data)
                    self.message(data)
                    if kind == "error":
                        self.live = None
        self.root.after(50, self.tick)

    def record(self):
        if self.live is None:
            self.message("Start live perception before recording.")
            return
        if self.recorder is None:
            try:
                self.recorder = Recorder()
            except OSError as error:
                self.message(str(error))
                return
            self.next_record = time.monotonic()
            self.message(f"Recording {self.recorder.directory.name}. Standard chat is withheld or masked.")

    def record_frame(self, snapshot):
        if self.recorder is None or snapshot.captured < self.next_record:
            return
        self.next_record = snapshot.captured + .2
        try:
            self.recorder.frame(snapshot.frame, snapshot.client, snapshot.result, snapshot.cursor,
                                diagnostics(self.fit))
            state = snapshot.result.state
            if (state.name == "UNKNOWN" or state.confidence < .72) and snapshot.captured >= self.next_evidence:
                self.recorder.event("ambiguous perception", state.name)
                self.next_evidence = snapshot.captured + 3
        except (OSError, ValueError) as error:
            self.stop_record()
            self.message(f"Recording stopped: {error}")

    def stop_record(self):
        if self.recorder is not None:
            self.recorder.close()
            self.recorder = None
            self.message("Recording stopped and saved.")

    def load_replay(self):
        path = filedialog.askdirectory(initialdir=ROOT/"recordings", parent=self.root)
        if not path:
            return
        self.pause()
        self.stop_record()
        try:
            self.replay = Replay(path)
            self.offline_pipeline = Pipeline(self.settings)
            self.message(f"Replay ready, {len(self.replay.frames)} frames")
            self.step()
        except (OSError, ValueError, KeyError) as error:
            self.replay = None
            self.message(f"Could not load replay: {error}")

    def step(self):
        if self.replay is None:
            return False
        try:
            item = self.replay.step()
            if item is None:
                self.message("End of replay")
                return False
            frame, row = item
            self.show_offline(frame, row["timestamp"], replay_ocr(row), row.get("cursor"))
            self.status.set(f"Replay frame {self.replay.index}/{len(self.replay.frames)}")
            return True
        except (OSError, ValueError, KeyError) as error:
            self.message(f"Replay stopped: {error}")
            return False

    def start_play(self):
        if self.replay_timer is None:
            self.play()

    def step_once(self):
        if self.replay_timer is not None:
            self.root.after_cancel(self.replay_timer)
            self.replay_timer = None
        self.step()

    def play(self):
        self.replay_timer = None
        if self.step() and self.replay.index < len(self.replay.frames):
            elapsed = round(1000*(time.monotonic()-began))
            delay = max(1, self.replay.delay_ms(float(self.speed.get()))-elapsed)
            self.replay_timer = self.root.after(delay, self.play)

    def show_offline(self, frame, timestamp=None, text=None, cursor=None):
        if self.offline_pipeline is None:
            self.offline_pipeline = Pipeline(self.settings, confirm_frames=1)
        result, minimap, ranked = self.offline_pipeline.process(
            frame, time.time() if timestamp is None else timestamp, text, force_map=True, cursor=cursor)
        self.snapshot = Snapshot(frame, result, minimap, ranked, time.monotonic())
        self.render()

    def save_diagnostic(self):
        snap = self.snapshot
        if snap is None:
            self.message("Capture or load a frame before saving diagnostics.")
            return
        folder = ROOT/"diagnostics"/f"evidence-{time.time_ns()}"
        try:
            save_image(folder/"frame.png", redact(snap.frame, snap.result.overlays))
            if snap.minimap is not None:
                save_image(folder/"map.png", draw_map(snap.minimap, snap.ranked))
                for name, mask in snap.minimap.masks.items():
                    save_image(folder/f"{name}.png", mask)
            from .recording import sanitized
            (folder/"result.json").write_text(json.dumps(sanitized(snap.result), indent=2), encoding="utf-8")
            self.message(f"Diagnostics saved in {folder.name}")
        except (OSError, ValueError) as error:
            self.message(f"Diagnostic save failed: {error}")

    def begin_calibration(self):
        snap = self.snapshot
        if snap is None or snap.minimap is None:
            self.message("A frame with a detected minimap is required.")
            return
        self.pause()
        self.stop_record()
        CalibrationDialog(self.root, snap.frame, snap.minimap,
                          lambda fit: self.accept_fit(fit, snap))

    def accept_fit(self, fit, snapshot):
        self.fit = fit
        self.calibration_source = snapshot
        self.camera.set(fit.camera)
        self.message("Experimental fit available for this captured frame")
        self.render()

    def write_profile(self):
        chapter = self.chapter.get().strip()
        if not chapter:
            self.message("Enter the chapter name to save the profile.")
            return
        slug = "".join(c.lower() if c.isalnum() else "-" for c in chapter).strip("-")
        if not slug:
            self.message("Chapter name must contain a letter or number.")
            return
        path = (self.profile_path if self.profile and self.profile["chapter"] == chapter
                else ROOT/"profiles"/f"{slug}.json")
        snap = self.snapshot
        try:
            old = load_profile(path) if path.exists() else None
            fit = self.fit if (snap is self.calibration_source
                               and self.fit is not None and self.fit.camera == self.camera.get()) else None
            self.profile = save_profile(path, chapter, snap.minimap if snap else None,
                                        snap.ranked if snap else [], fit, old)
            self.profile_path = path
            self.message(f"Saved {path.name}")
        except (OSError, ValueError, KeyError) as error:
            self.message(f"Profile save failed: {error}")

    def read_profile(self):
        path = filedialog.askopenfilename(initialdir=ROOT/"profiles", parent=self.root,
                                         filetypes=[("Chapter profile", "*.json")])
        if not path:
            return
        try:
            profile = load_profile(path)
            camera = self.camera.get() or next(iter(profile["calibrations"]), "")
            self.fit = get_calibration(profile, camera)
            self.calibration_source = None
            self.camera.set(camera)
            self.chapter.set(profile["chapter"])
            self.profile, self.profile_path = profile, Path(path)
            self.message(f"Loaded {profile['chapter']}. Verify the camera and calibrate the current frame.")
            self.render()
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.message(f"Profile load failed: {error}")

    def render(self):
        snap = self.snapshot
        if snap is None:
            return
        state = snap.result.state
        names = ", ".join(f"{d.name} {d.confidence:.2f}" for d in snap.result.overlays) or "None"
        fields = snap.result.fields
        if fields.get("chapter") and not self.chapter.get():
            self.chapter.set(fields["chapter"])
        loadout = ", ".join(f'{u["unit"]} ≤{u["placement_limit"]}' for u in self.settings["loadout"])
        observed = ", ".join(fields.get("observed_units", ())) or "—"
        self.details.set(f"{state.name} ({state.confidence:.2f})\nOverlays: {names}\n"
                         f"{snap.fps:.1f} FPS  ·  {snap.latency_ms:.0f} ms\n"
                         f"Chapter {fields.get('chapter', '—')} · Act {fields.get('act', '—')} · "
                         f"Wave {fields.get('wave', '—')}\nCurrency {fields.get('currency', '—')} · "
                         f"Enemies {fields.get('enemies', '—')}\nHealth {fields.get('base_health', '—')} · "
                         f"Auto {fields.get('auto_upgrade', '—')} · Preview {fields.get('placement_validity', '—')}\n"
                         f"Observed units: {observed}\nConfigured loadout: {loadout}")
        fit = self.fit if snap is self.calibration_source else None
        preview = annotate(snap, fit) if self.visualize.get() else snap.frame
        area = (max(450, self.frame_label.winfo_width()-6), max(290, self.frame_label.winfo_height()-6))
        image = fit_image(preview, area)
        self.frame_label.configure(image=image)
        self.frame_label.image = image
        if snap.minimap is not None:
            minimap = snap.minimap
            display = draw_map(minimap, snap.ranked) if self.visualize.get() else minimap.image
            if self.visualize.get() and "path" in minimap.masks:
                display = np.hstack((display, cv2.cvtColor(minimap.masks["path"], cv2.COLOR_GRAY2BGR)))
            map_image = fit_image(display, (365, 210))
            self.map_label.configure(image=map_image)
            self.map_label.image = map_image
            if minimap.cached:
                confidence = "cached pre-match route"
            else:
                confidence = "ordered spawn to base" if minimap.ordered else "orientation unverified"
            scores = ", ".join(f"{i}: {item.score:.2f}" for i, item in enumerate(snap.ranked[:6], 1))
            map_note = (f"Map {confidence} · {len(minimap.gaps)} interpolated gaps\n"
                        f"Cyan marker candidates {len(minimap.markers['units'])} · Scores {scores or '—'}")
        else:
            self.map_label.configure(image="")
            self.map_label.image = None
            map_note = "Minimap unavailable"
        if self.fit is not None:
            camera_note = ("projection on this frame" if fit is not None else "camera unverified for this frame")
            map_note += f"\n{self.fit.model}, held-out RMSE {self.fit.holdout_rmse_px:.1f} px · {camera_note}"
        self.map_status.set(map_note)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Open a screenshot for offline diagnostics")
    args = parser.parse_args()
    root = tk.Tk()
    app = App(root)
    if args.image:
        def open_image():
            app.show_offline(read_image(args.image))
            app.message(f"Offline image: {args.image.name}")
        root.after(80, open_image)
    root.mainloop()


if __name__ == "__main__":
    main()
