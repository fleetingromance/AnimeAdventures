# Anime Adventures perception tools

Run a local Windows diagnostic app for Anime Adventures Update 21.5.0. It captures the foreground Roblox Player client, classifies visible UI, reconstructs minimap geometry, and lets you calibrate a frozen frame. The app sends no keyboard or mouse input to Roblox.

## Install and run

From this directory in PowerShell with 64-bit Python 3.12 including Tcl/Tk:

```powershell
.\install.bat
.\launch.bat
```

If the Python launcher cannot find an installed interpreter, run ` .\install.bat "C:\path\to\python.exe" ` with its full path. The current workspace already has the tested `.venv312` environment. For an offline trial:

```powershell
.\launch.bat --image references\betterroundstartui.png
.\.venv312\Scripts\python.exe -m pytest -q
```

For one client-area screenshot or a timed capture, run either command and immediately return focus to Roblox. F8 stops a running capture. Review console errors if Windows has no foreground window or if an app covers the client.

```powershell
.\.venv312\Scripts\python.exe -m src.capture --seconds 15
.\.venv312\Scripts\python.exe -m src.capture --watch --seconds 60 --interval 1 --redact-chat
```

Logs and screenshots are stored in `diagnostics/`. The standalone capture defaults to a raw image. Use `--redact-chat` to mask the standard chat area before writing.

## Live validation

1. Put the debug window beside a windowed Roblox client or on a second display. Select **Start perception**, then focus Roblox. For fullscreen on one display, use the standalone capture instead.
2. In the lobby, close any tournament reminder using X. Choose **Play → Regular Stages**. Use the room on the right that has no existing act sign. Choose Planet Greenie, an unlocked act and Normal difficulty. Select and then start the match manually.
3. Verify the top-center vote is **PRE_MATCH_START** and its timer can expire into **ACTIVE_MATCH**. During the match verify that the right-side **Skip Wave?** prompt appears as a separate overlay with Yes, No and close coordinates. Keep chat closed during recording.
4. For calibration, position the camera so at least six distinct path corners or other ground points are visible in both views. Use **Calibrate camera** on the frozen capture. Click each pair first on the minimap, then on the equivalent ground point in the client image. Use four spread training points and at least two held-out pairs placed last. Fit affine and homography, compare held-out RMSE and maximum error, and save the profile with the chapter and camera pose. Record camera yaw, pitch, zoom and character position in the camera label or alongside your test notes.
5. Use F8 or **Emergency stop** to stop perception and recording. A new run requires starting perception again.

## Recording and replay

Select **Start recording** during live perception and **Stop recording** to end the session. Replay loads the recording folder. The speed control offers 1×, 2× and 4×. **Step** pauses playback and advances one frame. The session stores compressed frames, timestamps, client geometry, relative cursor position, detections, safe OCR and calibration metadata. The standard chat region is masked, and detected open-chat frames are skipped. No desktop-wide keyboard or mouse hooks are used.

```powershell
.\.venv312\Scripts\python.exe -m src.recording recordings\SESSION_FOLDER
.\.venv312\Scripts\python.exe -m src.inspect references\duringround.png --ocr
```

The first command compares saved and recomputed visual classifications. The second exports minimap crop, threshold masks, skeleton, route, candidates and detection JSON. Generated paths and recordings are ignored by version control.

## Scope and limitations

- Reference-backed states include lobby, stage selection, World Skip, match confirmation, pre-match, active match, victory and item reward. Separate vote and chat overlays can coexist with active gameplay. The live tournament reminder has a dedicated overlay anchor. Detection confidence is a heuristic match score.
- Collection, loading, post-match navigation, defeat, disconnect and upgrade-menu OCR are provisional. The chapter-intro reference remains ambiguous. Unknown states stay visible in diagnostics.
- The starter loadout is configurable in `config/settings.json`. OCR can confirm configured unit names. Placement count is unavailable in the supplied images. The cursor-local placement probe and independent verification signals are experimental.
- Minimap marker detection is provisional. Nearby cyan blobs can merge. Short path gaps are interpolated and highlighted. Placement candidates are theoretical, and their attack radius is in minimap pixels. Terrain and height require client-side confirmation.
- Calibration mathematics is covered by tests. The default reference camera hides some of the path, so calibration accuracy is still unmeasured on real corresponding landmarks. A profile is keyed by camera label and viewport. Projection stays tied to the calibrated frame until a current-frame fit is made.
- Live measurements cover the lobby at 1920×1080 and 96 DPI. Match transitions, native auto-upgrade and resized live windows still need interactive evidence. Record a manually played session with clean views of both vote prompts, red and cyan placement previews, the upgrade menu in both auto states, and the three post-match navigation controls. Defeat, disconnect, another chapter and multiple reward screens would broaden detector coverage.

## Stage 2

First add labeled match and post-match recordings and benchmark across display and camera conditions. Verify the calibration repeatability and the cursor-local placement detector before connecting it to a bounded, opt-in single-placement test. Require the expected focus, known state and several post-placement signals on each trial. After that, validate native auto-upgrade and budget timing, then test progression on a single Normal act before adding chapter and retry policies.
