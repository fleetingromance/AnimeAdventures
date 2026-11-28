# Development log

## Phase A — capture and evidence

- Inspected each of the 11 supplied references at once. Top-center Vote start belongs to pre-match. Skip Wave is right-aligned within active gameplay. Victory, reward, and lobby mode selection are separate visual cases. The chapter-intro frame lacks a confirmed start vote and combat HUD.
- Found explicit Python 3.14 and bundled Python 3.12 paths, plus the installed Win32 Roblox executable. The Store alias and Python launcher did not resolve a usable interpreter. Default sandbox networking returned WinError 10013.
- Implemented standalone capture using MSS and the Win32 foreground window, executable identity, client bounds and per-monitor DPI. Focus, bounds, occlusion and frame changes are checked before downstream use.

## Phase B — fixture-backed perception

- Added normalized visual anchors, temporal state confirmation, independent overlays, localized vote controls, and RapidOCR parsing. Confirmed all 11 fixture labels and the two distinct vote designs. During-round OCR read Wave 3, 90.0/90.0, 170 yen and four enemies. Initial chat misses were fixed with separate anchors for three observed layouts.
- Capture and perception targeted run: 17 passed. Collection, defeat, next-level navigation and disconnect are provisional OCR states. The chapter intro stays UNKNOWN. No placement or upgrade reference was supplied.

## Phase C — minimap and planning

- Located the cyan border, separated path/spawn/base and color blobs, thinned the path, bridged short gaps, and added configurable strategic scoring in minimap pixels.
- Targeted minimap run: 3 passed. Candidate radii, marker identity on other maps, and terrain feasibility remain unverified.

## Phase D — calibration and profiles

- Implemented affine/homography fitting, degeneracy checks, held-out error in client pixels, and JSON chapter profiles keyed by camera label.
- Calibration and recording targeted run: 5 passed. The calibration tests use synthetic correspondences. Interactive calibration and live correspondences remain pending.

## Phase E — desktop diagnostics and replay

- Added a Tk diagnostic window, a background capture and OCR loop, frame annotations, manual paired-point calibration, profile controls and an emergency stop. Chat-aware local recording supports timed, accelerated and stepped playback.
- Targeted geometry, recording and calibration run: 8 passed. Interactive GUI smoke test opened a pre-match image, rendered the minimap, fitted six synthetic correspondence clicks, saved evidence and exercised the emergency stop handler.
- Exact live lobby capture succeeded at 1920×1080 and 96 DPI. Interactive shell was required. The two windows above the client were click-through Codex pointer overlays. The overlap check now recognizes that window class with the verified transparency and activation styles and continues to reject other overlapping windows.
- A 12.04-second live probe accepted 125 frames (10.4 FPS). It reported 124 LOBBY frames after one temporal warm-up frame. The lobby screenshot also revealed a tournament reminder with a dedicated overlay anchor.

## Phase F — regression and live verification

- Final suite: 28 passed in 6.89 s. The final targeted capture and recording run passed first. The fixture OCR test read Planet Greenie Act 1, Wave 3, 90/90 health, 170 yen and 4 enemies. Confirmed pre-match and skip-wave discrimination on their respective screenshots.
- Inspected the initial full-client lobby image and a separately captured, chat-masked lobby frame. The final 12.05-second live series accepted 125 frames (10.4 FPS). It labeled 124 LOBBY at the recorded sample confidence of 0.889 after one temporal warm-up frame. The reminder overlay was detected alongside the lobby. A final standalone capture and the GUI/calibration smoke test both passed.
- Inspected both minimap visualizations. Pre-match yielded 418 path points, no interpolated gaps and 40 candidates. The active fixture yielded 388 points, two short gaps and 40 candidates. Candidate markers now have a minimum spacing for clearer evaluation.
- Added radius-local placement color diagnostics and independent placement evidence checks. Verified them with synthetic images. No automated gameplay inputs were sent.
- User navigation observation: select the right-hand room without a preexisting act sign to reach an unlocked act. Live match, upgrade and camera validation are still pending a manually entered match. Continuing work starts with the commands and test sequence in CHECKPOINT.md.

## Final Stage 1 readiness audit

- Reran all 28 tests and sampled the live lobby again. The annotated manual traces covered 99.77% of pre-match and 97.78% of the active-match centerline within 4 minimap pixels. One inferred bridge on the active fixture cut an obscured corner.
- Measured held-out synthetic reprojection errors and verified a three-frame recording/replay round trip with an open-chat frame withheld. Live match calibration and recording still need a manual run. See STAGE_1_REPORT.md for evidence and instructions.

## Recorded Planet Greenie Act 2 regression

- Inspected 626 captured frames, labeled 31, and verified stale currency and wave readings, the previously missing preview and upgrade overlays, and the Off to Max transition. The user left Skip Wave outside this pass.
- Added frame-local HUD reading, live start/loading anchors, cursor-aware placement verification, and visible upgrade controls. Reran the entire session. All 349 active frames had a wave and currency. All 31 labeled frame cases passed. Full suite: 61 passed, 0 failed.
- Found an ordered minimap route on 58 pre-match and 8 active frames. Effects and enemy marker occlusion still disrupt active path extraction.
- Added a second-match check that reuses the first camera fit and needs only two new screen clicks. Real reprojection and repeatability await two clean pre-match stills. No gameplay inputs were enabled.

## Pre-match route cache and two-match camera trial

- Split static minimap reconstruction from dynamic observation. The GUI shows when it reuses a pre-match route. The old Act 2 recording retained an ordered route on all 349 active frames, and 62 tests passed.
- Confirmed O zooms out in the experience and checked two max-zoom camera views. Six training bends and three held-out bends gave 3.8 px RMS in the fitted Match A view, but 66.6 px RMS in unadjusted Match B. See STAGE_1_REPORT.md for landmark guides, exact view setup and the placement decision.

## Clean spawn verification

- Captured untouched views in two fresh Act 2 Normal matches, then repeated the O-only zoom endpoint. Ground registration gave different apparent spawn positions despite the no-movement procedure. The two-match test therefore cannot isolate camera-only drift.
- Measured clean homography 3.4 px held-out RMS within Match A and 64.1 px on transfer to Match B. Documented the failed same-spawn prerequisite and saved the annotated comparison.

## Offline automatic registration

- Compared reciprocal SIFT and ORB matches, RANSAC homographies, chapter road masks, automatic path bends, and a segmented-road fit. AKAZE is unavailable in the installed OpenCV build. Unmasked features favored stationary UI.
- Composed reference minimap coordinates into Match B. The selected fit used 5/6 road segments and reached 5.74 px held-out RMS across three labels versus 64.11 px with unadjusted reference calibration. The three adverse targets were withheld.
- An offline overhead simulation validated the road-only method under controlled planar coverage. The real gameplay path remains unchanged. All 65 tests passed.

## Stage 1.5 placement trial

- Implemented the default-off isolated placement tool, a bounded framing search and local correction, guarded registered candidates and direct-road fallback. A prior manual purchase replay verified independently from currency, menu and marker cues.
- Live F8 and focus-loss drills passed with no input sender. Two explicitly approved matches exercised different camera configurations. Both withheld a ground click after missing preview confirmation. The default-view player confirmed no ghost appeared.
- Revised absolute movement and added an early preview-onset gate. These revisions have offline coverage only. The reports and blockers are in STAGE_1_REPORT.md.

## Fixed-camera live input validation

- Added a separate armed diagnostic harness with F8 and foreground protection. It records cursor and DPI geometry, actual Windows button and key states, and screenshot evidence for the manually designated placement workflow.
- Live controls confirmed 0 px cursor error, failed preview onset with both Windows forms of `1`, and successful cyan preview onset with a guarded hotbar click and with manual selection. Both motion API and mouse hold changed from the previous failed attempt, so their individual effects are unresolved.
- Verified the first automated placement from a 250-yen deduction and a newly opened upgrade panel. Hoisted the auto-upgrade check away from the hovered status text and retained an active-match guard for its single native `T` toggle. The first match ended before this approach could be attempted.
- The full regression suite passed 73 tests. No minimap, camera, or placement-planning modules changed in this phase.
- In the second trial, the live images confirmed that the placement ghost stayed at the hotbar when Windows moved to a valid player-designated point. The harness withheld the click. Added one bounded relative pointer probe for a future approved attempt. The match ended before it could run.

## First-person reset placement follow-up

- Added a scoped opt-in wheel reset with screenshot and endpoint evidence. Two approved matches both showed first person and the same avatar orientation relative to the camera after eight outward steps. The full-zoom trial did not produce a verified manual ground designation.
- At eight outward steps, Roblox rendered the ghost at the automated cursor destination. Corrected preview collection to wait for a valid sample even when the first reading is inconclusive. The same-match retry verified one Joan, a 250-yen deduction, the upgrade panel and a count of 1/6.
- The native `T` toggle visibly changed Off → On → Max. The detector confirmed Max. Two-match replication of the full sequence and the deferred character-position normalization experiment are tracked in CHECKPOINT.md.

## Stage 1.7 position normalization and consecutive placements

- Added an opt-in bounded live runner using the camera reset, existing placement transaction and registration/fallback. The trial measures the minimap chevron relative to a static road corner and preserves all deployment yen before enabling auto-upgrade.
- Four approved live trials confirmed one closed-loop correction and one autonomous Joan purchase. Replayed three visually confirmed ground landmarks showed transfer error improving from 82.6 to 25.2 px RMS after correction. Trial 3 confirmed relative cursor nudge recovery. Trial 4's terrain-overlay filter enabled the Joan placement and verified the currency, menu and count.
- Froze the neutral comparison frame for each deployment after Shinobi's preview could replace its own baseline. On the fourth live trace, replay detects all six captured cyan samples and rejects all six red samples. The fix, Ghoul deployment and batch auto-upgrade still require live evidence.

## Placement-preview transition validation

- An approved live run stopped without spending yen when Joan's preview at the road edge alternated between valid and unknown. The runner now prioritizes clearance, logs unique candidates, and advances on pre-click preview loss. The frozen baseline and visual thresholds are unchanged.
- Added regressions for valid → invalid, invalid → valid, unknown → valid, pre-click preview loss and candidate deduplication. All 81 tests passed. A repeat of the archived Shinobi replay recovered all cyan samples.

## Pre-round deployment preparation

- Reused the eight-step reset and closed-loop normalization during the verified countdown. Added I/O with wheel recovery, conditional Yes after initialization, and precomputed first-unit sites that are rechecked after start.
- Added keyboard selection with contextual preview verification and existing hotbar fallback. Expanded planning exclusions by configured road clearance and estimated unit footprint, and deferred native upgrades while using per-unit affordability checks.

## Live countdown and income recheck

- In the approved live trace, the wheel fallback finished the reset before combat and numeric keys 1 and 2 selected Joan and Shinobi. Joan completed once and read back 1/6. The subsequent hotbar click was for count verification.
- Shinobi's final preview passed using its own clean comparison frame. Offline inspection identified a 9-yen income increase as the pre-click rejection. Added a bounded rising-balance recheck and explicit read-only count probe, and logged detector thresholds, baseline differences and event timestamps.
- Added regression coverage from the original live trace. No further live trial was requested or sent in this phase.

## Bounded placement retries

- Replaced stable-balance and pre-affordability checks with timed post-click observations. Verified receipts latch both the occupied point and the completed slot. Added tests covering the archived Shinobi income change, low or missing currency, lost previews, primary receipt cues, duplicate prevention and stop behavior.
- Kept auto-upgrade after the full three-unit batch and added passive observation of waves, base health, currency and outcome for the next authorized live run.

## Live bounded-retry trial

- Recovered the approved match after the countdown passed through an unknown frame. The eight-step reset and four normalization pulses were already complete. Updated the handoff to accept a short start transition and wait for active verification.
- Verified Joan and Shinobi on one click each, despite overlapping combat income. Ghoul's key produced a preview, then the footprint-aware bend search abstained. Added a small fallback grid over the existing safe-floor mask. The archived frame yields candidates. The match ended in defeat on Wave 7 before Ghoul could be attempted or any upgrades enabled.
