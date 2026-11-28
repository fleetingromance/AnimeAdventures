# Stage 1 perception validation

## Independent run and Stage 2 preview analysis

The independent Stage 1.7 run verified first-click Joan and Shinobi deployments, native upgrades on both, and Wave 15 at 90/90 with 26,568 peak visible yen. The five-minute monitor ended without a terminal result. Ghoul showed placement controls in both attempts. Some sites lost pointer-local controls, and several frames showed the red kagune overlapping a cyan ground ring. Red Place prompts also occurred at genuinely red-looking sites. The opt-in audit matched all 12 comparable archived visual labels, retaining rejection at the red Ghoul sites. One successful Shinobi screenshot was obscured by chat redaction; an unoccluded Shinobi preview passed. [Independent trace](diagnostics/stage17-live-1795817194336233200/report.json) · [Preview crops](diagnostics/stage2-preview-audit.png) · [Audit data](diagnostics/stage2-preview-replay.json)

A read-only follow-up captured a user-confirmed invalid Ghoul preview with the normal Place prompt and a coherent red arc. The revised rule rejects those recorded measurements. In the next match, a steady cyan ring at (681, 503) verified despite red kagune pixels outnumbering cyan. The user's manual click opened the upgrade panel at the same point. Both evidence boxes were clear of the chat privacy mask. The audits sent no inputs. Automated Ghoul placement still requires verification. [Red live trace](diagnostics/stage2-preview-live-1795829325663307500/red-followup/report.json) · [Manual Ghoul receipt](diagnostics/stage2-preview-live-1795829553739869400/report.json)

An isolated automated Ghoul trial subsequently verified a **one-click** purchase at the same point, with an upgrade-panel receipt. The numeric choice lacked a live preview and the verified hotbar fallback selected Ghoul. The first continuous trial verified two Joan copies, one Shinobi and a Joan auto-upgrade before Defeat. No Ghoul click was sent in that match. Analysis of the new frames found cyan ground arcs under red-looking Place prompts. The offline correction accepts two such frames and still rejects the recorded red-ring example. [Automated Ghoul receipt](diagnostics/stage2-ghoul-live-1795829772121757900/report.json) · [Continuous trial](diagnostics/stage2-live-1795830033694304700/report.json)

### Stage 2 latency benchmark

The approved full-roster fast-path trial ended in **Victory**, with eight verified ground clicks and eight verified native auto-upgrades. Deployments were five Joan, two Shinobi, and one Ghoul. The first purchase verified 2.987 s after Wave 1 detection. Average selection-through-receipt was 2.125 s and average placement including cleanup was 3.264 s. No post-purchase count fallback ran. The last visible balance was 1,498 yen with 49.1/90 base health. A missing import stopped the first process before the Ghoul click. Recovery kept the two verified purchases and continued the same match. [Live report](diagnostics/stage2-live-1795830881968134100/report.json) · [Victory capture](diagnostics/stage2-live-1795830881968134100/490-combat-outcome.png)

The three prior live purchases averaged 9.98 s. Post-receipt count/panel cleanup accounted for 4.88 s, selection 1.36 s, planning 0.16 s, candidate recognition and recovery 1.75 s, candidate movement 0.42 s, pre-click count/OCR interval 0.71 s and dispatch-to-panel 0.21 s. The one upgrade took 3.43 s before cleanup. The count/OCR interval includes adjacent capture overhead. A same-receipt offline comparison measured 671.2 ms with fresh count OCR and four frames against 200.9 ms with receipt-backed count and three frames, excluding Windows dispatch. The revised detector passed 12/12 comparable archive labels and all three added Ghoul cases. No revised end-to-end live timing has been measured. [Latency profile](diagnostics/stage2-placement-profile.json)

**Updated November 27, 2026.** The earlier Stage 1.5 trials stopped before committing a placement. The fixed-camera follow-up below records live evidence from a player-designated ground point. Gameplay input defaults to off. Full combat automation remains on hold.

## Stage 1.7 position normalization and deployment reliability

The canonical spawn observation is (69.25, 168.19) in the cached 256-pixel map, relative to the road bend at (65, 170). The controller tracks the avatar's white chevron after each short key hold. Live motion verified that the chevron responds to avatar movement. Distances are expressed in minimap pixels.

The archived eight-step Match B had three independently matched road and plank patches, with **107.5 px RMS** and **113.0 px maximum** unregistered transfer error from Match A. The existing dynamic road fit abstained on both close views, and direct-road fallback proposed three distinct ground locations per view. The saved screenshots establish a baseline and proposal availability. The controlled trial measures before and after against the same accepted patches. [Offline benchmark](diagnostics/stage17-offline.json)

The live runner preserves the eight-step reset and the existing placement checks. It reserves **1,000 yen** for Joan, Shinobi, and Ghoul before deploying, checks the remaining reserve at each purchase, and defers native auto-upgrade until all three placements verify. This keeps upgrades from draining deployment money. Commands and pending checks are tracked in [CHECKPOINT.md](CHECKPOINT.md).

| Live trial | Initialization after Act 2 verification | Position | Deployment |
| --- | ---: | --- | --- |
| 1 | 8.92 s | Already within 0.01 minimap px of the target, so no movement. Six matched landmarks had 0.58 px RMS transfer error. | 1,200 yen available. Windows targeted Joan exactly, but Roblox gave no visible slot hover or placement preview. One bounded pointer nudge at the candidate point did not recover it. Zero purchases. |
| 2 | 13.25 s | Five short pulses reduced displacement from 6.24 to 1.41 minimap px. | 1,800 yen available. Joan hover and cursor-adjacent preview were verified. Five checks near one bend returned invalid or unknown. Zero purchases. |
| 3 | 9.00 s | Already canonical. Three accepted road and ground patches showed 0.0 px transfer error in the saved frame. | 1,200 yen available. A relative nudge restored the hotbar hover after the absolute move. Another nudge recovered placement-preview synchronization at the second road region. All six points returned invalid or unknown. Zero purchases. |
| 4 | 8.91 s | Already canonical. Three accepted landmarks showed 0.0 px transfer error in the saved frame. | The restriction mask produced an immediately valid Joan point at (801, 661). One purchase deducted 250 yen (1,800 → 1,550), opened the panel and raised the count from 0/6 to 1/6. Time from Joan planning/selection to final count was 10.40 s. Shinobi's hover and cursor synchronized with 0 px error. Six ground points remained unknown live, so the trial withheld the second purchase. |

In trial 2, three independently located ground features gave **82.6 → 25.2 px RMS** and **103.9 → 33.8 px maximum** transfer error against the canonical view. The automatic benchmark accepted two shared road patches. I visually confirmed one additional plank corner after inspecting the saved frames, and included it in this three-point estimate. This is a single paired movement experiment. The residual error and lack of live registration acceptance still warrant terrain-preview checks. [Landmark comparison](stage_1_evidence/stage17-normalization-holdouts.png) · [Measurement data](stage_1_evidence/stage17-normalization-measurements.json)

The first three matches verified zero purchases and sent zero ground placement clicks. Shinobi, Ghoul, and native upgrade activation were not reached. Trials 2 and 3 exposed terrain failures after cursor synchronization. The trial now checks up to three road regions per unit and reuses one registration result for a stationary camera view. It also reads the red restricted-terrain overlay while the ghost is parked at the hotbar, then keeps candidates clear of that overlay. In the third match's replay, the mask excludes all six failed points and produces three distinct alternatives. Replay cannot prove native placement validity at those new points. [Trial 1 trace](diagnostics/stage17-live-1795812095721872200/report.json) · [Trial 2 trace](diagnostics/stage17-live-1795812234460931300/report.json) · [Trial 3 trace](diagnostics/stage17-live-1795812428324269500/report.json) · [Restriction-mask replay](stage_1_evidence/stage17-terrain-mask.png)

Trial 4 verified one autonomous Joan purchase and no cursor recovery was needed. Shinobi's visible preview switched between cyan and red, but frames captured just after selection could replace the clean detector baseline before placement hints appeared. Freezing the verified pre-selection frame in the Stage 1.7 runner restored valid readings at three cyan points across two saved samples each. All three red points remained unapproved. This change was tested offline on the fourth live trial's frames. [Trial 4 trace](diagnostics/stage17-live-1795812626987603800/report.json) · [Shinobi preview evidence](stage_1_evidence/stage17-shinobi-previews.png) · [Frozen baseline replay](diagnostics/stage17-shinobi-replay.json)

**Milestone status.** One verified purchase from one ground click across four trials. Zero completed three-unit sequences. Ghoul deployment and the deferred batch auto-upgrade phase need live verification. The existing single-Joan auto-upgrade success remains recorded below. A fresh approved match is required to verify the Shinobi fix and complete or diagnose the full sequence before combat strategy work.

### Placement-preview transition follow-up

The first new live run ended at Joan before a purchase. Ground point (694, 700) briefly read valid, then returned to unknown during pre-click verification as red and cyan mixed near a road edge. The user's observation that the site hugged the red overlay is consistent with its measured 2 px clearance from the padded restriction mask. The updated candidate order tries three sites with 36–46 px clearance before that border site. [Live trace](diagnostics/stage17-live-1795813020683447200/report.json)

Each candidate now has its own cursor-verified samples and logged outcome. The runner skips repeated coordinates, screens terrain independently of the placement ring, and can move to a distinct candidate when a synchronized preview loses validity before any click. A cursor, currency, focus, match or post-click failure still stops the attempt. Regression coverage uses the contextual controls and cursor-local comparison checks and exercises valid → invalid, invalid → valid, unknown → valid, and pre-click abstention. The archived Shinobi footage distinguishes the original red hill preview from the subsequent cyan open-ground preview. With the frozen frame, the detector recovers the three cyan sites and leaves the red sites unapproved. Ghoul still needs a recorded live preview.

### Countdown initialization and clearance

Stage 1.7 now reads the countdown and verifies the minimap route before early initialization. It attempts the eight-step reset with I/O, retains wheel recovery, and prepares position, registration, and initial site proposals before a conditional Yes vote. A short or unreadable timer leaves the vote to the countdown. The exact Act 2 title is still verified at active start, and a changed camera view triggers a new registration and proposal pass. Archived vote frames verified the timer, vote buttons, slot 1 and route extraction. [Updated offline benchmark](diagnostics/stage17-offline.json)

Numeric slot selection requires live placement controls at the test cursor. An unconfirmed press resets selection and uses verified hotbar clicking. Footprint-aware exclusions combine the road margin, native restriction overlay, open-floor shape and deployed-unit spacing. The runner begins when Joan's 250 yen is available, then checks each subsequent cost. Native upgrades remain deferred until all purchases verify. No live inputs were sent for these additions.

### Approved countdown and numeric selection trial

- The run started at a 19-second vote and verified the route. I/O produced visible zoom changes, but the outward view stopped changing before eight key presses. The guarded wheel recovery reached the established eight-step view during the countdown. Candidate planning completed as Wave 1 began, so the match started naturally. Normalization verified that the avatar was already within tolerance. Dynamic registration abstained and the road fallback supplied nine candidates.
- Numeric keys **1** and **2** both produced cursor-adjacent placement controls. Joan was placed at (801, 661), deducted exactly 250 yen (1,200 → 950), opened the upgrade panel, and completed count verification (0/6 → 1/6). The purchase was confirmed **7.77–9.11 s after Wave 1 began**, bounded by the last pre-match and first Wave 1 screenshot write times. There was exactly one ground click. The later Joan hotbar selection was a read-only count check. Its ghost was visibly invalid at the occupied site and no ground click followed.
- Shinobi had valid ground at (705, 473) and 0 px cursor error. The exact blocker was the pre-click balance changing from 1,641 to 1,650 yen. Joan and Shinobi used distinct neutral capture files before selection. Joan's final ring had 271 cyan and 0 red pixels; Shinobi's had 305 cyan and 20 red pixels. Both exceeded the 35-pixel minimum and 2× color dominance requirement. Context scores were 0.971 and 0.968 against 0.65. The replayed change in the baseline scene was 0 and 3, respectively, below 13. Shinobi's preview and comparison frame passed.
- The count probe now uses a separate screen point. A verified purchase immediately records its occupancy, and the slot is marked complete after the count increases. A rising balance now gets up to three extra readings, with a fresh matching reading required before the single purchase click. Captures include per-control and ring scores, thresholds, baseline scene difference, outcome reasons, and timestamps. The regression tests replay the recorded neutral snapshots and currency sequence. Ghoul, batch upgrades, and combat performance remain unverified.

[Live trial trace](diagnostics/stage17-live-1795813835328735400/report.json) · [Placement and timing audit](diagnostics/stage17-live-1795813835328735400/placement-audit.json)

### Placement retries and combat income

Stage 1.7 uses the verified preview and cursor to attempt a purchase even when the HUD shows low, changing, or unreadable yen. The game controls affordability. Retry cadence defaults to 250 ms between click starts, with a 12-second attempt window and fresh observations after each click. Vision processing can extend the actual interval. A newly opened upgrade panel or a count increase verifies acceptance. The controller records the occupied site and completed slot immediately. Yen readings document net spending and possible simultaneous income, rather than determining acceptance.

A lost or ambiguous preview pauses input while the controller checks for a receipt. Continued uncertainty ends the attempt without another click. A repeatedly invalid preview with an unchanged count can move the runner to a new candidate. The controller first uses the existing cancel command for cleanup and reselects the slot only when a panel remains open. Deferred auto-upgrade still follows the three verified purchases. After the batch, read-only monitoring records waves, wallet, base health and the observed match outcome, with a five-minute bound.

The recorded Shinobi sequence (1,641 → 1,650 before dispatch) passes the updated regression without an income recheck. A simulated receipt in that regression exercises concurrent income. Additional tests cover insufficient yen, missing OCR, increasing income, count-only success, lost previews, occupied points, duplicate slots, timeout and emergency stop. These changes have offline coverage and await a newly approved live run.

### Live bounded-retry trial

- The approved match opened with a 16-second countdown. Wheel reset finished at eight outward steps. Four movement pulses reduced the avatar displacement from 10.21 to 4.41 minimap pixels before the time budget ended. The vote expired naturally. An `UNKNOWN` frame at the countdown transition stopped initialization with zero placement clicks. A guarded recovery reverified the same Act 2 camera view in Wave 4 and reused the completed setup. The transition handler now waits for active verification when a verified countdown briefly becomes unknown or loading.
- Joan and Shinobi were selected with number keys and each placed on **one** click in Wave 5. Both produced a new upgrade panel and a count increase from zero to one. Joan's displayed currency moved from 3,825 to 3,682. Shinobi's increased from 3,628 to 4,206 despite the 350-yen purchase. Both occupied points were recorded. Exact Wave 1 timing was missed during the transition and recovery.
- Key 3 produced Ghoul's placement controls in Wave 6. The bend-offset planner returned no usable site after applying the native restriction overlay and the two occupied footprints. No Ghoul click was sent. A bounded search of the same clearance-filtered floor recovers candidate points in the archived frame. The live match had reached **Defeat on Wave 7** when Ghoul recovery checked it, so it sent no inputs. This result is from a two-unit run before any upgrade toggles. The full three-unit and upgraded combat sequence remains unverified.

[Live trace](diagnostics/stage17-live-1795814893999475000/report.json) · [Ghoul planning replay](diagnostics/stage17-live-1795814893999475000/ghoul-planning-replay.json)

The follow-up lets a verified start transition wait without inputs, caps pre-round calibration work, and carries forward prepared sites. It skips registration while direct-road proposals are feasible. Safely deferred units remain eligible for one later-wave retry. Verified placements can enable native upgrades before that retry, with read-only monitoring after a partial batch. Candidate exhaustion and preview rejection have separate trace reasons. These changes have targeted offline coverage.

## Fixed-camera live input validation

The isolated harness in [tools/input_validation.py](tools/input_validation.py) reuses the existing window capture, F8 and foreground guards, and perception pipeline. It records redacted screenshots before and after each interaction alongside absolute desktop and client coordinates, window hit testing, and observed Windows key and button states. It uses the player-designated ground point and keeps the camera fixed.

| Live check | Observed result |
| --- | --- |
| Focus, DPI, and cursor | Roblox was the foreground window and the cursor hit-tested to its root window. Client and desktop were both 1920×1080 with origin (0, 0), at 96 DPI (100%). Cursor reached slot 1 at (664, 986) with 0 px error. Other display scales and layouts remain untested. |
| Slot 1 keyboard | Windows reported the `1` virtual key and physical scan code going down and releasing, at 126.9 ms and 128.5 ms respectively. Neither produced a visible placement preview in seven sampled frames per attempt. A manually pressed `1` was outside the comparison. |
| Slot 1 mouse and manual reference | Absolute cursor input and a 131.7 ms mouse hold entered placement mode. The camera stayed fixed. A manual hotbar click in the same match also produced the cyan preview with Place, Rotate and Cancel prompts. Scan-code `Q` canceled the automated preview. |
| First placement trial | Automated reselection produced the cyan preview. One ground click at (819, 644) opened Joan’s upgrade panel and reduced the balance from 6,825 to 6,575. Count was 0/6 before the click and hidden behind the panel afterward. The cursor obscured the Auto Off text during the hover recheck, so the guard withheld the toggle. The match ended before a guarded keyboard continuation. |
| Second trial, first capture | Start vote advanced to combat. The capture reached Wave 5 without detecting a valid manual preview. No inputs were sent, and the player confirmed the match had ended. This capture used none of the remaining placement or toggle authorization. |
| Second trial, handoff checks | One capture started with placement controls covering the hotbar label. Another saw the placement overlay but had started after selection, without the clean frame required for color-delta validity. A fresh start-vote capture saw Wave 1 before OCR could read the chapter title. Each stopped without dispatching inputs. The harness now checks for a neutral baseline, verifies the unobscured slot after clearing a manual preview, and retries the chapter read across the start transition. |
| Second trial, reselection | The player held a valid preview at (838, 649). The harness confirmed seven valid samples and canceled with `Q`. A 125.1 ms click at (664, 986) entered placement mode. Windows reported the cursor at (838, 649), but Roblox kept the ghost and slot tooltip at the hotbar for the full 1.6-second wait. The same detector had just recognized the manual preview at the ground point. No ground click or auto-upgrade toggle was sent. |

**Before the first-person reset trials.** One automated placement verified by currency and the upgrade panel. The second trial verified entry into placement mode but withheld the click. Auto-upgrade and a placement-count increase were still unverified.

The keyboard stop remains at preview onset despite Windows confirming the down and up transitions. The second mouse trial isolates a different failure. The game’s placement cursor failed to follow the Windows cursor after an absolute move. This can explain prior missing previews, although the older mouse trial did not capture equivalent evidence and also used a shorter click hold and a different motion API. The internal cause of the cursor mismatch is unverified. The harness now tries one bounded pair of relative mouse moves when the failure recurs after a verified manual designation. The match had already ended, so neither the nudge nor the proposed first-person reset has live evidence. The automated regression suite passed **73 tests, 0 failed**.

[Selection trace](diagnostics/input-validation-select-1795810123506876200/report.json) · [Manual and automated preview comparison](stage_1_evidence/input-selection-comparison.png) · [First placement trace](diagnostics/input-validation-place-auto-1795810324345393200/report.json) · [Auto Off hover evidence](diagnostics/auto-hover-audit.png) · [Read-only timeout trace](diagnostics/input-validation-place-auto-1795810528080161300/report.json) · [Second reselection trace](diagnostics/input-validation-place-auto-1795810937108367000/report.json) · [In-game pointer mismatch screenshots](diagnostics/input-validation-reselection.png)

## First-person reset trials

The opt-in harness sends isolated, guarded wheel steps and records the camera before input, after every step and at the endpoints. The inward limit requires two settled samples after a visible change. The outward endpoint can be the full zoom limit or a fixed count of detents from first person. After the reset, the existing placement harness requires a fresh manual ground designation and then checks whether the automated hotbar selection produces a valid preview at that same point.

In the first approved match, the screenshot sequence shows first person after 10 inward steps including the settling probes, and a full outward view after 15 outward steps. The game followed the physical mouse during manual designation and displayed the preview beside the chosen point. The larger blue range indicator was visible, while the validity probe near the marked road reported invalid or unknown across all 237 samples. This does not establish that the point was valid at full zoom. No automated slot click, placement or upgrade toggle was sent in that match. [Camera reset frames](stage_1_evidence/camera-reset-trial-a.png) · [Live trace](diagnostics/input-validation-place-auto-1795811237427138500/report.json)

In the second approved match, the reset reached first person after 10 inward steps, then stopped exactly eight steps out. The frame at eight outward steps in each match shows the avatar's back facing the camera after starting with the avatar side-on. The two world views still differ, and these images establish visual facing agreement relative to the camera, with no measurement of an absolute heading or ground position. [Paired camera frames](stage_1_evidence/camera-reset-comparison.png)

The automated hotbar click produced a ghost near the slot. The ghost then moved to the manually designated (712, 446) as the Windows cursor reached it with 0 px error. The first detector reading was unknown and the following screenshot was valid. The harness had returned on the first reading and withheld the click. It now waits through inconclusive readings within the existing 1.6-second window. The final multiple-frame validity and currency checks still precede the click. The relative pointer probe was unnecessary because the game visibly followed the cursor. This trial does not establish whether the reset caused that improvement. [Pointer screenshots](stage_1_evidence/camera-reset-pointer-trace.png) · [Pointer trace](diagnostics/input-validation-place-auto-1795811449492669100/report.json)

The retry in that same match reused the camera and designated point. One automated click deducted **250 yen (5,325 → 5,075)**, opened the upgrade panel and increased the slot count from **0/6 to 1/6**. One native `T` toggle changed **Auto: Off → Auto: On → Auto: Max**. The intermediate On label is visible in two archived frames. The detector recognized Max and did not label the transient On frames. The complete sequence succeeded in **one of two reset matches**. Across the fixed-camera and reset experiments, placement alone has been verified in two separate matches. A second successful reset placement and auto-upgrade sequence remains outstanding. [Placement and upgrade trace](diagnostics/input-validation-place-auto-1795811528532089300/report.json) · [Auto status screenshots](stage_1_evidence/camera-reset-native-auto.png)

For a separately approved replication, launch at the Act 2 Normal start vote with Roblox foreground and Joan in slot 1. Keep the camera and avatar untouched. At `MANUAL_READY`, select Joan manually and hold a cyan preview clear of the red road without clicking the ground.

```powershell
.\.venv312\Scripts\python.exe -m tools.input_validation place-auto --arm --reset-camera --zoom-out-steps 8 --designate --seconds 55
```

The separate character-position normalization experiment remains deferred. Its protocol is saved in [CHECKPOINT.md](CHECKPOINT.md).

## Stage 1.5 practical placement validation

The one-placement runner uses a vision score based on visible road occupancy, spread and candidate bends. When separately armed for framing, it tests up to eight discrete zoom-out wheel detents and bounded vertical camera drags during the start vote. It observes each change and compares framing scores. It leaves the default camera alone in the other configuration. The measurement is a framing heuristic, and the experiment did not establish a reproducible, fully overhead view.

Registration is recalculated against the Planet Greenie reference for each attempt. Candidates and bounded correction samples must lie inside the current inlier hull with a safety margin, and the corrections must preserve at least 78% of the projected point's estimated road coverage. When registration cannot authorize a candidate, the runner searches adjacent floor around current-frame road bend proposals. The screen-space coverage proxy is the amount of road near the point. Both strategies require two matching valid placement previews before committing one ground click. Verification requires two signals, one of which must be an opened upgrade panel or a placement-count increase. An inconclusive click is never repeated.

### Offline and safety results

- Offline, two of the four saved views yielded supported minimap plans, and two used direct screen road bends. Candidate planning ran in **247–968 ms**. The regression recording verified one **manual** Joan placement with a 250-yen deduction, a new cyan marker and a newly opened upgrade panel. Automated correction and abstention were exercised with mocked preview outcomes. The final automated suite passed **73 tests**.
- Before sending any inputs, separate Windows drills latched F8 and focus loss. Both passed with no input sender present. The live runner also monitors stop and foreground during vision processing, checks the original window and bounds before output, checks position before clicks, and releases held mouse buttons on a stop. Windows input dispatch still has a small check-to-dispatch race. [Windows SendInput documentation](https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-sendinput)

### Two approved live matches

All coordinates are 1920×1080 client pixels. The recorded planner latency covers candidate planning and registration, excluding readiness and stop waits.

| Match | Framing | Selected strategy and starting point | Preview checks | Planning | Outcome |
| --- | --- | --- | --- | ---: | --- |
| 1 | Vision score 0.436 → 0.827 peak, 0.776 at last measurement. Road cells 5 → 10 peak, 9 at last measurement. | Registration rejected. Direct-road fallback at (801, 596). | 11 unknown after keyboard selection. | 761.3 ms | No corrected point, ground click, or verified placement. |
| 2 | Default view, no automatic camera adjustment. | Registration rejected. Direct-road fallback at (618, 546). | 8 unknown after clicking the verified slot-1 tile. The player confirmed no preview appeared. | 1,250.7 ms | No corrected point, ground click, or verified placement. |

Match 1 first stopped on a transient HUD check. A read-only follow-up verified Act 2 and the 250-yen slot. The same match resumed with no additional camera movement. The runner reached the preview check in both fresh matches. **End-to-end verified placements were 0/2. No placement click was sent**, so per-click success remains unmeasured. The known blocker in the default-view trial is failure to enter placement mode, before any terrain acceptance or placement verification. Registration also abstained on both live scenes, so its successful offline transfer has no live placement evidence.

After the trials, cursor movement was changed to virtual-desktop absolute mouse events and tested with mocked Windows output. The runner now aborts if a contextual placement overlay fails to appear after selection, before trying other ground points. Those revisions have no further live validation. The player reports that entering first person and zooming back out aligns avatar facing to the camera. That is a possible reset for facing or pointer-state issues. Its effect on automated slot selection remains untested, and it does not guarantee identical spawn position or camera framing.

**Decision:** Stage 1.5 does not yet reliably place units without manual alignment. It can generate supported or fallback proposals, automatically improve one measured framing score, and abstain safely. A later approved validation should isolate reliable slot selection and look for the first visible ghost before evaluating placement correction. The default command remains offline. The two authorized live attempts are complete.

[Offline evidence](diagnostics/stage-1-5-offline.json) · [F8 drill](diagnostics/stage-1-5-1795809333554002100.json) · [Focus drill](diagnostics/stage-1-5-1795809371047628800.json) · [Match 1 framing](diagnostics/stage-1-5-1795809458672837300.json) · [Match 1 continuation](diagnostics/stage-1-5-1795809537367145300.json) · [Match 2 trial](diagnostics/stage-1-5-1795809664102309400.json) · [Match 2 preview sample](diagnostics/placement-preview-1795809689000190000.jpg)

Run the read-only benchmark with the existing screenshots and recording in place.

```powershell
.\.venv312\Scripts\python.exe -m tools.placement_trial
```

## Automatic ground-plane registration experiment

The offline prototype uses an existing reference minimap calibration and estimates a pixel-space transform from that reference image into the current frame. It composes the two transforms with explicit scale factors for both viewports. It does not need screen landmarks clicked in the current frame. The original six Match A labels fitted the reference calibration. Three Match B annotations were reserved for scoring. No Match B annotation entered feature matching, road fitting, or selection. The algorithm uses the image pixels around visible road features.

SIFT and ORB were matched with reciprocal nearest-neighbor ratio filtering and a RANSAC homography. The screen mask removes the HUD and a conservative area around the camera-follow avatar. A stricter mask limits feature centers to the road vicinity and suppresses vivid and bright effects. Those masks are heuristic. Enemy and unit silhouettes can still obscure the road or enter descriptors. The selected fit instead uses static road centerlines, found by sampling opposite road edges in the projected route corridor. A robust fit uses line consensus and tests overlap with the current road mask. A separate initialization from road silhouettes provides corroboration. The selector withholds feature-only fits and sparse, contradictory, or degenerate road fits. [OpenCV feature tracking reference](https://docs.opencv.org/4.13.0/dc/d16/tutorial_akaze_tracking.html)

| Method, clean wide-view A → B | Inliers / candidates | Held-out RMS | Maximum |
| --- | ---: | ---: | ---: |
| Manual Match A calibration applied directly to B | — | 64.11 px | 80.62 px |
| Manual independent Match B calibration | — | 2.11 px | 3.34 px |
| Unmasked SIFT | 902 / 1,073 keypoints | 64.08 px | 80.58 px |
| Unmasked ORB | 698 / 743 keypoints | 64.09 px | 80.58 px |
| HUD/avatar-masked SIFT | 23 / 40 keypoints | 25.47 px | 42.28 px |
| HUD/avatar-masked ORB seed | 219 / 331 keypoints | 7.92 px | 11.35 px |
| **Selected ORB-seeded road segments** | **5 / 6 road segments** | **5.74 px** | **7.15 px** |
| Road-silhouette initialization and segment fit | 5 / 6 road segments | 5.15 px | 8.55 px |

Inlier counts measure feature pairs or distinct road segments. They are separate from the three held-out evaluation landmarks. Unmasked transforms were close to identity despite hundreds of inliers, consistent with matching stationary HUD and minimap graphics. The strict road features yielded too few SIFT matches and too little spatial coverage for ORB. Automatic intersections recovered four matched bends, too few for a robust corner-only fit. The installed OpenCV 5.1.0 build exposes SIFT and ORB. It does not expose AKAZE.

The selected method accepted the clean wide-view pair. It withheld transforms on the earlier exploratory pair, a default-zoom frame, and a deliberately road-occluded frame. The earlier pair illustrates the risk of trusting the seed. Masked ORB reported **192/305 inliers** while missing by **50.55 px RMS and 74.50 px max**. The default-zoom inliers were clustered, and occluding the road broke silhouette agreement. Two of the three clean-pair holdouts were outside the measured road-segment support hull, so the result does not certify placement beyond that support.

An overhead road-only simulation based on the recorded minimap recovered **11/11 segments**, with **0.39 px RMS and 0.61 px max** at three separate ground points. This tests the geometry approach under a known small transform and clear path coverage. The default Roblox reference camera clamps pitch, suggesting a near-overhead endpoint could improve road visibility. That endpoint and its coverage remain unverified in Anime Adventures. The recorded `O` endpoint alone left substantial pose and spawn differences. No camera input was sent during this experiment. [Roblox reference camera pitch implementation](https://github.com/Roblox/avatar/blob/main/ReferenceBodyCreator/StarterPlayerScripts/PlayerModule/CameraModule/BaseCamera.lua)

**Decision:** Dynamic registration can correct a substantial error on a supported wide view. One accepted real pair, the rejection cases, and the limited support area are insufficient to certify reliable unit placement. Keep the experiment offline and use the road-and-support gates before attempting any later validation. The new checks and existing suite passed **65 tests**.

[Annotated projection](stage_1_evidence/automatic-registration.png) · [Full benchmark and matrices](stage_1_evidence/automatic-registration.json)

Reproduce from the project directory with the saved calibration images in place.

```powershell
.\.venv312\Scripts\python.exe -m tools.compare_registration
```

## Fresh-spawn baseline after the reference clarification

I captured two new Act 2 Normal matches at 1920×1080, first before any movement or camera input and then after `O` taps to the zoom-out limit. The player reported leaving all movement and other camera controls untouched. The original references were excluded from the pose and character-position checks. The clean Match B pre-match minimap supplied the nine ground-road centerline coordinates. A desktop notification covered the minimap in Match A. The feet and tracked road corners remained clear, and that minimap was not used in the fit.

**The character ground positions do not match in the images.** I mapped each avatar’s estimated foot contact into the same ground coordinates using separately fitted homographies. The estimates differ by **8.6 px on the normalized 256×256 minimap**. A separate check mapped four nearby road bends directly from B into A without using the minimap. That put the two foot estimates about **89 screen px apart** in the Match A view. The screen-centered avatars alone would have hidden this difference. These are image-based ground estimates. They indicate distinct road-relative positions and leave the cause of the differing initial spawns unverified.

Six path bends trained each view’s models. Three bends were held out. Match A → B uses the original A fit without refitting it to B.

| Model | Match A held-out RMS / max | Match B own fit RMS / max | A → B RMS / max |
| --- | ---: | ---: | ---: |
| Affine | 50.6 / 60.4 px | 52.0 / 64.4 px | 90.1 / 134.0 px |
| Homography | 3.4 / 5.1 px | 2.1 / 3.3 px | 64.1 / 80.6 px |

**Placement decision:** The within-view homography is promising, but there is no verified shared-spawn baseline. The cross-match error includes a ground-position mismatch and cannot be attributed solely to camera rotation. Keep the above fits as evidence only. Before testing camera repeatability again, capture the untouched spawn in a candidate second match and use the nearby foreground bends to verify the avatar’s road-relative position. Proceed with the `O`-only camera comparison once the position matches. That keeps the test independent of player movement.

[Road-aligned avatar comparison](stage_1_evidence/camera-clean-spawn-comparison.png) · [Fresh Match A landmarks](stage_1_evidence/camera-clean-a-landmarks.png) · [Fresh Match B landmarks](stage_1_evidence/camera-clean-b-landmarks.png) · [Clean measurement data](stage_1_evidence/camera-clean-baseline.json)

## Pre-match cache and live camera trial

- The app caches the first ordered pre-match route for the current match. During combat it refreshes unit and enemy markers independently, retaining the pre-match route and its spawn and base. The route survives brief unknown or loading frames. At a new match boundary the app clears it. When combat starts without a successful pre-match route, the minimap shows markers without a route. If the minimap bounds no longer match the cached layout, the app shows current markers without the cached route.
- The updated pipeline replayed all **626** recorded frames. It showed an ordered cached route on **349/349 active frames**, compared with **8/349** previously. Counts measure availability of the pre-match route while combat is visible. The prior hand-trace accuracy measurements still apply to the route itself. The full regression suite passed **62 tests**.
- Entry after **Play → Regular Stages** uses the cyan-lit portal marked **Empty**. Start Planet Greenie Act 2 Normal and keep the avatar at spawn and the client at the same resolution. A live `O` tap moved the camera out. Use brief taps until two additional taps leave the view unchanged. Roblox documents `I` and `O` as the default inward and outward controls, and its reference camera input samples key-down state. A counted tap therefore has no established fixed zoom increment in this experience. The endpoint does not account for camera yaw, pitch, or framing. [Default controls](https://github.com/Roblox/creator-docs/blob/main/content/en-us/includes/default-bindings.md) · [Reference camera input](https://github.com/Roblox/resources/blob/main/experiences/ReferenceBodyCreator/StarterPlayerScripts/PlayerModule/CameraModule/CameraInput.lua)

### Exploratory 1920×1080 landmark error

The map coordinates came from a clear pre-match map in the recorded Act 2 session. It supplied path geometry only. I manually marked the matching nine ground-level path bends in Match A and Match B. The points are where the two track centerlines intersect. Six points fitted the models in Match A, and points **7–9** were held out. Match B reused the Match A matrices with no refit. The avatar's ground position was not independently verified at both captures, so the displacement cannot be isolated to camera rotation. Pixels are approximate because the image centers were marked manually.

| Model | Match A training RMS | Match A held-out RMS / max | Match B zoom-only RMS / max |
| --- | ---: | ---: | ---: |
| Affine | 32.2 px | 49.4 / 59.1 px | 80.3 / 94.8 px |
| Homography | 2.1 px | 3.8 / 4.8 px | 66.6 / 83.0 px |

**Placement decision:** The homography is promising on the calibrated view. The exploratory cross-match error is larger than the width of some visible path segments. The zoom-limit procedure alone did not establish reliable placement. The profile is an audit artifact. Verify the character’s ground position and camera pose on fresh captures before relying on a projection.

To reproduce the framing, use the same spawn and viewport, return to the `O` endpoint, and align the foreground right bend (point 1, about 44% across and 58% down) and far-left bend (point 4, about 33% across and 30% down) with small right-button drags. Then compare previously unused points: the foreground left bend, bottom of the small rear step, and turn onto the long right-hand straight. If using the diagnostic app to fit a new view, select ground-level centerline bends spread across near and far parts of the track. Reserve points 7–9 for measurement and keep them out of the alignment.

[Match A landmark guide](stage_1_evidence/camera-match-a-landmarks.png) · [Match B landmark guide](stage_1_evidence/camera-match-b-landmarks.png) · [Numeric measurements](stage_1_evidence/camera-calibration-measurements.json) · [Match A profile](profiles/planet-greenie-max-o-audit.json) · [Cached-route replay](diagnostics/live-regression/cached-route-replay.json)

## Recording and verification

I inspected session `20261127-023124-31f566`, including its game-state transitions, HUD, placement cursor and upgrade controls. The diagnostic application saved 626 screenshots from about 4.8 to 142.7 seconds into the session. The recording contains lobby, stage selection, World Skip, start, loading, pre-match, Waves 1–6, a successful manual placement and the upgrade panel. It ends during Wave 6.

The fixed pipeline replayed all **626 frames** in **47.67 seconds** with the normal temporal confirmation settings. The full automated suite returned **61 passed, 0 failed** in 9.72 seconds, including **31 manually labeled recording frames**. Core frame checks recompute detections from the pixels and the recorded cursor. They do not reuse the original recognition results. Counts from the full replay describe detector output. Accuracy figures below use the manually labeled subset.

[Recording metadata](recordings/20261127-023124-31f566/session.jsonl) · [Regression labels](tests/recorded_session.json) · [Per-frame replay results](diagnostics/live-regression/pipeline-replay.json) · [Annotated gameplay evidence](stage_1_evidence/recorded-perception.png)

## Detector results

| Signal | Original recording metadata | Fixed result |
| --- | --- | --- |
| Currency | Matched 5/23 labeled balances. Some readings were stale, and other frames had no reading. | Matched 23/23 labeled balances. The replay returned a reading on all 349 active frames, including immediately after purchases. |
| Wave | Matched 10/22 labeled values. The old OCR sometimes lagged transitions. | Matched 22/22 labeled values across Waves 1–6. The replay returned a wave on all 349 active frames. The first visible Wave 6 digit, frame 532, is now recognized while it animates from pink to white. |
| Pre-match | The top-center vote was already recognized on settled frames. The adjoining start and loading screens often returned `UNKNOWN`. | All three labeled pre-match frames passed. The normal replay reported 58 confirmed pre-match frames, each with Yes and No button boxes. The new loading recognition and Wave 0 check keep the early load interval separate from active combat. |
| Skip Wave | Automatically enabled by the player. No positive prompt was observed in this recording. | Left outside this validation pass at the player's request. Existing static-fixture coverage remains in the suite. |
| Placement validity | The color probe was an isolated helper. The original recording exposed no placement predictions. | Matched all seven labeled placement cases, including an ambiguous preview over the hotbar. The live and replay paths now use the recorded or current cursor, contextual placement controls and local ring change against a recent baseline. The full replay emitted 114 preview detections, with 28 valid, 56 invalid and 30 unknown. |
| Upgrade panel | The original recording reported no upgrade-panel overlays. Its OCR region missed the visible controls. | The fixed replay reported 90 panel detections. All labeled open and closed checks passed. The detector checks visible panel controls even when the recording’s chat mask hides the upper panel. |
| Auto-upgrade | No status in the original metadata. | Matched 8/8 labeled statuses. The replay reported 42 `Off` and 48 `Max` frames, including the visible change at frame 526. The recording never displayed a sustained `On` state. A fresh status-region OCR fallback exists, with live verification pending. |

The new HUD reader reads the yen balance on its own line and ignores floating gain or spend amounts. The wave reader uses the current digit and health-bar layout, including the part of the wave label left visible by this recording’s chat mask. For example, frame 351 showed **1,800 yen and Wave 3**, while the old metadata showed **1,200 and Wave 2**. Frames 524, 526 and 528 showed **5,119 → 3,167 → 19 yen**, while all three original rows still showed **3,575**.

The full replay returned 50 `UNKNOWN` frames, concentrated in fades, scene transitions and one-frame confirmation boundaries. The labeled state assertions passed. Full replay output counts and the labeled results measure different things.

## Earlier minimap path measurements

The earlier hand-trace audit remains useful for clear fixtures. On the 256×256 Planet Greenie minimap, **99.77%** of the pre-match manual centerline and **97.78%** of the active-match manual centerline fell within four minimap pixels of the extracted route. One inferred bridge cut across an obscured corner.

Before the cache change, the session yielded an ordered route on **58/58 confirmed pre-match frames** and **8/349 active frames**. Enemy markers obscured the green line and sometimes caused the spawn template to match a bend. This explains the decision to reconstruct before combat and refresh markers separately.

[Earlier pre-match annotation](stage_1_evidence/betterroundstartui-path-audit.png) · [Earlier active-match annotation](stage_1_evidence/duringround-path-audit.png)

Earlier synthetic checks at 1920×1080 gave sub-millipixel held-out RMS for both solvers. Shifting one of two held-out landmarks by 20 px produced **14.14 px RMS** and **20.00 px maximum error**. The live measurements above determine current readiness.

## Fastest real-match calibration

You only need **one still per match**. Match A takes six landmark pairs. Match B takes **two clicks** for the default two holdouts.

1. Enter **Planet Greenie Act 2 Normal** manually through **Play → Regular Stages → the cyan portal marked Empty**. Before combat, close chat and use a wider, more overhead view that shows at least six clearly identifiable ground-level path bends. Keep the character at the spawn position. Capture a clean still with the first command below. Note the camera angle and zoom so you can repeat them. The recording’s existing view has partial occlusion and a broad chat mask, so a clean still gives you a better landmark set.
2. Open the still in the diagnostic app with the **Match A** commands below. Select **Calibrate camera**. On each pair, click the center of a path bend on the minimap, then the same center on the ground in the client image. Use four spread training pairs and two holdout pairs last. Fit affine and homography using the same clicks. Choose the model with lower holdout error, set its camera label to `match-a`, click **Use calibration**, set the Chapter field to `Planet Greenie`, and click **Save profile**.
3. Re-enter Act 2 at the same viewport size. Keep the character in the same spot and reproduce zoom, yaw, and pitch. Use the first command again to save a still. Run the **Match B** commands. The check marks the two saved landmarks on the minimap. Click their corresponding ground points in the right image in numbered order. The window displays held-out RMS and maximum error. It saves the pixel measurement and per-landmark errors to `diagnostics/camera-check-*.json`.

From a normal Windows PowerShell terminal, capture a still and return focus to Roblox within 15 seconds. Run this once per match with chat closed.

```powershell
Set-Location -LiteralPath 'C:\Users\supri\OneDrive\Desktop\AnimeAdventures'
.\.venv312\Scripts\python.exe -m src.capture --seconds 15 --interval 0.3
```

**Match A**

```powershell
$folder = Get-ChildItem diagnostics -Directory -Filter 'capture-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$shot = (Get-ChildItem -LiteralPath $folder.FullName -Filter '*.png' | Select-Object -First 1).FullName
.\launch.bat --image $shot
```

**Match B** — run after the second still is saved.

```powershell
$folder = Get-ChildItem diagnostics -Directory -Filter 'capture-*' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
$shot = (Get-ChildItem -LiteralPath $folder.FullName -Filter '*.png' | Select-Object -First 1).FullName
.\.venv312\Scripts\python.exe -m tools.camera_check $shot
```

If you want to fill the remaining `Auto: On` evidence during either run, capture a brief upgrade-panel clip while the chosen unit is below max and the account cannot afford the remaining upgrades. That gives the label time to stay visible. Both recording and calibration can be done with manual controls only.

## Remaining limitations and rerun commands

- The wave glyph atlas covers 0–6, and the fast HUD geometry was validated in one live match at 1920×1080. Higher waves, lower base health, other layouts, different client sizes and other maps require evidence. Local OCR can provide a fallback on suitable frames.
- The placement probe acts on a cursor-local indication and a registered prior image. Occlusion, motion, HUD overlap or mixed colors can yield `unknown`. A valid color signals the game’s preview. It does not establish that a click placed a unit.
- The recording ended mid-match, so victory, rewards and post-match navigation still lack confirmation from this session. Session recording and offline reprocessing work. The recorder currently stores cursor positions and diagnostic events rather than manual action keys.
- A fresh camera screenshot needs the current viewport and identifiable landmarks. The checker rejects a viewport mismatch. Match B should use the same act and camera pose as match A.

```powershell
.\launch.bat
.\.venv312\Scripts\python.exe -m pytest -q
.\.venv312\Scripts\python.exe -m tools.replay_session recordings\20261127-023124-31f566 --output diagnostics\live-regression\pipeline-replay.json
```

For a fresh installation with 64-bit Python 3.12 and Tcl/Tk, run ` .\install.bat ` before launching. To replay interactively, choose **Load replay** and open the session folder. Press **F8** to stop a live perception or recording run.
