# Reality Check Hackathon — PoseFit Modular Policy Handoff

> **Audience:** A fresh cloud agent picking up work on `tika/realitycheck`.  
> **Active branch (source of truth):** `origin/tikadevin/posefit-integrated` (commit `2657e1c`)  
> **Target to beat:** **91.87** weighted 6-task score (leaderboard leader as of Sat 2026-11-28 22:28 GMT; hackathon ends ~Sun 12:30 GMT). Top 3 run **unchanged** on the physical UR12e arm in the Sunday final.

---

## 1. Project & Benchmark Overview

**Reality Check** is a 6-task robotic manipulation benchmark on a **UR12e arm + Robotiq 2F-140 gripper** in MuJoCo 4.0.1 (`tabletop.py`), with a real-arm final on Sunday.

### Observation / Action Contract (`rc_sdk/contract.py`)
- **Input (`obs` at 20 Hz, 1,200-step = 60 s budget per repetition; robot resets to `HOME_Q` between repetitions):**
  - `task_id`: `"bolt_to_tray"`, `"bolt_and_nut_to_fixture"`, or `"1"`–`"4"` (hidden tasks)
  - `instruction`: plain-English instruction
  - `images`: 3 live `640x360` RGB frames (`wrist`, `left`, `right`) — **no depth**, no segmentation masks
  - `goal`: 3 rendered `640x360` RGB frames showing the finished scene for that exact repetition
  - `robot`: 6 `joint_positions` (rad), 6 `joint_velocities` (rad/s), `gripper_opening` (`0.0` closed → `1.0` open), `palm_pose`
- **Output (`Policy.act(obs)`):**
  - Single `joint_delta` (6 floats each clamped to `±0.05 rad` + `gripper` in `[0, 1]`) **or** an `action_chunk` of **1–16** such steps.
- **Submission format:**
  - Public GitHub repo with `manifest.json` pointing `"entry_point"` to a Python `Policy` subclass (e.g. `policy.posefit_policy:PoseFitPolicy`).
  - Public, ungated Hugging Face repo mounted read-only at `/weights`.
  - **No network or package installs at judging time** — must use only packages in `~/repos/reality-check-practice/runtime/locks/requirements.amd64.txt` (includes `torch`, `torchvision`, `ultralytics`, `mujoco`, `opencv`, `scipy`, `numpy`, `mink`, `open3d`, `onnxruntime-gpu`).
  - Must pass `python3 scripts/selftest.py --weights DIR`.

### Official Scoring Formula (`rc_engine/score.py`)
$$\text{Total} = \frac{P1 + P2 + 1.5(H1 + H2 + H3 + H4)}{8}$$
- **Public tasks (12.5% each = 25%):** `P1`, `P2`
- **Hidden tasks (18.75% each = 75%):** `H1`, `H2`, `H3`, `H4`
- **Per-repetition score:**
  - **Completed:** $70 + Q \times (5 + 10 \log_2(T / t))$ where $T=1200$, $t=$ steps used, $Q \in [0, 1]$ is worst finish-quality across goals. No hard cap (fast 1-part runs score >100; fast 2-part runs score ~88–95).
  - **Incomplete:** capped `< 15`.
  - **Instant zero:** placing a decoy/clutter part in any goal seat, or a goal part in the wrong seat, zeroes the repetition.
  - **Hold + release:** parts must be released (not touching gripper), at rest, within pose tolerances, and in order if `ordered: true`.

### The 6 Tasks (Verified Against `tabletop.py` `_check_stacks` & `goal_measures`)
1. **P1 — `bolt_to_tray`** (12.5%): Even seeds = M30×100 bolt (lying, leaning, or standing); odd seeds = M33 washer → tray (any pose).
2. **P2 — `bolt_and_nut_to_fixture`** (12.5%): M16×50 bolt → `bore_m16` (20 mm) + M30 nut → `hex_m30` (51 mm), with M24×70 decoy bolt + washer clutter (`spawn_swap` on odd seeds).
3. **H1 — Washer-then-bolt stack (`h1_washer_bolt_stack.json`)** (18.75%): `ordered: true`; place M33 washer flat over `bore_m30` (`<= 5 mm`), then insert M30×100 bolt through the washer so head rests on it.
4. **H2 — Ring toss (`h2_washer_on_bolt.json`)** (18.75%): M30×100 bolt starts standing on head; drop M33 washer around shank without tipping (`UPRIGHT_TILT = 10°`) or nudging `> 30 mm` (`ON_BASE_DRIFT`).
5. **H3 — Stand bolt upright in tray (`h3_stand_bolt_tray.json`)** (18.75%): Pick up M30×100 bolt and stand it vertically on its head (shank up, within `10°` of vertical) inside the tray.
6. **H4 — Unused kit + size-matching / decoys (`h1_m24_and_m36.json`)** (18.75%): M24×70 bolt → `bore_m24` (28 mm) + M36 nut → `hex_m36` (60 mm), with M16 decoy bolt, `spawn_swap`, and washer clutter.

Key verified `tabletop.py` tolerances: `UPRIGHT_TILT = 10°`, `WASHER_CENTRE_TOL = 5 mm`, `ON_BASE_DRIFT = 30 mm`, `FACE_HEIGHT_TOL = 2 mm`, `BOLT_HEIGHT_TOL = 3 mm`, `BOLT_AXIS_MIN_TOL = 3 mm`, `BOLT_AXIS_SLACK = 0.5 mm`, `NUT_CENTRE_SLACK = 1 mm`, `NUT_YAW_SLACK = 1°`.

---

## 2. Architecture & General Thesis

Instead of training an end-to-end VLA from scratch, we treat the benchmark as **known-geometry 3D state estimation + scripted manipulation**:
1. **Wrist-camera survey + exact FK (`wrist_survey.py`):** Side cameras jitter up to `±15 mm / ±1.5°` every episode, causing 20–50 mm table projection errors. The wrist camera is bolted to the UR12e wrist, so forward kinematics gives its exact 3D pose with zero jitter. A 23-step safe 3-viewpoint overhead sweep (`home`, `fwd_right`, `fwd_left`) brings the entire fixture and every part into view.
2. **Fixture pose & all 7 seats (`wrist_survey.py`):** Cyan HSV segmentation (`0.9991` IoU) + 3D fixture mesh silhouette alignment recovers fixture `(x, y, yaw)` to **0.24 mm / 0.04°** median and all 7 seat coordinates to **0.26 mm median / 0.54 mm max**.
3. **Offline RGB part masks (`rgb_perception.py`):** Lightweight **6.07 MB** `yolo11n-seg@960` trained on Modal GPUs (`106 ms` CPU/frame) predicts per-part masks, part classes, and resting states (`lying`, `leaning`, `standing`, `flat`, `edge`).
4. **Known-mesh 3D pose fitting (`real_fit.py` + `wrist_survey.py`):** Slides/rotates the known CAD convex hulls against the 2D masks from exact wrist FK to recover `(x, y, yaw)` and resting state to **~0.5–1.6 mm**.
5. **Task routing & generalised safety-boxed controller (`task_router.py` + `general_controller.py`):** Routes `instruction` + `goal` + detected parts + fitted seats to ordered `RoutedGoal`s and executes grasp, knock-flat (for leaning/on-edge parts), bore insertion, hex nut seating, washer+bolt stack, ring toss, and upright standing with PR #22 safety-box limits (`0` protective stops).

---

## 3. Current Status & Verified Numbers

All 3 Wave-1 parallel tracks (**Track A** wrist survey, **Track B** RGB perception, **Track C** 6-task controller + router) finished and are **merged into `origin/tikadevin/posefit-integrated` (`2657e1c`)**.

### Single-Seed Live Runs (`offline_rgb`, Seed 101 — Zero Perception Shortcuts)
All 6 runs are recorded and viewable in the **Visual Run Inspector** (`experiments/posefit/harness/server.py`, port `8765`):

| Task | Pattern | Seed 101 (`offline_rgb`) | Steps |
|---|---|---|---|
| **P1** | Part to Tray (`bolt_to_tray`) | **PASS 94.6** | 309 |
| **P2** | Bolt & Nut to Fixture (`bolt_and_nut_to_fixture`) | **PASS 76.2** | 593 |
| **H1** | Washer-then-Bolt Stack (`bore_m30`, ordered) | **PASS 85.8** | 427 |
| **H2** | Ring Toss (M33 washer onto standing M30 bolt) | **PASS 70.7** | 195 |
| **H3** | Stand Bolt Upright in Tray (`pose: standing`) | **PASS 87.6** | 501 |
| **H4** | Unused Kit (M24 bolt + M36 nut + decoys) | **PASS 81.9** | 422 |
| **Weighted 6-task** | `(P1 + P2 + 1.5*(H1+H2+H3+H4)) / 8` | **82.5 pts** | **6/6 PASS** |

### Multi-Seed Benchmark (`offline_rgb`, Seeds 100–103 × 6 Tasks = 24 Episodes)
| Task | Pass Rate | Mean Score | Observed Failure Modes |
|---|---|---|---|
| **P1** (`bolt_to_tray`) | **4/4 (100%)** | **98.0** | None (s100 101.9, s101 94.6, s102 101.1, s103 94.4) |
| **P2** (`bolt_and_nut_to_fixture`) | **1/4 (25%)** | **21.4** | s100 (`done`), s102 (`small_bolt_insert`), s103 (on-edge nut missed by YOLO) |
| **H1** (`h1_washer_bolt_stack`) | **3/4 (75%)** | **59.8** | s100 (`done` — bolt turn/insert) |
| **H2** (`h2_washer_on_bolt`) | **4/4 (100%)** | **80.2** | None (s100 87.4, s101 74.8, s102 78.3, s103 80.4) |
| **H3** (`h3_stand_bolt_tray`) | **4/4 (100%)** | **84.5** | None (s100 82.1, s101 87.6, s102 81.3, s103 87.0) |
| **H4** (`h1_m24_and_m36`) | **2/4 (50%)** | **40.6** | s100 (`target_nut_grasp`), s102 (`done`) |
| **Weighted 6-task** | **18/24 (75%)** | **64.62** | All 6 failures are in P2 / H4 / H1-s100 |

### What Is Still NOT Done (Honest Caveats)
1. **Controller still reads `env.part_pose` / `env.bolt_points` during mid-air transit/insertion:** `offline_rgb` has **zero perception shortcuts** (no MuJoCo seg masks, no camera cheat, no fixture cheat, no non-flat fallback), **but** `GeneralController` still queries `env` mid-episode. `policy/posefit_policy.py` is still a shell — it needs an `OfflineEnvAdapter` (standalone UR12e FK from `obs["robot"]` + rigid held-part tracking from grasp pose) so it runs 100% from `obs` dicts only.
2. **Perception v1 was trained on `home` + side cameras only:** Because Track A and Track B ran in parallel, Track B v1 (`yolo11n-seg@960`) did not train on Track A's higher `fwd_right` / `fwd_left` survey views. This caused `P2 s103` to miss the small on-edge `nut_m30` and occasionally confused `nut_m30` as `nut_m24` at survey height.
3. **Controller misses & speed (`64.62 → 92+`):** Fixing the 5 controller misses (`P2 s100/s102`, `H1 s100`, `H4 s100/s102`) and trimming step counts + tightening placement quality `Q` is what bridges `64.62 → 92+`.
4. **Weights not yet uploaded to Hugging Face `/weights`**, and final `manifest.json` + `scripts/selftest.py` end-to-end check not yet completed.

---

## 4. Where Everything Lives (Access Map)

### Git Repository & Branches (`tika/realitycheck`)
- **Primary branch (start here):** `origin/tikadevin/posefit-integrated` (commit `2657e1c`)
- **Component branches (already merged into `posefit-integrated`):**
  - `origin/tikadevin/track-a-wrist-survey` (`1961019`)
  - `origin/tikadevin/track-b-rgb-perception` (`4d4114d`)
  - `origin/tikadevin/track-c-6task-controller` (`f9db020`)
- **Teammate reference branches:** `origin/keanu/perception` (PR #14), `origin/keanu/insertion-skill` (PR #21), PR #22 (safety box `60b22aca` limits).
- **Coordination bus:** Read `AGENTS.md` and `coord/PROTOCOL.md` before touching shared files (`coord/hm devin inbox`). Never print `coord/.topic` or `coord/.tokens`.

### Key Files on `tikadevin/posefit-integrated`
- `experiments/posefit/FIRST_PRINCIPLES.md` — Architecture doc, noise tolerance, real-render benchmarks, and **Section 7b: Sim-to-Real Insurance**.
- `experiments/posefit/wrist_survey.py` — `WristFK`, 23-step `run_wrist_survey`, cyan HSV `estimate_fixture_pose`, `RGBMaskProvider` (with shape-family fallback), `estimate_parts` (now includes `lying`, `standing`, `leaning` for all bolt sizes + `flat`, `on_edge` for nuts).
- `experiments/posefit/rgb_perception.py` — `RGBPerception` (`yolo11n-seg@960`), `detect_fixture_hsv`, `PartDetection`, `PerceptionResult`.
- `experiments/posefit/gen_rgb_data.py`, `train_rgb_modal.py`, `eval_rgb_perception.py` — Track B dataset generation, Modal GPU training, and held-out eval scripts.
- `experiments/posefit/real_fit.py` — Known-mesh 3D convex-hull silhouette fitter (`fit_part`).
- `experiments/posefit/task_router.py` — Instruction + detected-parts + seat router (`route_task_detailed`, handles ordered washer+bolt stacks, ring toss, standing bolts, decoys).
- `experiments/posefit/general_controller.py` — 6-task safety-boxed controller (`FLANGE_SPEED_CAP = 0.45 m/s`, `_bolt_to_hole`, `_nut_to_pocket`, `_washer_to_seat`, `_washer_on_standing_bolt`, `_stand_bolt_in_tray`, `_lay_down_bolt`, `_lay_down_nut`).
- `experiments/posefit/hidden_proxies/` — Exact local hidden-pattern JSONs:
  - `h1_washer_bolt_stack.json`
  - `h2_washer_on_bolt.json`
  - `h3_stand_bolt_tray.json`
  - `h1_m24_and_m36.json`
- `experiments/posefit/harness/record.py` & `server.py` — Visual Run Inspector (records 3-cam annotated MP4s + perception crops + stage timeline + 6-task weighted scoreboard + shortcut badges).
- `policy/posefit_policy.py` — Submission `Policy` shell (enforces `MAX_CHUNK = 16` and `0.05 rad` clamp; ready to wire with `OfflineEnvAdapter`).

### Modal GPU Volume & Credentials
- **Access:** We have **32 parallel GPUs** on Modal (`L40S` / `A100`).
- **Volume:** `rc-workspace`
- **Trained weights on Modal:**
  - Best v1 model (5.8 MB, `yolo11n-seg@960`): `/track_b_rgb_perception/models/yolo11n-seg_img960_mr4/best.pt`
  - Also saved: `/track_b_rgb_perception/models/yolo11n-seg/best.pt` (6.03 MB) and `yolo11s-seg/best.pt` (20.51 MB).
- **CRITICAL SECRET GOTCHA:** In org secrets, `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` are **swapped** (`MODAL_TOKEN_ID` starts with `as-` and `MODAL_TOKEN_SECRET` starts with `ak-`). Bind them swapped when invoking Modal:
  ```bash
  # In tool env: MODAL_TOKEN_ID="secret:org:MODAL_TOKEN_SECRET", MODAL_TOKEN_SECRET="secret:org:MODAL_TOKEN_ID"
  modal volume get rc-workspace /track_b_rgb_perception/models/yolo11n-seg_img960_mr4/best.pt experiments/posefit/weights/rgb_seg_best.pt --force
  ```

### Contestant Pack & Environment Setup Gotchas
- **Contestant pack:** `reality-check-contestant-pack.zip` (pack `f864e36a`, unpacked to `~/repos/reality-check-practice`).
- **Rendering:** Must install `libegl1` and set `MUJOCO_GL=egl` (`osmesa` fails).
- **Python venv:** `~/repos/reality-check-practice/engine/.venv` (`uv sync` inside `engine/`).
- **CRITICAL SEGFAULT GOTCHAS (solved — do not re-hit!):**
  1. Installing `ultralytics` pulls in `opencv-python` and `triton` (3.9.0). On a CPU VM, `triton` segfaults when imported after MuJoCo EGL initializes Mesa LLVM, and `opencv-python` conflicts with `opencv-python-headless`.
  2. **Fix:** After installing `ultralytics scipy modal`, immediately run:
     ```bash
     uv pip uninstall --python ~/repos/reality-check-practice/engine/.venv/bin/python opencv-python triton
     uv pip install --python ~/repos/reality-check-practice/engine/.venv/bin/python --force-reinstall opencv-python-headless==4.11.0.86
     ```
  3. Always `import torch` before `import mujoco`.
- **Visual Run Inspector:**
  ```bash
  ~/repos/reality-check-practice/engine/.venv/bin/python experiments/posefit/harness/server.py --port 8765
  ```

---

## 5. Immediate Next Steps (Recommended Parallel Plan to Beat 91.87)

Run these **3 independent tracks in parallel**, then integrate, upload `/weights` to Hugging Face, and submit:

1. **Track 1 — Survey-View & Sim-to-Real YOLO v2 (Modal 32 GPUs):**
   - Update `gen_rgb_data.py` to render **12–15k frames** (train seeds `>= 1000`, keep `100–199` strictly held out) from Track A's exact **3 wrist survey viewpoints** (`home`, `fwd_right`, `fwd_left`) + close-up pre-grasp views across all 6 tasks, oversampling **on-edge nuts** and **standing/leaning bolts**.
   - Train `yolo11n-seg@960` and `yolo11s-seg@960` in parallel on Modal with aggressive real-camera photometric/optical augmentations (white-balance/HSV jitter, exposure/gamma shifts, glare, blur, JPEG noise).
   - Add adaptive HSV + learned-YOLO fallback for fixture segmentation in `rgb_perception.py`.
   - Gate on held-out seeds `100–115` (clean + synthetic real-camera stress test) and verify `P2 s103` on-edge nut recall = 100%.

2. **Track 2 — Zero-Shortcut `OfflineEnvAdapter` + `policy/posefit_policy.py` + `selftest.py`:**
   - Build `experiments/posefit/offline_env.py` (`OfflineEnvAdapter`): standalone UR12e MuJoCo FK updated solely from `obs["robot"]`, 23-step wrist survey state machine, `RGBPerception` + `estimate_parts`, and **rigid held-part tracking** (`T_hand_part` recorded on grasp, analytical `part_pose` + `bolt_points` while held, 1-frame wrist re-fit after knock-flat).
   - Wire into `policy/posefit_policy.py` with 16-step transit `action_chunk`s (1–4 steps near grasp/insertion), update `manifest.json`, pass `scripts/selftest.py`, and run a 100% `obs`-only closed-loop 6-task eval.

3. **Track 3 — Controller Push (`64.62 → 92+`):**
   - Diagnose and fix all remaining misses on `P2` (`s100`, `s102`), `H1` (`s100` bolt turn), and `H4` (`s100` nut grasp, `s102`) across **12+ seeds per task (72+ episodes)** under both exact poses and `2 mm / 1°` noise.
   - Optimize step counts (trim survey from 23 → ~14–16 steps, trim transit/hold steps, verify `0` protective stops at `0.45 m/s` flange cap) and maximize placement quality `Q` (tighter washer centering on H1/H2, cleaner bore/hex seating) to exceed **91.87** weighted.

4. **Final Submission Gate:**
   - Merge Tracks 1–3, run 100% `obs`-only 6-task multi-seed eval (target **> 92.0** weighted, **0** protective stops, `< 60 s`/rep wall time).
   - Upload final weights (`rgb_seg_v2_best.pt`, ~6–20 MB) to a public, ungated Hugging Face repo.
   - Verify `scripts/selftest.py --weights DIR` passes cleanly and submit.
