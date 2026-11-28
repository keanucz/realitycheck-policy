# Reality Check policy: team "robot go brrrr" (camera-only, combined specialists)

A camera-only policy for the Reality Check hackathon, started from the organisers' `starter/`.

Entry point (manifest.json): `experiments.astra_act_pocket.small_nut:SmallNutPolicy`.
Source: tika/realitycheck release `jooncodex-m24-pocket-ae63018` (branch `jooncodex/astra-act-pocket`, commit ae63018),
code unchanged from that release.

- `policy/rc_v1/`: the frozen team base policy (`natalie/cand-1948` at 07c6646, plus a four-line planner change in
  `hidden_stack.py`). Two small YOLO models find the parts and the fixture's seats; the calibrated wrist camera
  turns pixels into 3D; a staged pick-and-place moves the arm under the UR12e safety limits.
- `experiments/astra_act_pocket/`: the combined entry and its specialists. Class chain:
  SmallNutPolicy -> StandPosePolicy -> LeanStackPolicy -> RegisteredStackPolicy -> GoalStackPolicy -> StackPolicy -> CombinedPolicy
  -> PocketPolicy -> NataliePolicyV1.
- `experiments/astra_act_ring/`, `experiments/astra_act/`: the washer-onto-bolt ACT student and its survey camera.
- `policy/rc_v1/assets/robot.xml`, `experiments/astra_act/assets/robot.xml`: the UR12e + Robotiq 2F-140 kinematic
  model with meshes removed (UR10e/UR12e description: BSD-3-Clause, `LICENSE-UR12e`; 2F-140 MJCF: BSD-2-Clause,
  `LICENSE-2F140`).
- `rc_sdk/`, `scripts/`: unchanged from the organisers' starter.

## Routing

- Washer onto a standing bolt (ring instructions): the ACT student, action chunks.
- `bolt_and_nut_to_fixture`: the gentle M30 nut pocket controller.
- An explicitly named M36 nut or pocket: the M36 pocket controller.
- An explicitly named M24 nut or pocket: the M24 pocket controller.
- Washer over a bore then bolt through it (M24, M30, or the matching bore read from the goal images): the
  two-stage stack controller with wrist registration and the leaning-bolt detector.
- M16 bolt standing in the tray: wrist silhouette check and a higher release.
- Everything else: the base policy. After the last goal it sends its idle command in chunks of 16.

## Weights

Mounted at `/weights` (`RC_WEIGHTS_DIR`), 14 files, about 42 MB, all read from that one folder:

    rc_v1/part_seg.pt  rc_v1/fixture_pose.pt        base detectors (Ultralytics YOLO11 fine-tunes, AGPL-3.0)
    m24_pose.pt  m30_pose.pt  m36_pose.pt           nut pocket controllers
    act.pt  ring_act.pt  wrist.pt  size.npz  landmarks.npz  inference.json    ring and tray ACT student
    stack_pose.npz  stack_goal.npz  face_scan.npz   stack controller, goal reader, leaning-bolt detector

Requires torch, torchvision, ultralytics, opencv, numpy, scipy, Pillow, mujoco. No network access at run time.

## Check

    python3 scripts/selftest.py --weights /path/to/weights
