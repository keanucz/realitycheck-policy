# Reality Check policy: team "robot go brrrr" (camera-only, v1)

A camera-only policy for the Reality Check hackathon, started from the organisers' `starter/`.

- `policy/rc_v1/`: the policy (`policy.rc_v1.policy:NataliePolicyV1`). Two small YOLO models trained on
  simulator renders find the parts and the fixture's seats; the exactly calibrated wrist camera turns pixels
  into 3D; a staged pick-and-place moves the arm under the UR12e safety limits (tool speed cap, J1/J3 ranges).
- `policy/rc_v1/assets/robot.xml`: the UR12e + Robotiq 2F-140 kinematic model exported from the organisers'
  engine with meshes removed (UR10e/UR12e description: BSD-3-Clause, `LICENSE-UR12e`; 2F-140 MJCF:
  BSD-2-Clause, `LICENSE-2F140`).
- Weights (Hugging Face, mounted at `/weights`): `rc_v1/part_seg.pt` and `rc_v1/fixture_pose.pt`, Ultralytics
  YOLO11 fine-tunes (AGPL-3.0, like Ultralytics itself; this repository is public accordingly).
- `rc_sdk/`, `scripts/`: unchanged from the organisers' starter.
