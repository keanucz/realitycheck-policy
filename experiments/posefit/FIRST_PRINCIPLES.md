# Reality Check from first principles

Written Sat 28 Nov 2026 by tika's Devin. Sources: the policy contract in this repo, `coord/CONTEXT.md` for task
facts, a literature pass weighted to the last six months, and one experiment (`proxy_fit.py`, section 5).
Each claim is marked **[ran]** (I ran it), **[repo]** (read in this repo), **[notes]** (team notes, not
re-checked by me) or **[opinion]**.

## 1. The core problem

The task is not a control problem. It is the estimation of about ten numbers.

- Everything in the scene is a known rigid shape: 3 bolts, 3 nuts, 1 washer, clutter, one fixture. **[notes]**
- Only the arm moves anything. Between our own actions the world is static.
- With true poses, a scripted controller already completes `bolt_and_nut_to_fixture` on 26 of 30 held-out
  seeds. **[repo: experiments/es/README.md]** The pipeline that works "about a fifth of the time" differs from
  that expert in one respect: where it thinks things are.
- The policy gets RGB only: 3 cameras at 640x360, 3 goal images, joints and palm pose. No depth. **[repo]**

So the whole problem is: from 3 RGB images, recover for each part *which part it is*, *how it is resting*,
and *(x, y, yaw)*; and for the fixture *(x, y, yaw)*. Then run the controller we already have.

**Opinion:** training any action-producing model (VLA, diffusion policy, distilled student) is the wrong tool
here. It relearns a controller we already own, and it hides the one thing we need to measure, pose error.

## 2. Do we need to split it into sections? Yes, five, with narrow interfaces

| # | Module | Input | Output | State |
|---|---|---|---|---|
| 1 | Find and outline | 3 images | per-part mask + coarse class | exists (YOLO) |
| 2 | Camera correction | image of the arm, joint angles | corrected side-camera pose | **missing, and it matters most** |
| 3 | Shape fit | masks, cameras, known meshes | class, resting state, (x, y, yaw) per part and fixture | **missing** |
| 4 | Goal table | task id / instruction, fixture pose | target pose per part | a lookup table; 6 tasks |
| 5 | Execute and verify | poses | joint deltas | exists (privileged expert); needs retries |

The value of the split: each module has a number we can measure against simulator truth (pose error in mm,
class accuracy, success given true poses). An end-to-end model gives only a success rate.

## 3. Why fitting shapes beats both YOLO-then-IK and a pose foundation model

- **Parts rest on a table.** A lying bolt has 3 unknowns, not 6. The resting states are a short list (lying,
  standing, leaning) that can be enumerated ahead of time from the mesh
  ([trimesh stable poses](https://trimesh.org/trimesh.poses.html)).
- **Symmetry removes more.** A bolt has no meaningful roll. A nut repeats every 60 degrees.
- **Fitting is also classification.** Fit every candidate shape and keep the best overlap. This matters because
  a wrong part in a seat scores the repetition 0 **[notes]**, and the parts are all grey and differ only by size.
- **Goal pose needs no vision.** Seats are fixed in the fixture frame, so target = fixture pose x seat offset.
  The goal images and instruction only choose part-to-seat. (Same relative-pose idea as
  [VerifLM, Nov 2026](https://arxiv.org/abs/2611.03268).)
- **A box centre is not a pose.** YOLO gives a pixel; grasping needs millimetres and an axis direction.
- **Foundation pose models are aimed at a harder problem than ours** (unknown object, unconstrained 6D) and
  are weakest on grey, symmetric, small parts. Details in section 6.

## 4. Opinionated plan

1. Shape fit as the estimator (section 5 shows it works in a proxy and costs under a second on CPU).
2. Treat side cameras as untrusted until corrected each episode from the arm's own outline; the arm's pose
   is known exactly from joint angles. Use the wrist camera as the metric sensor: look from home, move above
   the part, look again.
3. Use a small learned model only for masks and to pick the resting state, trained on simulator renders with
   exact labels. No large model is needed to produce labels: the simulator is the labeller.
4. Keep the existing expert as the controller. Add grasp verification from the gripper opening, and re-fit
   after every release.
5. Hidden tasks: write the seat table, author look-alike tasks locally, and measure.

## 5. What I ran

`proxy_fit.py`: a lying bolt (M16x50, M24x70, M30x100 built from a hex prism and a cylinder) on a table in
MuJoCo 4.0.1, cameras at 640x360. The observed mask comes from MuJoCo's renderer with a random 1-pixel
grow or shrink and edge speckle. The fit never calls a renderer: it projects the shape's convex pieces and
fills their hulls with OpenCV, then maximises mask overlap over (x, y, yaw). 24 random poses per row. **[ran]**

| Cameras used | Position error, mm (median / p90 / max) | Yaw error, deg (median / p90) | Head-tip flips | Right bolt chosen | Time per fit, s |
|---|---|---|---|---|---|
| one side camera, exact pose | 1.4 / 3.1 / 5.7 | 1.3 / 5.3 | 0 | 24/24 | 0.36 |
| two side cameras, exact pose | 1.0 / 1.7 / 3.0 | 1.0 / 3.2 | 0 | 24/24 | 0.80 |
| overhead (wrist-like) camera at 0.45 m | 0.6 / 1.5 / 2.9 | 0.6 / 2.3 | 0 | 24/24 | 0.37 |
| one side camera moved up to 15 mm and about 1.5 deg, not corrected | 25.9 / 61.7 / 76.3 | 1.5 / 4.9 | 0 | 23/24 | 0.34 |
| two side cameras moved, not corrected | 18.6 / 42.4 / 63.1 | 3.1 / 11.7 | 3 | 22/24 | 0.70 |
| one side camera moved, corrected from a fixed known box | 8.0 / 14.9 / 32.1 | 2.0 / 4.2 | 0 | 24/24 | 0.33 |
| two side cameras moved, corrected from a fixed known box | 4.5 / 7.8 / 10.0 | 1.7 / 2.8 | 0 | 24/24 | 0.71 |

What this shows:

- With a correct camera, three numbers per part are recoverable to 1 to 2 mm from outlines alone at this
  resolution, in well under a second on CPU, with no GPU and no OpenGL.
- Camera movement of the size the team notes report turns that into 2 to 6 cm. That alone would explain a
  one-in-five success rate. It is the first thing to fix.
- Correcting the camera from a fixed known body recovers most of it (4.5 mm median with two cameras). An
  overhead view with a known camera is better still.

What this does **not** show (limits of the proxy):

- It is not the real cell. Camera distances and fields of view are my guesses; bolt shapes are approximations.
- Masks are near-perfect. Real masks from YOLO or SAM on textured, lit images will be worse.
- One part, no clutter, no occlusion by the fixture or gripper, lying state only.
- The correction used a static box. In the real cell the reference would be the arm; untested.

## 5b. Real cell: how much pose error the expert tolerates **[ran]**

`noise_tolerance.py`, engine from the contestant pack, `bolt_and_nut_to_fixture`, seeds 100-123. Each part's
reported pose gets a constant offset (fixed length, random direction) and yaw error for the whole episode; the
engine scores with true poses. Seat positions were left exact, so this is part error relative to the fixture.

| Offset | Yaw error | Completed | Bolt seated | Nut seated | Mean score |
|---|---|---|---|---|---|
| 0 mm | 0 deg | 21/24 | 22/24 | 21/24 | 70.8 |
| 2 mm | 1 deg | 20/24 | 22/24 | 20/24 | 66.8 |
| 5 mm | 2 deg | 17/24 | 17/24 | 22/24 | 57.3 |
| 10 mm | 4 deg | 4/24 | 9/24 | 12/24 | 18.1 |
| 20 mm | 6 deg | 0/24 | 2/24 | 0/24 | 3.5 |

The estimator's target is 2 mm and 1 degree relative to the fixture. At 5 mm the bolt insertion starts to fail;
at 10 mm almost everything fails. The 2 to 6 cm errors an uncorrected side camera gives in the proxy would
score near zero, so camera correction or a wrist-camera look is required, not optional. The estimate here is
never refreshed after the grasp, so a second look before insertion would relax the requirement.

## 5c. Real cell: shape fit on real renders and meshes **[ran]**

`real_fit.py`, engine from the contestant pack (`f864e36a`), `bolt_and_nut_to_fixture`, seeds 100-123 (72 parts;
15 not lying flat were skipped). Real part meshes (convex hull per piece, 2x supersampled inside an ROI, no GL),
real camera poses and per-episode tripod jitter (±15 mm, ±1.5 deg), MuJoCo segmentation masks with 1-pixel
grow/shrink.

| Cameras | Part | n | Pos error, mm (med / p90 / max) | Yaw error, deg (med / p90) | Flips | Sec |
|---|---|---|---|---|---|---|
| wrist at home (true) | bolt | 40 | 1.8 / 2.6 / 2.9 | 0.8 / 2.7 | 0 | 1.21 |
| right (true) | bolt | 40 | 1.9 / 2.7 / 3.4 | 0.4 / 2.3 | 0 | 1.27 |
| right (true) | nut | 17 | 0.6 / 1.3 / 2.1 | 14.8 / 16.1 | 0 | 0.94 |
| left+right (true) | all | 57 | 1.8 / 2.7 / 3.5 | 1.9 / 13.8 | 0 | 2.26 |
| left (true) | all | 56 | 3.8 / 9.0 / 15.8 | 7.0 / 15.7 | 0 | 1.12 |
| left+right (nominal, jitter ignored) | all | 57 | 18.2 / 44.8 / 99.1 | 1.6 / 14.8 | 3 | 2.22 |
| left+right (robot-corrected) | all | 57 | 21.6 / 49.0 / 87.7 | 1.9 / 19.4 | 0 | 2.19 |

What changed from the proxy:

- **Wrist and true right camera meet the 2 mm target with zero head-tip flips** (1.8-1.9 mm median, 0.4-0.8 deg
  for bolts; 0.6 mm for nuts in right).
- **Robot-outline camera correction failed here.** Fitting the robot's outline at home reduced outline mismatch
  (0.24 -> 0.04) but made camera position error worse (15.6 mm -> 30.3 mm median) because of depth/translation
  ambiguity from a single static pose. Do not rely on single-frame robot-outline calibration; use the wrist
  camera (exact pose from joints) as the metric sensor, with a look move when a part (like the nut) is out of
  home view.
- **Reusable work in open PRs:** PR #14 (`keanu/perception`) has a ResNet-34 keypoint detector trained on sim
  renders (0.28 px pinch point, 0.48 deg bolt axis in the right camera); PR #21 (`keanu/insertion-skill`) adds
  a camera-only bolt insertion recipe; PR #22 (`joon/obs-only-speed-cap`) notes that a newer pack (`60b22aca`)
  enables an always-on safety box (`speed:tcp`, `plane:left`, `joint:J3`) that must be respected by any planner.

## 6. Literature, with a verdict on each

**Directly supports the plan**

- [Estimate, Don't Imitate (Sep 2026)](https://arxiv.org/abs/2609.34018v1): keep the state-based expert frozen and
  learn only the estimator that feeds it. Reports this beats pixel-to-action imitation of the same expert on
  five tasks. This is our thesis, stated by someone else. Their extra trick, weighting state errors by how much
  they change the expert's action, is a useful idea even without their training setup: tune the estimator on
  task success, not on millimetres.
- [DOPER (24 Nov 2026)](https://arxiv.org/abs/2611.32846): RGB-only pose of *known* objects; shared backbone for
  detection, mask and keypoints, then PnP; trained on synthetic renders; uses calibrated multi-view. Real time.
  The closest recent learned method to our setting. I have not checked whether code or weights are released.
- [DKPMV (Oct 2025)](https://arxiv.org/html/2510.10933): multi-view RGB only, textureless industrial parts, YOLO
  boxes then dense keypoints fused across calibrated views, symmetry-aware training. Reports matching RGB-D
  methods on ROBI. Shows depth is not required for this class of part.
- [IndustReal](https://roboticsproceedings.org/rss19/p039.pdf): estimates (x, y, theta) of parts, then pick, place,
  insert. [AutoMate](https://arxiv.org/abs/2407.08028): segmentation + CAD pose, grasp, then insert.
  [Factory](https://arxiv.org/abs/2205.03532): nut and bolt as pick, place, screw.
- [Learning Where it Matters (2026)](https://arxiv.org/html/2607.15982): motion planning plus small local learned
  policies only at contact: 96% against 37% for the best end-to-end baseline on real assembly tasks. Says
  where learning would pay if scripted insertion stalls: the last centimetre only.

**For the camera problem**

- [EasyHeC](https://arxiv.org/abs/2305.01191), [DRHeC (Sep 2026)](https://arxiv.org/abs/2609.36779),
  [SyncHeC (Nov 2026)](https://arxiv.org/abs/2611.02999): find the camera pose by rendering the robot at its known
  joint angles and matching its outline. This is module 2. DRHeC reports results on a UR5e.

**For how we build it**

- [ACE-CaP-0 (Nov 2026)](https://arxiv.org/abs/2611.16872v1), [Encore (Sep 2026)](https://arxiv.org/abs/2609.37359v1),
  [RAPID (Sep 2026)](https://arxiv.org/abs/2609.30249): a coding agent writes a policy *program* against a narrow
  perception and action interface, runs it in simulation, reads the result and revises; the frozen program then
  runs with no model in the loop. ACE-CaP-0 reports 221 of 240 real trials. This is the right role for the
  "really intelligent model": write and debug the program offline, not generate training data.

**Considered and not recommended as the main route**

- Zero-shot CAD pose models: [MegaPose](https://arxiv.org/abs/2212.06870), [B2TFPose (Sep 2026)](https://arxiv.org/abs/2609.06726)
  (56.4 AR on BOP core, RGB, no training), [WAPR (Oct 2026)](https://arxiv.org/abs/2610.09535). Built for unknown
  objects and full 6D; RGB-only scores are far below RGB-D. Industrial parts are the hard case:
  [BOP 2025](https://bop.felk.cvut.cz/challenges/bop-challenge-2025/) added an industrial track for that reason.
- [FoundationPose](https://arxiv.org/abs/2312.08344) and other RGB-D methods (e.g.
  [SCCV-6D, Nov 2026](https://arxiv.org/abs/2611.25819v1)): need depth, which we do not have.
- Getting depth from RGB first ([Depth Anything 3](https://depth-anything-3.github.io/),
  [MapAnything](https://map-anything.github.io/)) or reconstructing shape ([SAM 3D Objects](http://github.com/facebookresearch/sam-3d-objects)):
  solves for geometry we already know exactly.
- Teacher-student distillation of the expert into a vision policy (e.g. [ExpertGen](https://arxiv.org/html/2603.15956)):
  the standard route, and the one "Estimate, Don't Imitate" argues against when the expert can be kept.
- End-to-end RL for assembly ([AlphaNIST, Oct 2026](https://arxiv.org/abs/2610.13354)): not feasible by Sunday 12:30.

## 7. Risks, ranked

1. **Side-camera movement.** Shown above to be the dominant error in the proxy. Fix: correct from the arm, or
   rely on the wrist camera. Needs a test in the real cell.
2. **Resting states other than lying.** Leaning parts are not on the table plane and need 5 unknowns. The
   existing expert is already weakest there. **[repo]** Likely answer: detect "leaning", then knock flat or
   set down and re-fit.
3. **Wrong part in a seat scores 0.** Size-only classification must be reliable against clutter. The proxy got
   the right bolt 24/24 with a good camera and 22/24 with an uncorrected one, so this depends on risk 1.
4. **Mask quality.** The proxy assumed 1-pixel masks. Thin parts (washer, flat nut) from a low side view are
   a few pixels tall. The wrist view from above is where they are recoverable.
5. **Occlusion.** The fixture hides parts from one side camera; the gripper hides the part at close range.
   Fit before approach, and from whichever cameras see the part.
6. **Shipping meshes.** The fit needs part and fixture geometry inside the public repo or the weights repo.
   Whether the pack's assets may be republished is unknown. Fallback: parametric shapes from the drawings,
   which is what the proxy used.
7. **Real-arm final.** Masks trained on renders must hold on real images; the fit itself does not care.
8. **Time.** Not a risk: under 1 s per fit on CPU against a 60 s per-repetition budget **[notes]**.

## 7b. Sim-to-Real Insurance (Sunday Physical UR12e Final)

Because the top 3 submissions run **unchanged** on the physical UR12e cell on Sunday, our perception must survive real camera noise, white-balance drift, specular metal reflections, shadows, and lens blur without collapsing:

1. **Survey-viewpoint + photometric domain randomisation (YOLO11n-seg v2):**
   - Render training frames from the exact 3 wrist survey viewpoints (`home`, `fwd_right`, `fwd_left`) plus close-up pre-grasp viewpoints, not only `home`.
   - Apply aggressive photometric & optical augmentation during training: white-balance / colour-temperature jitter, harsh specular highlights on metal parts, directional shadows, gamma/exposure shifts, Gaussian/motion blur, and JPEG compression artefacts.
2. **Fixture segmentation fallback (HSV + learned union):**
   - In sim, HSV cyan achieves `0.9991` IoU, but under real overhead LEDs or shifted white balance, fixed HSV thresholds can clip.
   - Use adaptive HSV bounds (wide hue `[75, 115]`, low-S tolerance) and automatically fall back to (or validate against) YOLO's learned `fixture` mask whenever HSV area is anomalous.
3. **Offline stress-test gate before submission:**
   - Benchmark both fixture HSV/learned masks and `yolo11n-seg` part masks on held-out seeds subjected to synthetic real-camera corruptions (exposure ±40%, colour-temp shift, motion blur, sensor noise, glare) and require `>= 98%` recall and `< 3 mm` median pose error under stress before freezing `/weights`.
4. **Closed-loop pre-grasp re-check:**
   - Optional 1-frame wrist snap right above the target part (or bore) eliminates any small real-arm hand-eye calibration offset (<5 mm) before descent and catches part slip after knock-flat.

## 8. Not verified, and how to verify

- Both expert noise tolerance (5b) and real-render shape fit (5c) have now run in the pack engine (`f864e36a`).
  Still untested: imperfect (learned) masks, leaning/standing parts, the washer, hidden tasks, and the newer pack's (`60b22aca`) safety box.
- Camera movement size, "wrist camera is exact", and the judged image's package list are from team notes.
- OpenGL in the judged image is untested, and no longer needed: the fit is GL-free.
- Arm-outline camera correction is untested here.

## 9. Reproduce

```sh
~/.local/bin/uv venv -p 3.12 ~/venvs/mj
~/.local/bin/uv pip install -p ~/venvs/mj mujoco==4.0.1 numpy scipy opencv-python-headless
sudo apt-get install -y libegl1
MUJOCO_GL=egl ~/venvs/mj/bin/python experiments/posefit/proxy_fit.py 24
```
