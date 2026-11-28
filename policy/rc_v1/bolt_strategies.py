# Copied unchanged from keanu/perception@8711f1b experiments/strategies/bolt_strategies.py (Keanu's standing and
# leaning bolt grasps, all three sizes, looser standing/lying fit for mask-derived pixels). Keep in sync.
"""Standing and leaning bolt grasps as Stage lists for the rc_v1 strategy interface. Numpy only.

    plan(kin, q, part, seat, fixture) -> list[Stage]

kin = policy/rc_v1/kinematics.Kinematics, q = joint positions, part = perception.PartEstimate with
the extra attributes below, seat = world xyz of the tray's middle, fixture = (x, y, yaw).

Two halves:

1. Pose: `classify_bolt_pose(camera, head_px, tip_px, part_id, fixture)` rebuilds a bolt's 3D head and
   tip from two pixels and the part drawing and says whether it lies, stands on its head or leans on
   the block. `with_pose(part, pose)` copies the result onto a PartEstimate as `pose`, `head_xyz`,
   `tip_xyz` and `alternatives`: the smallest extension the planners need.
2. Plans: `plan_standing_bolt` and `plan_leaning_bolt` return the whole pick and place. `holding`
   is the grasp check the runner must make after the stage named "lift" (see README.md).

Ported from experiments/pixel_pick (bolt_pose.py and pixel_pick.py), which scored 8/8 standing and
8/8 leaning in the simulator. Feeling for the block face before the release is expressed with the
runner's lazy stage targets (callables of the stage log); see `place_stages`.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

STANDING, LEANING, LYING = "standing", "leaning", "lying"

LYING_FIT = 0.012            # metres: lying fits when the cut points are within this of the drawn length
STANDING_FIT = 0.010         # metres: standing fits when the tip is within this of straight above the head
LOOSE_FIT = 2.5              # times its tolerance: the nearest of standing and lying is still taken up to here
LEAN_TILT_RANGE = (math.radians(8.0), math.radians(75.0))   # tilts searched for the leaning hypothesis
LEAN_SCAN_STEPS = 135        # half-degree steps across that range
LEAN_FIT = 0.004             # metres: without an exact solution, the closest tilt must be this near
# A bolt leaning on the block: measured over 751 leaning starts with the nominal camera, the solved tilt
# was 26 to 38 degrees, the lean was within 14 degrees of square to the face and the tip's centre 3 to
# 23 mm off it. No lying or standing start (2,248 of them) passed all three.
LEAN_TILT_ACCEPTED = (math.radians(20.0), math.radians(45.0))
LEAN_SQUARE_TO_FACE = math.radians(30.0)
LEAN_TIP_OFF_FACE = (-0.010, 0.045)


def cut(camera, pixel, z: float) -> np.ndarray:
    """The world point where the ray through `pixel` crosses the horizontal plane at height `z`.

    `camera` is any pinhole camera object: policy/rc_v1/geometry.Camera (`to_plane`), or anything with
    `at_height(pixel, z)`. Use the best calibration available: the wrist camera's exact pose or a
    side camera calibrated for the episode, not the nominal side camera."""
    if hasattr(camera, "to_plane"):
        point = camera.to_plane(pixel, z)
        if point is None:
            raise ValueError(f"pixel {list(pixel)} does not look down at the table")
        return np.asarray(point, float)
    return np.asarray(camera.at_height(pixel, z), float)


@dataclass(frozen=True)
class BoltDrawing:
    """The dimensions of one bolt that the pose needs, in metres (from the pack's part drawing)."""

    length: float            # under the head
    head_height: float
    across_flats: float
    diameter: float          # shank

    @property
    def head_to_tip(self) -> float:
        """Distance between the two keypoints: head centre to shank end."""
        return self.length + 0.5 * self.head_height

    def head_z(self, tilt: float) -> float:
        """Height of the head keypoint above the table for an axis `tilt` radians off vertical.

        The head rests on the edge of one flat: half the head height at tilt 0 (standing on the head
        face), half the width across flats at 90 degrees (lying)."""
        return 0.5 * self.head_height * math.cos(tilt) + 0.5 * self.across_flats * math.sin(tilt)

    def tip_z(self, tilt: float) -> float:
        return self.head_z(tilt) + self.head_to_tip * math.cos(tilt)

    @property
    def lying_tilt(self) -> float:
        """Tilt of a bolt lying on its side: just past 90 degrees, because the head is wider than the
        shank, so it rests on the head's inner edge and the end of the shank with the tip low."""
        return math.pi / 2 + math.atan2(0.5 * (self.across_flats - self.diameter), self.length)

    @property
    def lying_heights(self) -> tuple[float, float]:
        """Heights of the head and tip keypoints of a bolt lying on its side."""
        dip = self.lying_tilt - math.pi / 2
        return (0.5 * self.across_flats * math.cos(dip) + 0.5 * self.head_height * math.sin(dip),
                0.5 * self.diameter * math.cos(dip))


# The pack's bolts (assets/fasteners/manifest.json), keyed by the keypoint model's part names.
DRAWINGS: dict[str, BoltDrawing] = {
    "bolt_m16x50": BoltDrawing(length=0.050, head_height=0.010, across_flats=0.024, diameter=0.016),
    "bolt_m24x70": BoltDrawing(length=0.070, head_height=0.015, across_flats=0.036, diameter=0.024),
    "bolt_m30x100": BoltDrawing(length=0.100, head_height=0.0187, across_flats=0.046, diameter=0.030),
}


@dataclass(frozen=True)
class LeanFace:
    """The vertical face a bolt can lean on: a point on it and the horizontal unit normal into it (world xy)."""

    point: tuple[float, float]
    inward: tuple[float, float]


@dataclass(frozen=True)
class BoltPose:
    """One reconstruction. `fit` is the hypothesis's own misfit in metres (see `reconstruct`)."""

    pose: str
    head: tuple[float, float, float]
    tip: tuple[float, float, float]
    tilt: float              # radians off vertical: 0 standing, just over pi/2 lying
    fit: float
    fits: dict               # the misfit of every hypothesis that was tried, for the record
    alternatives: tuple[str, ...] = ()   # other poses the same two pixels also fit, most upright first

    @property
    def axis(self) -> np.ndarray:
        """Unit vector from the head to the tip."""
        span = np.subtract(self.tip, self.head)
        return span / np.linalg.norm(span)

    def along(self, from_head: float) -> np.ndarray:
        """The point on the axis `from_head` metres from the head keypoint towards the tip."""
        return np.asarray(self.head, float) + self.axis * from_head


def _cut(camera, head_px, tip_px, drawing: BoltDrawing, tilt: float, table_z: float
         ) -> tuple[np.ndarray, np.ndarray]:
    return (cut(camera, head_px, table_z + drawing.head_z(tilt)),
            cut(camera, tip_px, table_z + drawing.tip_z(tilt)))


def _length_error(camera, head_px, tip_px, drawing: BoltDrawing, tilt: float, table_z: float) -> float:
    head, tip = _cut(camera, head_px, tip_px, drawing, tilt, table_z)
    return float(np.linalg.norm(tip - head)) - drawing.head_to_tip


def solve_lean(camera, head_px, tip_px, drawing: BoltDrawing, table_z: float = 0.0
               ) -> tuple[float, float] | None:
    """(tilt, misfit) of the leaning hypothesis: the tilt at which the cut points are the drawn length apart.

    An exact solution has misfit 0. If the length error never changes sign in the searched range the
    closest tilt is returned with its error; None if the pixels cannot be cut at all."""
    low, high = LEAN_TILT_RANGE
    tilts = np.linspace(low, high, LEAN_SCAN_STEPS + 1)
    try:
        errors = [_length_error(camera, head_px, tip_px, drawing, float(t), table_z) for t in tilts]
    except ValueError:
        return None
    crossings = [i for i in range(len(tilts) - 1) if errors[i] == 0.0 or errors[i] * errors[i + 1] < 0]
    if not crossings:
        best = int(np.argmin(np.abs(errors)))
        return float(tilts[best]), abs(float(errors[best]))
    # More than one crossing is possible; the one nearest the middle of the accepted leaning tilts is kept.
    middle = 0.5 * sum(LEAN_TILT_ACCEPTED)
    first = min(crossings, key=lambda i: abs(float(tilts[i]) - middle))
    a, b, fa = float(tilts[first]), float(tilts[first + 1]), errors[first]
    for _ in range(40):
        mid = 0.5 * (a + b)
        fm = _length_error(camera, head_px, tip_px, drawing, mid, table_z)
        if fa * fm <= 0:
            b = mid
        else:
            a, fa = mid, fm
    return 0.5 * (a + b), 0.0


def lean_accepted(head: np.ndarray, tip: np.ndarray, tilt: float, face: LeanFace | None) -> bool:
    """Is this solved lean a bolt resting on the block: a plausible tilt, square to the face, tip on it?"""
    if not LEAN_TILT_ACCEPTED[0] <= tilt <= LEAN_TILT_ACCEPTED[1]:
        return False
    if face is None:
        return True
    inward = np.asarray(face.inward, float)
    lean = (tip - head)[:2]
    square = float(lean @ inward) / float(np.linalg.norm(lean)) >= math.cos(LEAN_SQUARE_TO_FACE)
    off_face = float((np.asarray(face.point, float) - tip[:2]) @ inward)
    return square and LEAN_TIP_OFF_FACE[0] <= off_face <= LEAN_TIP_OFF_FACE[1]


def reconstruct(camera, head_px, tip_px, drawing: BoltDrawing, table_z: float = 0.0,
                lean_face: LeanFace | None = None) -> BoltPose:
    """The bolt's head and tip in the world, and which way it rests.

    Misfits, all in metres:
      lying     how far the two points, cut at their lying heights, are from the drawn length apart
      standing  how far the tip, cut at its standing height, is from straight above the head
      leaning   0 when a tilt reproduces the drawn length, else the closest length error

    Order: leaning when the solved lean passes `lean_accepted` (with `lean_face`, no other start pose
    does); else standing when it fits; else lying. One camera cannot always tell a standing bolt from
    a lying one that points away from the lens, so when both fit standing is returned and lying is
    listed in `alternatives`: a grasp at standing height leaves a lying bolt untouched, so the caller
    can try the upright pose first and fall back. Raises ValueError when nothing fits."""
    fits: dict[str, float] = {}
    head_z, tip_z = drawing.lying_heights
    lying_head, lying_tip = cut(camera, head_px, table_z + head_z), cut(camera, tip_px, table_z + tip_z)
    fits[LYING] = abs(float(np.linalg.norm(lying_tip - lying_head)) - drawing.head_to_tip)
    standing_head, standing_tip = _cut(camera, head_px, tip_px, drawing, 0.0, table_z)
    fits[STANDING] = float(np.linalg.norm((standing_tip - standing_head)[:2]))
    lean = solve_lean(camera, head_px, tip_px, drawing, table_z)
    if lean is not None:
        fits[LEANING] = lean[1]
    rounded = {name: round(value, 5) for name, value in fits.items()}
    lying_fits = fits[LYING] <= LYING_FIT
    also_lying = (LYING,) if lying_fits else ()

    def result(pose: str, head: np.ndarray, tip: np.ndarray, tilt: float, alternatives: tuple[str, ...]) -> BoltPose:
        return BoltPose(pose, tuple(float(v) for v in head), tuple(float(v) for v in tip), float(tilt),
                        fits[pose], rounded, alternatives)

    if lean is not None and lean[1] <= LEAN_FIT:
        head, tip = _cut(camera, head_px, tip_px, drawing, lean[0], table_z)
        if lean_accepted(head, tip, lean[0], lean_face):
            if lean_face is not None or not (lying_fits or fits[STANDING] <= STANDING_FIT):
                return result(LEANING, head, tip, lean[0], also_lying)
    if fits[STANDING] <= STANDING_FIT:
        # Both pixels say where the bolt stands; take the middle, with the tip drawn straight above the head.
        xy = 0.5 * (standing_head[:2] + standing_tip[:2])
        return result(STANDING, np.array([*xy, standing_head[2]]), np.array([*xy, standing_tip[2]]), 0.0, also_lying)
    if lying_fits:
        return result(LYING, lying_head, lying_tip, drawing.lying_tilt, ())
    # Nothing fits inside its tolerance. Head and tip pixels taken from a mask are a few pixels less exact
    # than keypoints (a standing M30 came out 15 to 17 mm off straight, against a 10 mm tolerance, and was
    # then treated as lying and missed). Take the nearer of standing and lying when it is within
    # LOOSE_FIT times its tolerance, and list the other so the caller can fall back.
    loose = {STANDING: fits[STANDING] / STANDING_FIT, LYING: fits[LYING] / LYING_FIT}
    nearest = min(loose, key=loose.get)
    if loose[nearest] <= LOOSE_FIT:
        if nearest == STANDING:
            xy = 0.5 * (standing_head[:2] + standing_tip[:2])
            return result(STANDING, np.array([*xy, standing_head[2]]), np.array([*xy, standing_tip[2]]), 0.0, (LYING,))
        return result(LYING, lying_head, lying_tip, drawing.lying_tilt, (STANDING,))
    raise ValueError(f"the head and tip pixels fit no resting pose of this bolt (misfit in metres: {rounded})")


# ------------------------------------------------------------------------------------------ pose helper

FIXTURE_LEAN_FACE_X = 0.125      # fixture drawing: the block face parts lean on is the fixture's +x face, this far out


def lean_face_of(fixture) -> LeanFace:
    """The block face a bolt can lean on, for a fixture at (x, y, yaw)."""
    x, y, yaw = (float(v) for v in fixture)
    outward = np.array([math.cos(yaw), math.sin(yaw)])
    return LeanFace(tuple(np.array([x, y]) + FIXTURE_LEAN_FACE_X * outward), tuple(-outward))


def classify_bolt_pose(camera, head_px, tip_px, part_id: str, fixture=None, table_z: float = 0.0) -> BoltPose:
    """A bolt's 3D head and tip and its resting pose, from its head and tip pixels in one calibrated camera.

    `head_px` is the centre of the head, `tip_px` the end of the shank (the engine's `bolt_points`).
    With `fixture` the leaning test also checks that the bolt rests on the block. Raises ValueError
    when the pixels fit no resting pose or the part is not a bolt with a drawing here."""
    if part_id not in DRAWINGS:
        raise ValueError(f"no bolt drawing for {part_id!r}")
    face = None if fixture is None else lean_face_of(fixture)
    return reconstruct(camera, head_px, tip_px, DRAWINGS[part_id], table_z, face)


def with_pose(part, pose: BoltPose):
    """A copy of a PartEstimate carrying the pose: `pose`, `head_xyz`, `tip_xyz`, `alternatives`."""
    out = copy.copy(part)
    out.pose, out.alternatives = pose.pose, tuple(pose.alternatives)
    out.head_xyz, out.tip_xyz = np.asarray(pose.head, float), np.asarray(pose.tip, float)
    return out


# ------------------------------------------------------------------------------------------ plans

@dataclass
class Stage:
    """The same fields as policy/rc_v1/strategy.Stage (the runner reads attributes only)."""

    name: str
    target: np.ndarray           # world grip-point target
    rotation: np.ndarray         # tool frame target
    gripper: float               # 1 open .. 0 closed
    limit: int                   # most steps
    ends_on: str                 # "reached" | "still" | "count"


BLOCK_TOP_Z = 0.115          # fixture drawing
TRAY_FLOOR_Z = 0.004
HOLDING = (0.08, 0.95)       # gripper opening between these after closing: something is between the pads
OVER_PART = 0.03             # pad bottoms this far above the bolt on the way in
PAD_WIDTH = 0.027            # the finger pads are 27 mm wide (and 65 mm long: twice kin.pad_half_height() pointing down)
PAD_BELOW_TIP = 0.004        # standing: the tipped pads' top edge this far under the bolt's tip (85 mm pad centre for an M30x100)
STANDING_GRASP_TILT = math.radians(55.0)   # standing: tool tipped this far over about its closing axis
LEAN_GRASP_FRACTION = 0.5    # leaning: pinch this far from the head towards the tip
LEAN_BACK_OFF = 0.005        # leaning: and this far back from the block the bolt leans on
TABLE_CLEARANCE = 0.003
MIN_CARRY_Z = 0.23           # pad centre height of the carry for an M30x100, the only height the in-place turns were run at
CARRY_CLEARANCE = 0.03       # lowest point of the hanging bolt above the block top during the carry
RELEASE_TILT = math.radians(55.0)   # let go with the bolt at least this far off vertical: past its tip-over angle
RELEASE_GAP = 0.008          # and its head this far above the tray floor
FALL_SLIDE = 0.02            # the bolt ends this much further along its fall than its head was (measured 11, 23, 30 mm)
RELEASE_OPENING = 0.55       # wider than a bolt held by its shank (0.26) or by its head (0.40)
RELEASE_STEPS = 25           # the fingers take about 15 steps to open that far, and start slowly
TIP_STEPS = 6                # the tool is tipped over in this many equal turns, so each IK target is near the last
                             # (with 3, the rc_v1 IK stalled on a turn for bolts further out than y = -0.45)
RIGHT_CAMERA_XY = (1.1212, -0.1976)   # nominal right camera: the default "seen from" for the closing direction
TRAY_HALF_WIDTH = 0.0475     # fixture drawing: the tray's inner width is 95 mm
PROBE_Z = BLOCK_TOP_Z + 0.012     # pad centres just above the block top: only the flat lower part of a pad can meet the face
PROBE_STANDOFF = 0.0225      # come down this far from the tray's estimated middle line, away from the block
PROBE_STEP = 0.008           # each probing stage aims this far beyond where the last one ended
PROBE_STAGES = 26            # two steps each: up to about 12 cm of travel
PROBE_STOPPED = 0.0015       # a probing stage that gains less than this has met the block
PROBE_TRUSTED = 0.07         # a touch further than this from where the block was expected is not the block
PAD_PAST_SHANK = 0.006       # grip point to the block face at the touch, less the shank's radius (measured 20.8 to 21.2 mm, M30)
GRASP_CHECK_AFTER = "lift"   # after this stage the runner must call holding(opening) and stop if it is False


def holding(opening: float) -> bool:
    """Is something between the pads, going by how far the closed gripper stayed open?"""
    return bool(HOLDING[0] < opening < HOLDING[1])


def rotation_about(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by `angle` radians about a unit `axis` (Rodrigues)."""
    x, y, z = axis
    cross = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross


def tool_rotation(axis_xy, current: np.ndarray) -> np.ndarray:
    """Tool pointing straight down, fingers closing across `axis_xy` (the nearer of the two turns)."""
    axis = np.asarray(axis_xy, float)[:2]
    axis = axis / np.linalg.norm(axis)
    closing = np.array([-axis[1], axis[0], 0.0])
    if closing @ current[:, 1] < 0:
        closing = -closing
    down = np.array([0.0, 0.0, -1.0])
    return np.column_stack((np.cross(closing, down), closing, down))


def at(xy, z: float) -> np.ndarray:
    return np.array([xy[0], xy[1], z], float)


def tray_axis_of(fixture) -> np.ndarray:
    """Unit world xy along the tray (the fixture's +y)."""
    yaw = float(fixture[2])
    return np.array([-math.sin(yaw), math.cos(yaw)])


def _pose_of(part, wanted: str) -> tuple[np.ndarray, np.ndarray, BoltDrawing]:
    if part.part_id not in DRAWINGS:
        raise ValueError(f"no bolt drawing for {part.part_id!r}")
    drawing = DRAWINGS[part.part_id]
    head, tip = getattr(part, "head_xyz", None), getattr(part, "tip_xyz", None)
    if wanted == STANDING and head is None:     # a standing bolt is fully known from where it stands
        head = at(part.xy, drawing.head_z(0.0))
    if wanted == STANDING:
        tip = at(head, drawing.tip_z(0.0))
    if head is None or tip is None:
        raise ValueError("a leaning bolt needs head_xyz and tip_xyz on the part estimate (see with_pose)")
    return np.asarray(head, float), np.asarray(tip, float), drawing


def standing_grasp_z(drawing: BoltDrawing, pad_half_length: float) -> float:
    """Pad centre height for the tipped pinch on a bolt of this drawing standing on its head.

    The pads' top edge goes just under the tip, so they hold the top of the shank. Tipped
    STANDING_GRASP_TILT over, a pad reaches `reach` above and below its centre. On a short bolt
    the pads would come down to the table before their top is under the tip: then they are kept
    TABLE_CLEARANCE off the table and stand above the tip instead, as long as their middle is
    still on the shank. A bolt too short for that raises ValueError (pick it another way)."""
    reach = pad_half_length * math.cos(STANDING_GRASP_TILT) + 0.5 * PAD_WIDTH * math.sin(STANDING_GRASP_TILT)
    top = drawing.length + drawing.head_height
    z = max(top - PAD_BELOW_TIP - reach, TABLE_CLEARANCE + reach)
    if not drawing.head_height < z < top:
        raise ValueError(f"a standing bolt {top * 1000:.0f} mm tall is too short for the tipped pinch (pads reach {reach * 1000:.0f} mm "
                         "either side of their middle): use another grasp")
    return z


def standing_grasp(kin, q, part, seen_from=RIGHT_CAMERA_XY) -> dict:
    """Pinch on the top of a standing bolt's shank with the tool tipped 55 degrees about its closing axis.

    The fingers close along the line of sight of the camera that measured the bolt (the direction a
    one-camera estimate is least sure of; the open gripper spans 140 mm). The tool is tipped so that
    the shank crosses each 27 mm wide pad at an angle and is still on the pad's face when the bolt is
    25 mm to the side: pads that come straight down squirt a round shank out from 13 mm. Of the two
    ways to tip, the one that keeps the wrist nearer the robot's base is taken: the other puts the
    wrist outside the safety box for bolts far from the base."""
    head, tip, drawing = _pose_of(part, STANDING)
    kin.set_joints(q)
    line_of_sight = head[:2] - np.asarray(seen_from, float)
    across = np.array([-line_of_sight[1], line_of_sight[0]])
    down = tool_rotation(across, kin.rotation())
    point = at(head, standing_grasp_z(drawing, kin.pad_half_height()))
    tipped = [rotation_about(down[:, 1], sign * STANDING_GRASP_TILT) @ down for sign in (1.0, -1.0)]
    # the wrist sits behind the grip point, against the approach axis: keep it on the base's side
    rotation = min(tipped, key=lambda option: float(np.linalg.norm((point - 0.2 * option[:, 2])[:2])))
    return _hanging(kin, STANDING, head, tip, drawing, point, down, rotation)


def leaning_grasp(kin, q, part) -> dict:
    """Pinch from straight above on the shank of a bolt leaning on the block, fingers closing along the block face.

    The tilted shank then lies in the plane of the pads and crosses them at an angle, which forgives
    about 25 mm of error towards or away from the block."""
    head, tip, drawing = _pose_of(part, LEANING)
    kin.set_joints(q)
    axis = (tip - head) / np.linalg.norm(tip - head)
    lean = axis[:2] / np.linalg.norm(axis[:2])
    point = head + axis * (LEAN_GRASP_FRACTION * drawing.head_to_tip) - LEAN_BACK_OFF * np.append(lean, 0.0)
    point[2] = max(point[2], TABLE_CLEARANCE + kin.pad_half_height())
    down = tool_rotation(lean, kin.rotation())
    return _hanging(kin, LEANING, head, tip, drawing, point, down, down)


def _hanging(kin, kind: str, head, tip, drawing, point, down, rotation) -> dict:
    axis = (tip - head) / np.linalg.norm(tip - head)
    half = kin.pad_half_height()
    return {"kind": kind, "point": point, "down": down, "rotation": rotation, "drawing": drawing,
            "approach_z": float(max(tip[2], head[2]) + OVER_PART + half),
            # the bolt hangs as far below the pads as they were off the table; never lower than the height the
            # in-place turns were proven at (short bolts lifted less stalled in "turn-2" with the rc_v1 IK)
            "carry_z": float(max(BLOCK_TOP_Z + point[2] + CARRY_CLEARANCE, MIN_CARRY_Z)),
            "head_tool": rotation.T @ (head - point), "axis_tool": rotation.T @ axis}


def _turns(start: np.ndarray, end: np.ndarray, steps: int) -> list[np.ndarray]:
    """`steps` rotations from `start` (excluded) to `end` (included) in equal turns about one axis."""
    relative = end @ start.T
    angle = math.acos(max(-1.0, min(1.0, 0.5 * (np.trace(relative) - 1.0))))
    if angle < 1e-6:
        return [end]
    axis = np.array([relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0], relative[1, 0] - relative[0, 1]])
    axis = axis / np.linalg.norm(axis)
    return [rotation_about(axis, angle * (i + 1) / steps) @ start for i in range(steps)]


def pick_stages(grasp: dict) -> list[Stage]:
    """Approach from above pointing straight down, tip the tool over in place, descend, close, lift."""
    point, rotation = grasp["point"], grasp["rotation"]
    above = at(point, grasp["approach_z"])
    stages = [Stage("approach", above, grasp["down"], 1.0, 220, "reached")]
    if not np.allclose(rotation, grasp["down"]):
        stages += [Stage(f"tip-{i + 1}", above, turn, 1.0, 60, "reached")
                   for i, turn in enumerate(_turns(grasp["down"], rotation, TIP_STEPS))]
    return stages + [Stage("descend", point, rotation, 1.0, 110, "reached"),
                     Stage("close", point, rotation, 0.0, 120, "still"),
                     Stage(GRASP_CHECK_AFTER, at(point, grasp["carry_z"]), rotation, 0.0, 110, "reached")]


def tilted_release(grasp: dict, tray_xyz, tray_axis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where to let go of a bolt hanging from the pads so that it falls flat along the tray.

    The tray is narrower than the bolt is long, so the bolt must end up along it. The tool turns to
    close across the tray, then tips about its closing axis until the bolt is RELEASE_TILT off
    vertical (more if it already hangs further over): past its tip-over angle, so once its head is
    down it falls the way it leans. Returns (tool rotation above the tray, tool rotation at the
    release, grip point at the release). Of the two ways to tip, the smaller turn wins, then the
    one that points the tool's approach axis away from the robot's base."""
    tray_xy, drawing = np.asarray(tray_xyz, float)[:2], grasp["drawing"]
    top = tool_rotation(tray_axis, grasp["rotation"])
    closing, up = top[:, 1], np.array([0.0, 0.0, 1.0])
    have = top @ grasp["axis_tool"]
    tilt = max(RELEASE_TILT, math.acos(max(-1.0, min(1.0, float(have[2])))))
    options = []
    for sign in (1.0, -1.0):
        along = sign * top[:, 0]                      # horizontal, along the tray: the way the bolt will fall
        want = math.sin(tilt) * along + math.cos(tilt) * up
        turn = math.atan2(float(closing @ np.cross(have, want)), float(have @ want))
        rotation = rotation_about(closing, turn) @ top
        options.append((round(abs(turn), 2), -float(rotation[:2, 2] @ tray_xy), rotation, along))
    _, _, rotation, along = min(options, key=lambda option: option[:2])
    head_offset = rotation @ grasp["head_tool"]
    # the fallen bolt's middle on the tray's: half its length beyond the head, plus the slide as it lands
    xy = tray_xy - (0.5 * drawing.head_to_tip + FALL_SLIDE) * along[:2] - head_offset[:2]
    z = TRAY_FLOOR_Z + RELEASE_GAP + drawing.head_z(tilt) - head_offset[2]
    return top, rotation, at(xy, z)


def place_stages(grasp: dict, tray_xyz, tray_axis, feel: bool = True) -> list[Stage]:
    """Carry over the block, (feel for the block,) tip and lower into the tray, open, retreat.

    "lower" is the name the rc_v1 runner releases on when it stalls within 3 cm (the head touching
    down early), and "release" counts steps because the fingers start slowly.

    With `feel`, the gripper first comes down beside the tray's middle line and creeps towards the
    block until a finger pad meets its face; the release is then centred across the tray from where
    the pad stopped instead of from the camera's estimate of the fixture (the tray is 95 mm wide).
    The creep is a run of two-step "count" stages, each aiming PROBE_STEP beyond where the last one
    ended. As soon as two of them in a row gain nothing the block has been met: the stages left over
    stop pushing and move to the release line instead. With a fixture pose from a per-episode
    calibration the probe is not needed: pass `feel=False`."""
    top, rotation, release = tilted_release(grasp, tray_xyz, tray_axis)
    tray_xy, tray_axis = np.asarray(tray_xyz, float)[:2], np.asarray(tray_axis, float)[:2]
    lifted = at(grasp["point"], grasp["carry_z"])
    # Turn the tool to its carrying attitude in place, in small turns, before moving off: one long move that
    # also turns the tool a long way lets the IK swing the wrist wide (it left the safety box on the right).
    stages = [] if np.allclose(top, grasp["rotation"]) else [
        Stage(f"turn-{i + 1}", lifted, turn, 0.0, 60, "reached") for i, turn in enumerate(_turns(grasp["rotation"], top, TIP_STEPS))]
    away = np.array([-tray_axis[1], tray_axis[0]])        # across the tray, from the block towards the outer wall
    touch = 0.5 * grasp["drawing"].diameter + PAD_PAST_SHANK

    def contact(log: list) -> np.ndarray | None:
        """Grip point (xy) where the probe met the block: the end of the second of two probing stages in
        a row that gained almost nothing. None while it is still moving freely (one slow stage is the start)."""
        ends = [np.asarray(entry["grip_point"], float)[:2] for entry in log
                if entry["stage"] == "drop" or entry["stage"].startswith("probe-")]
        gains = [float((before - after) @ away) for before, after in zip(ends, ends[1:])]
        for k in range(1, len(gains)):
            if gains[k - 1] < PROBE_STOPPED and gains[k] < PROBE_STOPPED:
                return ends[k + 1]
        return None

    def centred(log: list) -> np.ndarray:
        """The release xy, moved across the tray to its true middle when the probe met the block."""
        met = contact(log)
        if met is None:
            return release[:2]                          # nothing was met: keep the estimate
        shift = float(met @ away) - touch + TRAY_HALF_WIDTH - float(tray_xy @ away)
        return release[:2] + shift * away if abs(shift) <= PROBE_TRUSTED else release[:2]

    def creep(kin, q, log: list) -> np.ndarray:
        """One more PROBE_STEP towards the block; once it has been met, no further push: head for the release."""
        if contact(log) is not None:
            return at(centred(log), PROBE_Z)
        return at(np.asarray(log[-1]["grip_point"], float)[:2] - PROBE_STEP * away, PROBE_Z)

    if feel:
        start = release[:2] + PROBE_STANDOFF * away
        stages += [Stage("carry", at(start, grasp["carry_z"]), top, 0.0, 260, "reached"),
                   Stage("drop", at(start, PROBE_Z), top, 0.0, 120, "reached")]
        stages += [Stage(f"probe-{i + 1}", creep, top, 0.0, 2, "count") for i in range(PROBE_STAGES)]
        stages += [Stage("centre", lambda kin, q, log: at(centred(log), PROBE_Z), top, 0.0, 80, "reached")]
    else:
        stages += [Stage("carry", at(release, grasp["carry_z"]), top, 0.0, 260, "reached")]
    return stages + [
            Stage("lower", lambda kin, q, log: at(centred(log), release[2]), rotation, 0.0, 70, "reached"),
            Stage("release", lambda kin, q, log: at(centred(log), release[2]), rotation, RELEASE_OPENING, RELEASE_STEPS, "count"),
            Stage("retreat", lambda kin, q, log: at(centred(log), grasp["carry_z"]), rotation, RELEASE_OPENING, 60, "count"),
            Stage("wait", lambda kin, q, log: at(centred(log), grasp["carry_z"]), rotation, 1.0, 80, "count")]


def plan_standing_bolt(kin, q, part, seat, fixture, feel: bool = True) -> list[Stage]:
    """Pick a bolt standing on its head and drop it flat in the tray. `part.xy` (or `head_xyz`) is where it stands."""
    grasp = standing_grasp(kin, q, part, getattr(part, "seen_from", RIGHT_CAMERA_XY))
    return pick_stages(grasp) + place_stages(grasp, seat, tray_axis_of(fixture), feel)


def plan_leaning_bolt(kin, q, part, seat, fixture, feel: bool = True) -> list[Stage]:
    """Pick a bolt leaning on the block and drop it flat in the tray. Needs `part.head_xyz` and `part.tip_xyz`."""
    grasp = leaning_grasp(kin, q, part)
    return pick_stages(grasp) + place_stages(grasp, seat, tray_axis_of(fixture), feel)
