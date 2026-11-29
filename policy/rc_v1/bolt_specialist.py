"""Bolt pose specialist: one small network on the close oblique wrist survey view (all three bolt sizes, lying,
standing on the head, leaning on the fixture).

Input: a 224x224 crop of the decoded RGB wrist frame (640x360) centred on the pixel where the rough target
projects (the survey layer aims the camera at it), plus two numbers about the view (camera range to the aim
point, how steeply the camera looks down). Output: the size class, the rest pose, the head-centre and shank-tip
pixels (heatmaps + soft-argmax, stride 8), the heights of those two points above the table, and a `valid`
logit (a whole bolt is near the aim point; otherwise abstain).

The wrist camera's pose is exact from forward kinematics, so 3D comes from casting each pixel onto the
horizontal plane at its height; for lying and standing bolts the heights come from the part drawing (exact),
for leaning ones the tilt is solved so that head and tip are the drawing's length apart.

Trained on wrist views rendered from the organisers' engine at the survey layer's survey poses
(experiments/bolt_spec: scenes.py, train.py). Weights: RC_WEIGHTS_DIR/bolt_spec/bolt_spec.pt.

    est(part_id, image, camera, joints, rough_target, fixture) -> survey.SurveyEstimate | None
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np

SIZES = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100")
POSES = ("lying", "standing", "leaning")
CROP = 224
STRIDE = 8
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
MIN_VALID = float(os.environ.get("RC_BOLT_SPEC_MIN_VALID", "0.6"))
MIN_POSE_P = float(os.environ.get("RC_BOLT_SPEC_MIN_POSE", "0.6"))


def build_net(pretrained: bool = False):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    class BoltNet(nn.Module):
        def __init__(self):
            super().__init__()
            w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            r = torchvision.models.resnet18(weights=w)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
            self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
            self.lat4, self.lat3, self.lat2 = nn.Conv2d(512, 128, 1), nn.Conv2d(256, 128, 1), nn.Conv2d(128, 128, 1)
            self.hm = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 2, 1))
            self.fc = nn.Sequential(nn.Linear(512 + 2, 256), nn.ReLU(inplace=True), nn.Linear(256, 3 + 3 + 1 + 2))
            n = CROP // STRIDE
            self.register_buffer("grid", (torch.arange(n, dtype=torch.float32) * STRIDE + (STRIDE - 1) / 2))

        def forward(self, x, meta):
            x = self.stem(x)
            c2 = self.l2(self.l1(x))
            c3 = self.l3(c2)
            c4 = self.l4(c3)
            p = F.interpolate(self.lat4(c4), size=c3.shape[-2:], mode="nearest") + self.lat3(c3)
            p = F.interpolate(p, size=c2.shape[-2:], mode="nearest") + self.lat2(c2)
            h = self.hm(p)
            b, k, hh, ww = h.shape
            prob = torch.softmax(h.reshape(b, k, -1), -1).reshape(b, k, hh, ww)
            u = (prob.sum(2) * self.grid[None, None, :ww]).sum(-1)
            v = (prob.sum(3) * self.grid[None, None, :hh]).sum(-1)
            o = self.fc(torch.cat([c4.mean((2, 3)), meta], 1))
            return {"kp": torch.stack([u, v], -1), "size": o[:, :3], "pose": o[:, 3:6], "valid": o[:, 6],
                    "z": o[:, 7:9], "peak": prob.reshape(b, k, -1).max(-1).values}

    return BoltNet()


def crop_at(image: np.ndarray, centre) -> tuple[np.ndarray, np.ndarray]:
    """224x224 crop of `image` centred on pixel `centre` (zero padded); returns (crop, top-left offset (u, v))."""
    h, w = image.shape[:2]
    u0, v0 = int(round(centre[0])) - CROP // 2, int(round(centre[1])) - CROP // 2
    out = np.zeros((CROP, CROP, 3), np.uint8)
    us, vs = max(u0, 0), max(v0, 0)
    ue, ve = min(u0 + CROP, w), min(v0 + CROP, h)
    if ue > us and ve > vs:
        out[vs - v0:ve - v0, us - u0:ue - u0] = image[vs:ve, us:ue]
    return out, np.array([u0, v0], float)


def view_meta(cam_pos, cam_rot, aim) -> np.ndarray:
    """Two numbers about the view: (range to the aim point - 0.42) * 10 and the view direction's z."""
    look = -np.asarray(cam_rot, float).reshape(3, 3)[:, 2]
    return np.array([(np.linalg.norm(np.asarray(aim, float) - np.asarray(cam_pos, float)) - 0.42) * 10.0,
                     look[2]], np.float32)


def drawing(part_id):
    from .bolt_strategies import DRAWINGS
    return DRAWINGS[part_id]


def lift(camera, px, z):
    p = camera.to_plane(px, z)
    return None if p is None else np.asarray(p, float)


def reconstruct(camera, head_px, tip_px, part_id, pose, z_pred):
    """World head and tip from the two pixels: drawing heights for lying / standing, solved tilt for leaning
    (falls back to the network's own heights)."""
    d = drawing(part_id)
    if pose == "lying":
        hz, tz = d.lying_heights
    elif pose == "standing":
        hz, tz = d.head_z(0.0), d.tip_z(0.0)
    else:
        best = None
        for t in np.radians(np.arange(8.0, 75.0, 0.5)):
            h, tp = lift(camera, head_px, d.head_z(t)), lift(camera, tip_px, d.tip_z(t))
            if h is None or tp is None:
                continue
            err = abs(np.linalg.norm(h - tp) - d.head_to_tip)
            if best is None or err < best[0]:
                best = (err, h, tp)
        if best is not None and best[0] < 0.006:
            return best[1], best[2], float(best[0])
        hz, tz = float(z_pred[0]), float(z_pred[1])
    h, tp = lift(camera, head_px, hz), lift(camera, tip_px, tz)
    if h is None or tp is None:
        return None, None, float("inf")
    return h, tp, float(abs(np.linalg.norm(h - tp) - d.head_to_tip))


class BoltSpecialist:
    """The survey estimator. `last` keeps the raw outputs of the latest call (for notes and tests)."""

    def __init__(self, weights: str | Path, device: str = "cpu", threads: int | None = None):
        import torch
        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        self.net = build_net(False)
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
        self.net.load_state_dict(state["model"] if "model" in state else state)
        self.net.eval().to(device)
        self.device = device
        self.last = None
        self.__name__ = "BoltSpecialist"

    def predict(self, image: np.ndarray, camera, aim) -> dict:
        """Raw network outputs for the bolt nearest the aim point (world xyz) in `image` (RGB HxWx3)."""
        torch = self.torch
        centre = np.asarray(camera.project(np.asarray(aim, float)), float)
        if not np.all(np.isfinite(centre)):
            centre = np.array([(image.shape[1] - 1) / 2, (image.shape[0] - 1) / 2])
        crop, off = crop_at(image, centre)
        x = (crop.astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x.transpose(2, 0, 1)[None].copy()).to(self.device)
        meta = torch.from_numpy(view_meta(camera.pos, camera.rot, aim)[None]).to(self.device)
        with torch.inference_mode():
            o = self.net(x, meta)
        kp = o["kp"][0].cpu().numpy() + off
        return {"head_px": kp[0], "tip_px": kp[1],
                "size_p": torch.softmax(o["size"][0], -1).cpu().numpy(),
                "pose_p": torch.softmax(o["pose"][0], -1).cpu().numpy(),
                "valid": float(torch.sigmoid(o["valid"][0])), "z": o["z"][0].cpu().numpy() / 10.0,
                "peak": o["peak"][0].cpu().numpy()}

    def estimate(self, image, camera, aim, part_id=None, fixture=None):
        """dict or None (no 3D possible). Keys: xy, yaw (world angle of tip -> head on the table, None when
        upright), rest_pose ("lying" | "standing" | "leaning"), pose_p (probabilities in POSES order), size,
        size_p, head_xyz, tip_xyz (world, metres), axis (unit vector tip -> head, world), tilt_deg (shank angle
        from vertical: 0 standing, ~90 lying), leans_on ("fixture" when the tip touches the fixture's lean face,
        "other" when leaning elsewhere, None when not leaning or no fixture), valid (a whole bolt near the aim
        point), confidence (valid x pose probability), residual (metres the head-tip distance is off the
        drawing), head_px, tip_px, ms. The caller decides to abstain: see MIN_VALID / MIN_POSE_P."""
        t0 = time.perf_counter()
        r = self.predict(image, camera, aim)
        self.last = r
        size = SIZES[int(np.argmax(r["size_p"]))]
        pose = POSES[int(np.argmax(r["pose_p"]))]
        use = part_id if part_id in SIZES else size
        head, tip, resid = reconstruct(camera, r["head_px"], r["tip_px"], use, pose, r["z"])
        if head is None:
            return None
        from .geometry import CELL
        axis = head - tip
        level = axis[:2]
        if pose == "lying":
            a = level / max(np.linalg.norm(level), 1e-9)
            # PartEstimate.xy of a lying bolt is its centre of mass (fixture.bolt_pinch / bolt_insert_stages)
            p = CELL["parts"][use]
            origin = head[:2] - p["head_local_x"] * a
            xy = origin + p["com"][0] * a
        else:
            xy = 0.5 * (head + tip)[:2]
        yaw = float(math.atan2(level[1], level[0])) if np.linalg.norm(level) > 0.005 else None
        conf = float(r["valid"] * np.max(r["pose_p"]))
        unit = axis / max(np.linalg.norm(axis), 1e-9)
        tilt = float(np.degrees(np.arccos(min(1.0, abs(unit[2])))))
        leans_on = None
        if pose == "leaning" and fixture is not None:
            from .bolt_strategies import lean_face_of
            face = lean_face_of(fixture)
            # signed distance of the tip from the face plane (positive: outside the block)
            off = float(np.dot(np.asarray(face.point) - tip[:2], np.asarray(face.inward)))
            leans_on = "fixture" if -0.015 <= off <= 0.05 else "other"
        return {"xy": xy, "yaw": yaw, "rest_pose": pose, "size": size, "head_xyz": head, "tip_xyz": tip,
                "axis": unit, "tilt_deg": tilt, "leans_on": leans_on,
                "confidence": conf, "residual": resid, "valid": r["valid"], "pose_p": r["pose_p"],
                "size_p": r["size_p"], "head_px": r["head_px"], "tip_px": r["tip_px"],
                "ms": 1000 * (time.perf_counter() - t0)}

    def __call__(self, part_id, image, camera, joints, rough, fixture):
        """Survey-layer hook: SurveyEstimate carrying a PartEstimate (pose, 3D head / tip), or None."""
        import copy

        from .perception import part_rest_height
        from .survey import SurveyEstimate
        aim = np.r_[np.asarray(rough.xy, float), part_rest_height(rough.part_id)]
        e = self.estimate(image, camera, aim, part_id, fixture)
        if e is None or e["valid"] < MIN_VALID or float(np.max(e["pose_p"])) < MIN_POSE_P:
            return None
        if e["residual"] > 0.02:
            return None
        part = copy.copy(rough)
        part.xy = np.asarray(e["xy"], float)
        part.pose = e["rest_pose"]
        part.head_xyz, part.tip_xyz = e["head_xyz"], e["tip_xyz"]
        part.head_px, part.tip_px = e["head_px"], e["tip_px"]
        part.camera, part.seen_from = camera, np.asarray(camera.pos[:2], float)
        part.source, part.pose_source, part.alternatives = "wrist", "silhouette", ()
        if e["yaw"] is not None:
            part.axis_xy, part.head_known = np.array([math.cos(e["yaw"]), math.sin(e["yaw"])]), True
        return SurveyEstimate(part.part_id, part.xy, e["yaw"], e["rest_pose"], confidence=e["confidence"],
                              residual=e["residual"], source="bolt specialist", part=part,
                              extra={k: e[k] for k in ("size", "ms", "axis", "tilt_deg", "leans_on", "pose_p", "valid")})
