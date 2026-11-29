"""Proxy test (NOT the real cell): recover a lying bolt's (x, y, yaw) on a table from RGB-camera
silhouettes by fitting a known shape, with a GL-free hypothesis renderer (project convex pieces, fill hull).
Observation masks come from MuJoCo's renderer; hypotheses from cv2 only."""
import os, sys, time, json
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, cv2, mujoco
from scipy.optimize import minimize
from multiprocessing import Pool

W, H = 640, 360
BOLTS = {"M16x50": (0.008, 0.050, 0.012, 0.010), "M24x70": (0.012, 0.070, 0.018, 0.015), "M30x100": (0.015, 0.100, 0.023, 0.019)}
# name: shank radius, shank length, head half across-flats, head height


def hex_pts(af, h):
    r = af / np.cos(np.pi / 6)
    a = np.arange(6) * np.pi / 3
    ring = np.c_[r * np.cos(a), r * np.sin(a)]
    return np.r_[np.c_[ring, np.zeros(6)], np.c_[ring, -h * np.ones(6)]]


def cyl_pts(r, L, n=24):
    a = np.arange(n) * 2 * np.pi / n
    ring = np.c_[r * np.cos(a), r * np.sin(a)]
    return np.r_[np.c_[ring, np.zeros(n)], np.c_[ring, L * np.ones(n)]]


def xml(name):
    r, L, af, hh = BOLTS[name]
    hv = " ".join(f"{v:.5f}" for v in hex_pts(af, hh).ravel())
    return f"""<mujoco><visual><global offwidth="{W}" offheight="{H}"/></visual>
<asset><mesh name="hex" vertex="{hv}"/></asset>
<worldbody><light name="l" pos="0.3 -0.2 1.5" dir="0 0 -1"/>
<geom name="table" type="plane" size="1 1 .1" rgba=".25 .2 .15 1"/>
<geom name="ref" type="box" pos="0 0.35 0.2" size=".08 .08 .2" rgba=".2 .2 .25 1"/>
<body name="bolt" pos="0 0 .05"><freejoint/>
 <geom type="mesh" mesh="hex" rgba=".6 .6 .6 1" density="1240"/>
 <geom type="cylinder" fromto="0 0 0 0 0 {L}" size="{r}" rgba=".6 .6 .6 1" density="1240"/></body>
<camera name="left" pos="-0.45 -0.45 0.30" xyaxes="0.707 -0.707 0 0.3 0.3 0.9" fovy="40"/>
<camera name="right" pos="0.45 -0.45 0.30" xyaxes="0.707 0.707 0 -0.3 0.3 0.9" fovy="40"/>
<camera name="wrist" pos="0 0 0.45" xyaxes="1 0 0 0 1 0" fovy="55"/>
</worldbody></mujoco>"""


def settle(m, d):
    """Drop the bolt on its side; return resting height and orientation (the 'lying' stable state)."""
    d.qpos[:] = [0, 0, 0.03, 0.7071, 0, 0.7071, 0]
    for _ in range(3000):
        mujoco.mj_step(m, d)
    return d.qpos[2], d.qpos[3:7].copy()


def set_pose(m, d, x, y, yaw, z0, q0):
    qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, qz, q0)
    d.qpos[:] = [x, y, z0, *q]
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)


def cam_params(m, d, cid, dpos=None, drot=None):
    R = d.cam_xmat[cid].reshape(3, 3).copy()
    t = d.cam_xpos[cid].copy()
    if drot is not None:
        Rd, _ = cv2.Rodrigues(np.asarray(drot, float))
        R = Rd @ R
    if dpos is not None:
        t = t + dpos
    f = 0.5 * H / np.tan(np.radians(m.cam_fovy[cid]) / 2)
    return R, t, f


def project(P, cam):
    R, t, f = cam
    pc = (P - t) @ R  # camera frame: x right, y up, looks along -z
    return np.c_[W / 2 - 0.5 + f * pc[:, 0] / -pc[:, 2], H / 2 - 0.5 - f * pc[:, 1] / -pc[:, 2]]


def body_pts(name):
    r, L, af, hh = BOLTS[name]
    return [hex_pts(af, hh), cyl_pts(r, L)]


def synth_mask(pieces, x, y, yaw, z0, q0, cam):
    qz = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    q = np.zeros(4); mujoco.mju_mulQuat(q, qz, q0)
    Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, q); Rm = Rm.reshape(3, 3)
    mask = np.zeros((H, W), np.uint8)
    for P in pieces:
        uv = project(P @ Rm.T + [x, y, z0], cam)
        hull = cv2.convexHull(np.round(uv * 16).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 1, shift=4)
    return mask


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / max(u, 1)


def ray_table(uv, cam, z):
    R, t, f = cam
    dc = np.array([(uv[0] + 0.5 - W / 2) / f, -(uv[1] + 0.5 - H / 2) / f, -1.0])
    dw = R @ dc
    s = (z - t[2]) / dw[2]
    return (t + s * dw)[:2]


def fit(obs, cams, name, z0, q0):
    pieces = body_pts(name)
    def cost(p):
        return sum(1 - iou(synth_mask(pieces, p[0], p[1], p[2], z0, q0, c), o) for o, c in zip(obs, cams)) / len(cams)
    ys, xs = np.nonzero(obs[0])
    if len(xs) < 20:
        return None, 1.0, 0
    c0 = ray_table([xs.mean(), ys.mean()], cams[0], z0)
    Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, q0)
    off = (np.vstack(pieces) @ Rm.reshape(3, 3).T).mean(0)[:2]  # body origin -> shape centre, at yaw 0
    def start(yaw0):  # put the shape centre, not the body origin, on the mask centroid
        cy, sy = np.cos(yaw0), np.sin(yaw0)
        return [c0[0] - (cy * off[0] - sy * off[1]), c0[1] - (sy * off[0] + cy * off[1]), yaw0]
    best, n = [], 0
    for yaw0 in np.arange(24) * np.pi / 12:  # coarse yaw sweep, then local refine of the best three
        best = sorted(best + [(cost(start(yaw0)), yaw0)])[:3]; n += 1
    out = None
    for _, yaw0 in best:
        r = minimize(cost, start(yaw0), method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 400})
        n += r.nfev
        if out is None or r.fun < out.fun:
            out = r
    return out.x, out.fun, n


REF = np.array([[sx * .08, 0.35 + sy * .08, 0.2 + sz * .2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def moved(cam, p):
    R, t, f = cam
    Rd, _ = cv2.Rodrigues(np.asarray(p[3:], float))
    return Rd @ R, t + np.asarray(p[:3]), f


def ref_mask(cam):
    mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(project(REF, cam) * 16).astype(np.int32)), 1, shift=4)
    return mask


def recalibrate(ref_obs, cam):
    """Per-episode camera correction: fit the 6-DOF camera offset to the outline of a fixed, known body."""
    cost = lambda p: 1 - iou(ref_mask(moved(cam, p)), ref_obs)
    best = None
    for _ in range(2):
        r = minimize(cost, np.zeros(6) if best is None else best.x, method="Powell", options={"xtol": 1e-4, "ftol": 1e-6, "maxfev": 3000})
        best = r
    return moved(cam, best.x), best.fun


def trial(args):
    seed, cond, name = args
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_string(xml(name)); d = mujoco.MjData(m)
    z0, q0 = settle(m, d)
    x, y, yaw = rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), rng.uniform(-np.pi, np.pi)
    names = {"left": ["left"], "left+right": ["left", "right"], "wrist": ["wrist"],
             "left_jitter": ["left"], "left+right_jitter": ["left", "right"],
             "left_jitter_recal": ["left"], "left+right_jitter_recal": ["left", "right"]}[cond]
    jitter = "jitter" in cond
    r = mujoco.Renderer(m, H, W)
    obs, cams = [], []
    for cn in names:
        cid = m.camera(cn).id
        set_pose(m, d, 0, 0, 0, z0, q0)
        nominal = cam_params(m, d, cid)
        if jitter:  # true camera is moved up to 15 mm / 1.5 deg per axis; the fit still uses the nominal one
            m.cam_pos[cid] += rng.uniform(-0.015, 0.015, 3)
            dq = np.zeros(4); mujoco.mju_axisAngle2Quat(dq, rng.normal(size=3) / 1.0, 0.0)
            ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
            mujoco.mju_axisAngle2Quat(dq, ax, np.radians(rng.uniform(0, 1.5) * np.sqrt(3)))
            q = np.zeros(4); mujoco.mju_mulQuat(q, dq, m.cam_quat[cid]); m.cam_quat[cid] = q
        m.light_pos[0] = [rng.uniform(-.5, .5), rng.uniform(-.5, .5), 1.5]
        set_pose(m, d, x, y, yaw, z0, q0)
        r.enable_segmentation_rendering(); r.update_scene(d, camera=cn)
        seg = r.render()[..., 0]
        mask = (seg == m.geom("table").id + 1).astype(np.uint8) * 0
        mask[(seg >= 2)] = 1  # geoms 2,3 are the bolt (0 table, 1 fixed reference box)
        if cond.endswith("recal"):
            nominal, _ = recalibrate((seg == 1).astype(np.uint8), nominal)
        k = np.ones((3, 3), np.uint8)  # imperfect segmentation: random 1 px grow/shrink plus speckle on the edge
        mask = cv2.dilate(mask, k) if rng.random() < 0.5 else cv2.erode(mask, k)
        edge = cv2.dilate(mask, k) - cv2.erode(mask, k)
        flip = (rng.random(mask.shape) < 0.3) & (edge > 0)
        mask[flip] = 1 - mask[flip]
        obs.append(mask); cams.append(nominal)
    t = time.time()
    p, c, n = fit(obs, cams, name, z0, q0)
    dt = time.time() - t
    if p is None:
        return dict(cond=cond, name=name, ok=False)
    # which bolt is it? fit every candidate shape, keep the best overlap
    scores = {}
    for cand in BOLTS:
        mm = mujoco.MjModel.from_xml_string(xml(cand)); dd = mujoco.MjData(mm)
        zc, qc = settle(mm, dd)
        _, cc, _ = fit(obs, cams, cand, zc, qc)
        scores[cand] = cc
    dyaw = (p[2] - yaw + np.pi) % (2 * np.pi) - np.pi
    return dict(cond=cond, name=name, ok=True, pos_mm=1000 * float(np.hypot(p[0] - x, p[1] - y)),
                yaw_deg=float(abs(np.degrees(dyaw))), cost=float(c), nfev=n, sec=dt,
                cls_ok=min(scores, key=scores.get) == name, area_px=int(obs[0].sum()))


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    conds = ["left", "left+right", "wrist", "left_jitter", "left+right_jitter", "left_jitter_recal", "left+right_jitter_recal"]
    jobs = [(1000 * i + s, c, list(BOLTS)[s % 3]) for i, c in enumerate(conds) for s in range(N)]
    with Pool(8) as pool:
        res = pool.map(trial, jobs, chunksize=1)
    json.dump(res, open(os.path.join(os.path.dirname(__file__), "proxy_fit_results.json"), "w"))
    print(f"{'condition':24s} n  pos_mm med/p90/max   yaw_deg med/p90  flip180  class_ok  evals  sec")
    for c in conds:
        r = [x for x in res if x["cond"] == c and x["ok"]]
        pos = np.array([x["pos_mm"] for x in r]); yawe = np.array([x["yaw_deg"] for x in r])
        flips = (yawe > 90).sum(); ya = np.minimum(yawe, 180 - yawe)
        print(f"{c:24s} {len(r):2d}  {np.median(pos):5.1f}/{np.percentile(pos,90):5.1f}/{pos.max():5.1f}   "
              f"{np.median(ya):4.1f}/{np.percentile(ya,90):4.1f}      {flips:2d}      {sum(x['cls_ok'] for x in r):2d}/{len(r)}"
              f"   {np.mean([x['nfev'] for x in r]):4.0f}  {np.mean([x['sec'] for x in r]):.2f}")
