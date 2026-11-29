"""Shape fit on the real cell (engine from the contestant pack): recover (x, y, yaw) of resting parts from
outlines in the policy cameras, using the real part meshes and camera geometry.

Observed masks are MuJoCo segmentation renders (a perfect segmenter) with a random 1-pixel grow/shrink. The
fit rasterises the part mesh with OpenCV (no GL). The part's height and resting tilt are taken as known
(the "resting state" a classifier would supply); only parts lying flat are fitted.
Camera conditions: true pose, nominal pose (per-episode tripod jitter ignored), and nominal pose corrected
by fitting the robot's outline at its known joint angles.
Run: PYTHONPATH=../es python real_fit.py [n_seeds]"""
import json, math, os, sys, time
from multiprocessing import Pool

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.environ.get("RC_ENGINE_DIR") or os.path.expanduser("~/repos/reality-check-practice/engine"))
import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from rc_engine.tasks.tabletop import TabletopEnv

TASK = "bolt_and_nut_to_fixture"
W, H = 640, 360
PARTS = ["small_bolt", "large_bolt", "nut"]
_ENV = {}


def Rz(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def project(P, cam):
    R, t, f = cam
    pc = (P - t) @ R
    z = np.minimum(pc[:, 2], -1e-3)
    return np.c_[W / 2 - 0.5 + f * pc[:, 0] / -z, H / 2 - 0.5 - f * pc[:, 1] / -z]


def ray_table(uv, cam, z):
    R, t, f = cam
    dw = R @ np.array([(uv[0] + 0.5 - W / 2) / f, -(uv[1] + 0.5 - H / 2) / f, -1.0])
    return (t + (z - t[2]) / dw[2] * dw)[:2]


def moved(cam, p):
    R, t, f = cam
    Rd, _ = cv2.Rodrigues(np.asarray(p[3:], float))
    return R @ Rd, t + np.asarray(p[:3]), f


def iou(a, b, care=None):
    if care is not None:
        a, b = a & care, b & care
    u = (a | b).sum()
    return (a & b).sum() / u if u else 0.0


def mesh(m, g):
    i = m.geom_dataid[g]
    V = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]].astype(float)
    F = m.mesh_face[m.mesh_faceadr[i]:m.mesh_faceadr[i] + m.mesh_facenum[i]]
    return V, F


def filled(mask):
    """Fill holes (a nut's bore), so a part can be drawn as a few convex pieces."""
    out = np.zeros((H, W), np.uint8)
    cv2.drawContours(out, cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 1, -1)
    return out.astype(bool)


def hulls_roi(pts, cam, bbox):
    """Draw convex pieces at 2x inside bbox=(x0, y0, x1, y1) and keep fully covered pixels."""
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    mask = np.zeros((2 * bh, 2 * bw), np.uint8)
    for P in pts:
        uv = (np.clip(project(P, cam), -2000, 4000) - [x0, y0]) * 2 + 0.5
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(uv * 16).astype(np.int32)), 1, shift=4)
    return mask.reshape(bh, 2, bw, 2).min(axis=(1, 3)).astype(bool)


def fit_part(obs, cares, cams, pieces, z, R0):
    """obs/cares/cams: per camera. Returns (x, y, yaw, cost, evals); yaw is relative to R0."""
    # Crop each camera's masks to a padded ROI around the observed pixels (60x faster than full-frame).
    rois = []
    for o, k, c in zip(obs, cares, cams):
        ys, xs = np.nonzero(o)
        pad = 36
        x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
        y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
        rois.append((o[y0:y1, x0:x1], k[y0:y1, x0:x1], c, (x0, y0, x1, y1)))

    def cost(p):
        R, t = (Rz(p[2]) @ R0).T, [p[0], p[1], z]
        pts = [P @ R + t for P in pieces]
        return sum(1 - iou(hulls_roi(pts, c, bb), o, k) for o, k, c, bb in rois) / len(rois)
    big = int(np.argmax([o.sum() for o in obs]))
    ys, xs = np.nonzero(obs[big])
    c0 = ray_table([xs.mean(), ys.mean()], cams[big], z)
    off0 = (np.vstack(pieces) @ R0.T).mean(0)
    def start(a):
        o = Rz(a) @ off0
        return [c0[0] - o[0], c0[1] - o[1], a]
    best, n = [], 0
    for a in np.arange(24) * math.pi / 12:  # every 15 degrees: quick x,y slide, keep the best four
        r = minimize(lambda q: cost([q[0], q[1], a]), start(a)[:2], method="Powell", options={"xtol": 2e-3, "ftol": 2e-3, "maxfev": 40})
        best = sorted(best + [(r.fun, [r.x[0], r.x[1], a])], key=lambda t: t[0])[:4]; n += r.nfev
    out = None
    for _, x0 in best:
        r = minimize(cost, x0, method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 250})
        n += r.nfev
        if out is None or r.fun < out.fun:
            out = r
    return out.x[0], out.x[1], out.x[2], out.fun, n


def recalibrate(robot_obs, care, cam, pts):
    ys, xs = np.nonzero(robot_obs)
    pad = 40
    bb = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(W, int(xs.max()) + pad + 1), min(H, int(ys.max()) + pad + 1))
    x0, y0, x1, y1 = bb
    ro, rk = robot_obs[y0:y1, x0:x1], care[y0:y1, x0:x1]
    cost = lambda p: 1 - iou(hulls_roi(pts, moved(cam, p), bb), ro, rk)
    x = np.zeros(6)
    for _ in range(2):
        r = minimize(cost, x, method="Powell", options={"xtol": 1e-4, "ftol": 1e-5, "maxfev": 1500})
        x = r.x
    return moved(cam, x), cost(np.zeros(6)), r.fun


def trial(seed):
    if TASK not in _ENV:
        _ENV[TASK] = TabletopEnv(TASK)
    env = _ENV[TASK]
    env.reset(seed)
    m, d = env.model, env.data
    rng = np.random.default_rng(seed)
    root = m.body("base_link").id
    def on_robot(b):
        while b > 0:
            if b == root:
                return True
            b = m.body_parentid[b]
        return False
    robot_g = [g for g in range(m.ngeom) if on_robot(m.geom_bodyid[g]) and m.geom_group[g] < 3 and m.geom_dataid[g] >= 0]
    robot_pts = []
    for g in robot_g:  # each link's convex hull, in the world at the known joint angles
        V, _ = mesh(m, g)
        V = V[ConvexHull(V).vertices]
        robot_pts.append(V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    fix_b = m.body_mocapid.tolist().index(0)
    f = lambda c: 0.5 * H / math.tan(math.radians(m.cam_fovy[c]) / 2)
    true_cam, nom_cam, seg_body, seg_robot = {}, {}, {}, {}
    r = mujoco.Renderer(m, H, W)
    r.enable_segmentation_rendering()
    for cn in ["left", "right", "wrist"]:
        c = m.camera(cn).id
        true_cam[cn] = (d.cam_xmat[c].reshape(3, 3).copy(), d.cam_xpos[c].copy(), f(c))
        if cn != "wrist":
            Rn = np.zeros(9); mujoco.mju_quat2Mat(Rn, env._camera_base[1][c])  # noqa: SLF001
            nom_cam[cn] = (Rn.reshape(3, 3), env._camera_base[0][c].copy(), f(c))  # noqa: SLF001
        r.update_scene(d, camera=cn)
        seg = r.render()
        ids = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        seg_body[cn] = np.where(ids >= 0, m.geom_bodyid[np.clip(ids, 0, None)], -1)
        seg_robot[cn] = np.isin(ids, robot_g)
    r.close()
    part_px = {cn: np.isin(seg_body[cn], list(env.part_body.values())) for cn in seg_body}
    fix_px = {cn: seg_body[cn] == fix_b for cn in seg_body}

    cal_cam, cal = {}, {}
    for cn in ["left", "right"]:
        t0 = time.time()
        cal_cam[cn], c_before, c_after = recalibrate(seg_robot[cn], ~(fix_px[cn] | part_px[cn]), nom_cam[cn], robot_pts)
        cal[cn] = dict(robot_px=int(seg_robot[cn].sum()), cost_nominal=c_before, cost_fit=c_after, sec=time.time() - t0,
                       cam_err_mm_nominal=float(np.linalg.norm(nom_cam[cn][1] - true_cam[cn][1]) * 1e3),
                       cam_err_mm_fit=float(np.linalg.norm(cal_cam[cn][1] - true_cam[cn][1]) * 1e3))
    conds = {"left (true)": (["left"], true_cam), "right (true)": (["right"], true_cam),
             "left+right (true)": (["left", "right"], true_cam), "wrist at home (true)": (["wrist"], true_cam),
             "left+right (nominal)": (["left", "right"], nom_cam), "left+right (robot-corrected)": (["left", "right"], cal_cam)}
    rows = []
    for name in PARTS:
        b = env.part_body[name]
        pos, rot = env.part_pose(name)
        g = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_dataid[g] >= 0][0]
        V, _ = mesh(m, g)
        Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
        Vb = V @ Rg.reshape(3, 3).T + m.geom_pos[g]
        is_bolt = "bolt" in name
        if is_bolt:  # head and shank are each convex
            cut = env._parts[name].part.under_head_x  # noqa: SLF001
            pieces = [Vb[Vb[:, 0] >= cut - 1e-4], Vb[Vb[:, 0] <= cut + 1e-4]]
        else:
            pieces = [Vb]
        pieces = [P[ConvexHull(P).vertices] for P in pieces]
        flat = abs(rot[2, 0]) < 0.3 if is_bolt else abs(rot[2, 2]) > 0.9
        if not flat:
            rows.append(dict(seed=seed, part=name, skipped="not lying flat"))
            continue
        for cond, (cns, cams) in conds.items():
            obs, cares, cc = [], [], []
            for cn in cns:
                mk = (seg_body[cn] == b).astype(np.uint8)
                if mk.sum() < 80:
                    continue
                k = np.ones((3, 3), np.uint8)
                mk = cv2.dilate(mk, k) if rng.random() < 0.5 else cv2.erode(mk, k)
                # pixels of the robot, fixture and other parts are "don't care": they may hide this part
                care = ~((seg_robot[cn] | fix_px[cn] | part_px[cn]) & (seg_body[cn] != b))
                obs.append(filled(mk)); cares.append(care); cc.append(cams[cn])
            if not obs:
                rows.append(dict(seed=seed, part=name, cond=cond, skipped="not visible"))
                continue
            t0 = time.time()
            x, y, yaw, c, n = fit_part(obs, cares, cc, pieces, pos[2], rot)
            per = 60 if not is_bolt else 360
            ye = abs((math.degrees(yaw) + per / 2) % per - per / 2)
            rows.append(dict(seed=seed, part=name, cond=cond, pos_mm=float(math.hypot(x - pos[0], y - pos[1]) * 1e3),
                             dx_mm=float((x - pos[0]) * 1e3), dy_mm=float((y - pos[1]) * 1e3),
                             yaw_deg=float(min(ye, 180 - ye) if is_bolt else ye), flip=bool(is_bolt and ye > 90),
                             cost=float(c), evals=n, sec=time.time() - t0, px=int(sum(o.sum() for o in obs))))
    return dict(rows=rows, cal=cal, seed=seed)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    with Pool(8) as pool:
        res = pool.map(trial, range(100, 100 + n), chunksize=1)
    rows = [r for x in res for r in x["rows"]]
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_fit_results.json"), "w"))
    print("skipped (not lying flat):", sum(1 for r in rows if r.get("skipped") == "not lying flat"), "of", n * len(PARTS), "parts")
    print(f"{'cameras':30s} {'part':10s}  n  pos_mm med/p90/max    yaw_deg med/p90  flips  sec")
    for cond in dict.fromkeys(r["cond"] for r in rows if "cond" in r):
        for part in ["bolt", "nut", ""]:
            r = [x for x in rows if x.get("cond") == cond and "pos_mm" in x and part in x["part"]]
            if not r:
                continue
            p, y = np.array([x["pos_mm"] for x in r]), np.array([x["yaw_deg"] for x in r])
            print(f"{cond:30s} {part or 'all':10s} {len(r):2d}  {np.median(p):5.1f}/{np.percentile(p, 90):5.1f}/{p.max():5.1f}   "
                  f"{np.median(y):5.1f}/{np.percentile(y, 90):5.1f}     {sum(x['flip'] for x in r):2d}   {np.mean([x['sec'] for x in r]):.2f}")
    for cn in ["left", "right"]:
        c = [x["cal"][cn] for x in res]
        print(f"camera {cn}: robot {np.median([x['robot_px'] for x in c]):.0f} px; position error nominal "
              f"{np.median([x['cam_err_mm_nominal'] for x in c]):.1f} mm -> fitted {np.median([x['cam_err_mm_fit'] for x in c]):.1f} mm "
              f"(median); outline mismatch {np.median([x['cost_nominal'] for x in c]):.3f} -> {np.median([x['cost_fit'] for x in c]):.3f}; "
              f"{np.mean([x['sec'] for x in c]):.1f} s")
