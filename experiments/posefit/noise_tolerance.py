"""How much pose error does the privileged fixture expert tolerate? Real cell (engine from the pack).
Each episode every part's reported pose gets a constant offset (fixed length, random direction) and a yaw
error (fixed size, random sign); the engine still scores with true poses.
Run: PYTHONPATH=../es python noise_tolerance.py [n_seeds]"""
import json, math, os, sys
from multiprocessing import Pool

import numpy as np
import rollout
from fixture_expert import INIT, FixtureExpert
from rc_engine.schema import JointDelta

TASK = "bolt_and_nut_to_fixture"
LEVELS = [(0, 0), (2, 1), (5, 2), (10, 4), (20, 6)]  # (mm, degrees)


def run(args):
    seed, mm, deg = args
    env = rollout.get_env(TASK)
    env.reset(seed)
    rng = np.random.default_rng(seed * 97 + mm)
    true_pose, bias = env.part_pose, {}

    def noisy(name, data=None):
        pos, rot = true_pose(name, data)
        if name not in bias:
            a = rng.uniform(0, 2 * math.pi)
            y = math.radians(deg) * rng.choice([-1, 1])
            Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
            bias[name] = (np.array([math.cos(a), math.sin(a), 0]) * mm / 1000, Rz)
        d, Rz = bias[name]
        return pos + d, Rz @ rot

    x = FixtureExpert(env, INIT)
    r = None
    for t in range(1200):
        env.part_pose = noisy
        try:
            dq, g = x.act()
        finally:
            env.part_pose = true_pose
        r = env.step(JointDelta(values=tuple(float(v) for v in dq), gripper=float(g)))
        if r.done:
            break
    return dict(seed=seed, mm=mm, deg=deg, success=bool(r.success), score=float(r.score), steps=t + 1,
                goals=[bool(gs.met) for gs in env.evaluate().goals])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    jobs = [(100 + s, mm, deg) for mm, deg in LEVELS for s in range(n)]
    with Pool(8) as pool:
        rows = pool.map(run, jobs, chunksize=1)
    json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "noise_tolerance_results.json"), "w"))
    print("offset_mm yaw_deg  success  bolt_seated nut_seated  mean_score")
    for mm, deg in LEVELS:
        r = [x for x in rows if x["mm"] == mm]
        print(f"{mm:9d} {deg:7d}  {sum(x['success'] for x in r):2d}/{len(r)}    {sum(x['goals'][0] for x in r):2d}/{len(r)}       "
              f"{sum(x['goals'][1] for x in r):2d}/{len(r)}      {np.mean([x['score'] for x in r]):.1f}")
