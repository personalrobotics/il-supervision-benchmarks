"""#88 IGHA* PushT adapter check (spec.json): planning, goal ladder, cross-process determinism, fresh-space replay.

    IGHA_PYTHON tools/igha_pusht/check.py plan --ighastar ROOT --run RUN_DIR --name NAME [--box XY_PX ANGLE_RAD]
    IGHA_PYTHON tools/igha_pusht/check.py ladder --run RUN_DIR
    IGHA_PYTHON tools/igha_pusht/check.py determinism --ighastar ROOT --run RUN_DIR --name NAME
    IGHA_PYTHON tools/igha_pusht/check.py replay --run RUN_DIR --name NAME

ROOT is an IGHAStar clone at the pinned commit; IGHASTAR_SRC_DIR, PUSHT_CHIPMUNK_DIR, TORCH_EXTENSIONS_DIR and CPATH
are set by the caller (command.sh). plan: IGHA* from every development start to gym-pusht's goal, the box from
spec.json unless --box gives a ladder rung; plans go to NAME.npz (edge end states and controls, concatenated with
offsets) and NAME.json. ladder: applies the spec's frozen rule to the rung records ladder-<xy>.json. determinism: a
fresh process plans again and compares bit for bit. replay: each plan's controls are stepped through the fresh-space
transition, giving the demonstration; it must end in the box and track the planner's poses within the tolerance.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "spec.json").read_text())
IGHA, GOAL, CHECK = SPEC["ighastar"], SPEC["goal"], SPEC["check"]
TOL = CHECK["replay_tolerance"]
KP, KV, DT = 100.0, 20.0, 0.01


def log(msg: str):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}", flush=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*a, cwd=HERE):
    return subprocess.run(["git", "-C", str(cwd), *a], capture_output=True, text=True, check=True).stdout.strip()


def write_json(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def identity(root: str | None = None) -> dict:
    import importlib.metadata as m
    out = {"code": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
           "gym_pusht": m.version("gym-pusht"), "pymunk": m.version("pymunk")}
    if (out["gym_pusht"], out["pymunk"]) != (SPEC["env"]["gym_pusht"], SPEC["env"]["pymunk"]):
        sys.exit(f"refused: gym-pusht {out['gym_pusht']}, pymunk {out['pymunk']} are not the spec's")
    if root:
        out["ighastar_commit"] = git("rev-parse", "HEAD", cwd=root)
        out["ighastar_dirty"] = bool(git("status", "--porcelain", "--untracked-files=no", cwd=root))
        if out["ighastar_commit"] != IGHA["commit"] or out["ighastar_dirty"]:
            sys.exit("refused: the IGHAStar clone is not the pinned commit, unmodified")
    return out


def pusht():
    import gymnasium as gym
    import gym_pusht  # noqa: F401
    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    return env, env.unwrapped


def read(c) -> np.ndarray:
    a, b = c.agent, c.block
    return np.array([a.position.x, a.position.y, b.position.x, b.position.y, b.angle % (2 * np.pi),
                     a.velocity.x, a.velocity.y, b.velocity.x, b.velocity.y, b.angular_velocity], np.float32)


def load(c, s):
    # the order of IGHAStar's pusht_physics::load_snapshot
    s = [float(x) for x in s]
    c.agent.velocity = (s[5], s[6])
    c.block.angle = s[4]
    c.block.position = (s[2], s[3])
    c.block.velocity = (s[7], s[8])
    c.block.angular_velocity = s[9]
    c.agent.position = (s[0], s[1])


def step(c, s: np.ndarray, u: np.ndarray, n_sub: int) -> np.ndarray:
    """The fresh-space transition: rebuild the space, load s, hold target u for n_sub PD substeps."""
    c._setup()
    load(c, s)
    for _ in range(n_sub):
        p, v = c.agent.position, c.agent.velocity
        c.agent.velocity = (v.x + (KP * (u[0] - p.x) - KV * v.x) * DT, v.y + (KP * (u[1] - p.y) - KV * v.y) * DT)
        c.space.step(DT)
    return read(c)


def ang_err(a, b):
    d = a - b
    return np.abs(np.arctan2(np.sin(d), np.cos(d)))


def in_box(s, box) -> bool:
    g = GOAL["pose"]
    return bool(abs(s[2] - g[0]) <= box[0] and abs(s[3] - g[1]) <= box[0] and ang_err(s[4], g[2]) <= box[1])


def coverage(c, s) -> float:
    c._setup()
    load(c, s)
    return float(c._get_coverage())


def config(root: str, box) -> dict:
    import yaml
    cfg = yaml.safe_load(open(Path(root) / IGHA["config"]))
    info = cfg["experiment_info_default"]
    for k, v in IGHA["overrides"].items():
        d = info
        *path, last = k.split(".")
        for p in path:
            d = d[p]
        d[last] = v
    info["epsilon"][2] = info["epsilon"][3] = float(box[0])
    info["epsilon"][4] = float(box[1])
    return cfg


def starts() -> np.ndarray:
    return np.arange(CHECK["start_seed"], CHECK["start_seed"] + CHECK["n_starts"])


def plan_all(root: str, box) -> tuple:
    import torch
    sys.path.insert(0, root)
    from ighastar.scripts.common_utils import create_planner
    if not create_planner.__code__.co_filename.startswith(str(Path(root).resolve())):
        sys.exit("refused: create_planner does not come from the pinned clone")
    cfg = config(root, box)
    info = cfg["experiment_info_default"]
    n_sub = int(info["node_info"]["n_substeps"])
    planner = create_planner(cfg, bidirectional=False)
    env, c = pusht()
    goal = torch.tensor([GOAL["pose"][0], GOAL["pose"][1], GOAL["pose"][0], GOAL["pose"][1], GOAL["pose"][2],
                         0, 0, 0, 0, 0], dtype=torch.float32)
    rows, ends, ctrls = [], [], []
    for seed in starts():
        env.reset(seed=int(seed))
        s0 = read(c)
        t = time.time()
        ok = bool(planner.search(torch.tensor(s0), goal, torch.zeros(1), info["max_expansions"], info["hysteresis"],
                                 True))
        row = {"seed": int(seed), "start": s0.tolist(), "success": ok, "search_seconds": time.time() - t,
               "expansions": int(planner.get_profiler_info()[7]), "n_edges": 0}
        if ok:
            # goal-first and start excluded; flipped, edge k is rows k*n_sub .. k*n_sub + n_sub - 1, driven by C[k*n_sub]
            P, C = (np.flip(x.numpy(), 0).copy() for x in planner.get_best_path_with_controls())
            assert P.shape[0] % n_sub == 0, P.shape
            k = P.shape[0] // n_sub
            assert all(np.all(C[j * n_sub:(j + 1) * n_sub] == C[j * n_sub]) for j in range(k))
            e = P[n_sub - 1::n_sub, :10].astype(np.float32)
            ends.append(e)
            ctrls.append(C[0::n_sub, :2].astype(np.float32))
            row.update(n_edges=k, planner_end_in_box=in_box(e[-1], box), planner_end_coverage=coverage(c, e[-1]))
        rows.append(row)
        log(json.dumps({k: row[k] for k in ("seed", "success", "search_seconds", "expansions", "n_edges")}))
    return rows, ends, ctrls, n_sub


def save_plans(path: Path, rows, ends, ctrls, n_sub):
    n = np.array([r["n_edges"] for r in rows])
    np.savez(path, seed=np.array([r["seed"] for r in rows]), start=np.array([r["start"] for r in rows], np.float32),
             success=np.array([r["success"] for r in rows]), n_edges=n, offset=np.concatenate([[0], np.cumsum(n)]),
             ends=np.concatenate(ends) if ends else np.zeros((0, 10), np.float32),
             controls=np.concatenate(ctrls) if ctrls else np.zeros((0, 2), np.float32), n_substeps=n_sub)


def plan(args):
    out = Path(args.run)
    out.mkdir(parents=True, exist_ok=True)
    ident = identity(args.ighastar)
    box = tuple(args.box) if args.box else (GOAL["box"]["xy_px"], GOAL["box"]["angle_rad"])
    t0 = time.time()
    rows, ends, ctrls, n_sub = plan_all(args.ighastar, box)
    save_plans(out / f"{args.name}.npz", rows, ends, ctrls, n_sub)
    ok = [r for r in rows if r["success"]]
    rec = {"schema": "ilsb.igha_pusht.plan 1", **ident, "box": list(box), "plans_sha256": sha(out / f"{args.name}.npz"),
           "starts": len(rows), "solved": len(ok), "planner_end_in_box": sum(r["planner_end_in_box"] for r in ok),
           "search_seconds": {"median": float(np.median([r["search_seconds"] for r in rows])),
                              "max": float(max(r["search_seconds"] for r in rows))},
           "planner_end_coverage_median": float(np.median([r["planner_end_coverage"] for r in ok])) if ok else None,
           "edges_median": float(np.median([r["n_edges"] for r in ok])) if ok else None,
           "seconds": time.time() - t0, "rows": rows}
    write_json(out / f"{args.name}.json", rec)
    log(json.dumps({k: v for k, v in rec.items() if k != "rows"}))


def ladder(args):
    out = Path(args.run)
    L = GOAL["ladder"]
    rungs = []
    for xy, th in L["rungs"]:
        r = json.loads((out / f"ladder-{xy}.json").read_text())
        if r["box"] != [xy, th] or r["starts"] != CHECK["n_starts"]:
            sys.exit(f"refused: ladder-{xy}.json is not rung ({xy}, {th})")
        rungs.append({"box": [xy, th], "solved": r["solved"], "plans_sha256": r["plans_sha256"], "code": r["code"],
                      "dirty": r["dirty"], "planner_end_coverage_median": r["planner_end_coverage_median"]})
    need = int(np.ceil(0.9 * CHECK["n_starts"]))
    chosen = next((r["box"] for r in rungs if r["solved"] >= need), None)
    rec = {"schema": "ilsb.igha_pusht.ladder 1", "rule": L["rule"], "required_solved": need, "rungs": rungs,
           "chosen": chosen, "spec_box": [GOAL["box"]["xy_px"], GOAL["box"]["angle_rad"]],
           "chosen_is_spec_box": chosen == [GOAL["box"]["xy_px"], GOAL["box"]["angle_rad"]]}
    write_json(out / "ladder.json", rec)
    log(json.dumps(rec))


def load_plans(path: Path) -> dict:
    return dict(np.load(path))


def determinism(args):
    out = Path(args.run)
    ident = identity(args.ighastar)
    saved = load_plans(out / f"{args.name}.npz")
    box = json.loads((out / f"{args.name}.json").read_text())["box"]
    rows, ends, ctrls, n_sub = plan_all(args.ighastar, box)
    save_plans(out / f"{args.name}-again.npz", rows, ends, ctrls, n_sub)
    again = load_plans(out / f"{args.name}-again.npz")
    eq = {k: bool(np.array_equal(saved[k], again[k])) for k in saved}
    rec = {"schema": "ilsb.igha_pusht.determinism 1", **ident, "plans_sha256": sha(out / f"{args.name}.npz"),
           "again_sha256": sha(out / f"{args.name}-again.npz"), "bitwise_equal": eq, "passed": all(eq.values()),
           "search_seconds": [r["search_seconds"] for r in rows]}
    write_json(out / f"{args.name}-determinism.json", rec)
    log(json.dumps({k: v for k, v in rec.items() if k != "search_seconds"}))
    if not rec["passed"]:
        sys.exit(1)


def replay(args):
    out = Path(args.run)
    ident = identity()
    p = load_plans(out / f"{args.name}.npz")
    box = json.loads((out / f"{args.name}.json").read_text())["box"]
    n_sub = int(p["n_substeps"])
    _, c = pusht()
    rows = []
    for i, seed in enumerate(p["seed"]):
        if not p["success"][i]:
            continue
        E = p["ends"][p["offset"][i]:p["offset"][i + 1]]
        U = p["controls"][p["offset"][i]:p["offset"][i + 1]]
        s, exact, pose_exact = p["start"][i], 0, 0
        err = {"block_xy_px": 0.0, "block_angle_rad": 0.0, "agent_xy_px": 0.0}
        for e, u in zip(E, U):
            s = step(c, s, u, n_sub)
            exact += bool(np.array_equal(s, e))
            pose_exact += bool(np.array_equal(s[:5], e[:5]))
            err["block_xy_px"] = max(err["block_xy_px"], float(np.abs(s[2:4] - e[2:4]).max()))
            err["block_angle_rad"] = max(err["block_angle_rad"], float(ang_err(s[4], e[4])))
            err["agent_xy_px"] = max(err["agent_xy_px"], float(np.abs(s[0:2] - e[0:2]).max()))
        rows.append({"seed": int(seed), "edges": len(E), "bitwise_equal_edges": exact,
                     "bitwise_equal_pose_edges": pose_exact, **err, "within": all(err[k] <= TOL[k] for k in TOL),
                     "end_in_box": in_box(s, box), "end_coverage": coverage(c, s)})
    rec = {"schema": "ilsb.igha_pusht.replay 1", **ident, "plans_sha256": sha(out / f"{args.name}.npz"), "box": box,
           "plans": len(rows), "edges": sum(r["edges"] for r in rows),
           "bitwise_equal_edges": sum(r["bitwise_equal_edges"] for r in rows),
           "bitwise_equal_pose_edges": sum(r["bitwise_equal_pose_edges"] for r in rows), "tolerance": TOL,
           "within": sum(r["within"] for r in rows), "end_in_box": sum(r["end_in_box"] for r in rows),
           "max_err": {k: max((r[k] for r in rows), default=0.0) for k in TOL}, "rows": rows}
    rec["passed"] = rec["within"] == rec["plans"] and rec["end_in_box"] == rec["plans"]
    write_json(out / f"{args.name}-replay.json", rec)
    log(json.dumps({k: v for k, v in rec.items() if k != "rows"}))
    if not rec["passed"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("plan", "ladder", "determinism", "replay"))
    ap.add_argument("--ighastar")
    ap.add_argument("--run", required=True)
    ap.add_argument("--name")
    ap.add_argument("--box", type=float, nargs=2)
    args = ap.parse_args()
    {"plan": plan, "ladder": ladder, "determinism": determinism, "replay": replay}[args.command](args)


if __name__ == "__main__":
    main()
