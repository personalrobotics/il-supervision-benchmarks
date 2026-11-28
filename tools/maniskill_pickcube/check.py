"""#88 ManiSkill PickCube-v1 adapter check (spec.json): expert episodes, fresh-process replay, and state restoration.

    MANISKILL_PYTHON tools/maniskill_pickcube/check.py run --expert CKPT --run RUN_DIR
    MANISKILL_PYTHON tools/maniskill_pickcube/check.py replay --expert CKPT --run RUN_DIR
    MANISKILL_PYTHON tools/maniskill_pickcube/check.py restore --run RUN_DIR
    MANISKILL_PYTHON tools/maniskill_pickcube/check.py competence --expert CKPT --run RUN_DIR

Every step uses the fresh-restore transition (spec.json "transition"): a reset that rebuilds the scene, the full
state, one action.
Live CPU PhysX keeps contact and solver state that set_state_dict does not restore, so only this transition is a
function of the saved state.
run: the published PPO expert (deterministic mean) acts from development seeds for the full 50 steps; every
simulator state, TCP position and action is saved to episodes.npz.
replay: a fresh process regenerates every episode from its seed and must match episodes.npz bit for bit.
restore: from every step of every saved episode, continuations through a foreign reset seed step the saved actions
for K steps; cube pose, TCP position and joint positions are compared with the episode against the tolerance frozen
in spec.json.
competence: the expert on the confirmation seeds must reach the frozen success floor.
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
ENV, EXPERT, CHECK = SPEC["env"], SPEC["expert"], SPEC["check"]
REST, COMP, TRANS = CHECK["restoration"], SPEC["competence"], SPEC["transition"]
KEYS = (("actors", "cube"), ("actors", "goal_site"), ("actors", "table-workspace"), ("articulations", "panda"))


def log(msg: str):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}", flush=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True, check=True).stdout.strip()


def identity() -> dict:
    import mani_skill
    import sapien
    import torch
    if (mani_skill.__version__, sapien.__version__) != (ENV["mani_skill"], ENV["sapien"]):
        sys.exit(f"refused: mani_skill {mani_skill.__version__}, sapien {sapien.__version__} are not the spec's")
    return {"code": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
            "mani_skill": mani_skill.__version__, "sapien": sapien.__version__, "torch": torch.__version__}


def write_json(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def make_env():
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    import torch
    torch.set_num_threads(1)
    env = gym.make(ENV["id"], obs_mode=ENV["obs_mode"], control_mode=ENV["control_mode"],
                   sim_backend=ENV["sim_backend"], num_envs=1, render_mode=None)
    return env, env.unwrapped


def expert(path: str):
    import torch
    if sha(Path(path)) != EXPERT["sha256"]:
        sys.exit("refused: the expert checkpoint is not the spec's")
    sd = torch.load(path, map_location="cpu")
    pi = torch.nn.Sequential(torch.nn.Linear(42, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256), torch.nn.Tanh(),
                             torch.nn.Linear(256, 256), torch.nn.Tanh(), torch.nn.Linear(256, 4))
    pi.load_state_dict({k[len("actor_mean."):]: v for k, v in sd.items() if k.startswith("actor_mean.")})
    return pi.eval()


def flat(u) -> np.ndarray:
    sd = u.get_state_dict()
    return np.concatenate([np.asarray(sd[a][b].cpu()).reshape(-1) for a, b in KEYS]).astype(np.float32)


def unflat(torch, x: np.ndarray) -> dict:
    out, i = {"actors": {}, "articulations": {}}, 0
    for a, b in KEYS:
        n = 31 if a == "articulations" else 13
        out[a][b] = torch.as_tensor(x[i:i + n][None])
        i += n
    return out


def step(env, u, x: np.ndarray, a, reset_seed: int):
    """The fresh-restore transition: (x, a) -> next state, observation, info."""
    import torch
    env.reset(seed=reset_seed, options={"reconfigure": True})
    u.set_state_dict(unflat(torch, x))
    obs, _, _, _, info = env.step(a)
    return flat(u), obs, info


def episodes(pi, starts) -> dict:
    """Every state x_0..x_T and TCP position, and every action a_t with the success and grasp flags after it."""
    import torch
    env, u = make_env()
    T = ENV["max_steps"]
    rec = {k: [] for k in ("state", "tcp", "action", "success", "grasped")}
    for start in starts:
        obs, _ = env.reset(seed=int(start))
        xs, tcps, acts, succ, grasp = [flat(u)], [np.asarray(u.agent.tcp.pose.p[0])], [], [], []
        for _ in range(T):
            with torch.no_grad():
                a = pi(obs.float()).clamp(-1, 1)
            x, obs, info = step(env, u, xs[-1], a, TRANS["reset_seed"])
            xs.append(x)
            tcps.append(np.asarray(u.agent.tcp.pose.p[0]))
            acts.append(a[0].numpy())
            succ.append(bool(info["success"].item()))
            grasp.append(bool(info["is_grasped"].item()))
        for k, v in zip(rec, (xs, tcps, acts, succ, grasp)):
            rec[k].append(np.array(v))
        log(f"start {start}: success ever {any(succ)}, at end {succ[-1]}")
    return {k: np.stack(v) for k, v in rec.items()}


def starts() -> np.ndarray:
    return np.arange(CHECK["start_seed"], CHECK["start_seed"] + CHECK["n_episodes"])


def run(args):
    out = Path(args.run)
    out.mkdir(parents=True, exist_ok=True)
    ident = identity()
    t0 = time.time()
    e = episodes(expert(args.expert), starts())
    np.savez(out / "episodes.npz", start=starts(), **e)
    s = e["success"]
    rec = {"schema": "ilsb.maniskill_pickcube.run 1", **ident, "expert_sha256": EXPERT["sha256"],
           "episodes_sha256": sha(out / "episodes.npz"), "episodes": len(s),
           "success_ever": int(s.any(1).sum()), "success_at_end": int(s[:, -1].sum()), "seconds": time.time() - t0}
    write_json(out / "run.json", rec)
    log(json.dumps(rec))


def replay(args):
    out = Path(args.run)
    ident = identity()
    saved = np.load(out / "episodes.npz")
    e = episodes(expert(args.expert), saved["start"])
    eq = {k: bool(np.array_equal(e[k], saved[k])) for k in e}
    rec = {"schema": "ilsb.maniskill_pickcube.replay 1", **ident, "episodes_sha256": sha(out / "episodes.npz"),
           "bitwise_equal": eq, "max_abs_diff": {k: float(np.abs(e[k].astype(float) - saved[k]).max()) for k in e},
           "passed": all(eq.values())}
    write_json(out / "replay.json", rec)
    log(json.dumps(rec))
    if not rec["passed"]:
        sys.exit(1)


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    d = np.abs((q1 * q2).sum(-1) / (np.linalg.norm(q1, axis=-1) * np.linalg.norm(q2, axis=-1)))
    return 2 * np.arccos(np.clip(d, 0, 1))


def restore(args):
    import torch
    out = Path(args.run)
    ident = identity()
    saved = np.load(out / "episodes.npz")
    X, TCP, A, G = saved["state"], saved["tcp"], saved["action"], saved["grasped"]
    K, tol = REST["continuation_steps"], REST["tolerance"]
    env, u = make_env()
    rows = []
    t0 = time.time()
    for i, start in enumerate(saved["start"]):
        for t in range(len(A[i]) - K + 1):
            err, x, exact = {k: 0.0 for k in tol}, X[i, t], True
            for k in range(K):
                x, _, _ = step(env, u, x, torch.as_tensor(A[i, t + k][None]), int(start) + 1_000_000)
                ref = X[i, t + k + 1]
                exact &= bool(np.array_equal(x, ref))
                err["cube_position_m"] = max(err["cube_position_m"], float(np.abs(x[0:3] - ref[0:3]).max()))
                err["cube_rotation_rad"] = max(err["cube_rotation_rad"], float(quat_angle(x[3:7], ref[3:7])))
                err["tcp_position_m"] = max(err["tcp_position_m"], float(np.abs(
                    np.asarray(u.agent.tcp.pose.p[0]) - TCP[i, t + k + 1]).max()))
                q = slice(39 + 13, 39 + 13 + 9)
                err["panda_qpos_rad"] = max(err["panda_qpos_rad"], float(np.abs(x[q] - ref[q]).max()))
            rows.append({"start": int(start), "t": t, "grasped_in_window": bool(G[i, t:t + K].any()),
                         "exact": exact, **err,
                         "within": all(err[k] <= tol[k] for k in tol)})
        log(f"start {start}: {sum(r['within'] for r in rows if r['start'] == start)} of "
            f"{sum(r['start'] == start for r in rows)} continuations within tolerance")
    within = [r["within"] for r in rows]
    rec = {"schema": "ilsb.maniskill_pickcube.restore 1", **ident, "episodes_sha256": sha(out / "episodes.npz"),
           "continuation_steps": K, "tolerance": tol, "continuations": len(rows), "within": int(sum(within)),
           "bitwise_equal": int(sum(r["exact"] for r in rows)),
           "error_quantiles": {k: {q: float(np.percentile([r[k] for r in rows], q)) for q in (50, 90, 99, 100)}
                               for k in tol},
           "within_by_phase": {ph: [int(sum(r["within"] for r in rows if r["grasped_in_window"] == g)),
                                    int(sum(r["grasped_in_window"] == g for r in rows))]
                               for ph, g in (("free", False), ("grasp", True))},
           "failing_episodes": sorted({r["start"] for r in rows if not r["within"]}),
           "seconds": time.time() - t0, "passed": all(within)}
    write_json(out / "restore.json", rec)
    np.savez(out / "restore.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    log(json.dumps({k: v for k, v in rec.items() if k != "failing_episodes"}))
    if not rec["passed"]:
        sys.exit(1)


def competence(args):
    out = Path(args.run)
    out.mkdir(parents=True, exist_ok=True)
    ident = identity()
    starts_c = np.arange(COMP["start_seed"], COMP["start_seed"] + COMP["n_episodes"])
    e = episodes(expert(args.expert), starts_c)
    np.savez(out / "competence.npz", start=starts_c, **e)
    end = e["success"][:, -1]
    rec = {"schema": "ilsb.maniskill_pickcube.competence 1", **ident, "expert_sha256": EXPERT["sha256"],
           "competence_sha256": sha(out / "competence.npz"), "episodes": len(end), "success_at_end": int(end.sum()),
           "success_ever": int(e["success"].any(1).sum()), "floor": COMP["floor"],
           "passed": bool(end.mean() >= COMP["floor"])}
    write_json(out / "competence.json", rec)
    log(json.dumps(rec))
    if not rec["passed"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("run", "replay", "restore", "competence"))
    ap.add_argument("--expert")
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    {"run": run, "replay": replay, "restore": restore, "competence": competence}[args.command](args)


if __name__ == "__main__":
    main()
