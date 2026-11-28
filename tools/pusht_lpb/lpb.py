"""#92 Step 1: state-based Latent Policy Barrier on #50's PushT Diffusion Policy, and its fixed-noise smoke (smoke.json).

    LEROBOT_PYTHON tools/pusht_lpb/lpb.py fit --train ROOT --held-out ROOT --checkpoint CKPT --run RUN_DIR
    LEROBOT_PYTHON tools/pusht_lpb/lpb.py calibrate --checkpoint CKPT --run RUN_DIR
    LEROBOT_PYTHON tools/pusht_lpb/lpb.py smoke --checkpoint CKPT --run RUN_DIR [--out RECORD.json]
    LEROBOT_PYTHON tools/pusht_lpb/lpb.py threshold --train ROOT --checkpoint CKPT --run RUN_DIR [--out RECORD.json]

The state is the policy's own normalized observation, [observation.state, observation.environment_state] (18 values).
fit: the dynamics model maps both observation frames [o_{t-1}, o_t] and the eight actions LeRobot executes from o_t
(horizon slots 1-8, a_t..a_{t+7}) to o_{t+8} - o_t, all normalized; it is fit on the training episodes only, and the
training frames are the demonstration set every distance is measured against.
calibrate: the frozen policy, driven as lerobot-eval drives it, rolls out from development starts no other study
uses; each chunk boundary's current-frame distance is recorded, and the threshold is their 95th percentile.
smoke: at one boundary below and one above the threshold, from the same torch seed, stock LeRobot sampling is compared
with the guided sampler disabled, enabled below the threshold, triggered with scale 0, and triggered with scale 0.05.
The guided sampler computes its x0 estimate in closed form rather than calling the scheduler a second time, so it makes
exactly stock LeRobot's random draws: every case except the last must be bitwise identical to stock.
threshold (Step 2, step2.json): the episode-weighted 95th-percentile threshold over the same development boundaries,
its trigger fractions, and the median change between consecutive executed chunks in the training demonstrations.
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools/pusht_recovery"))
sys.path.insert(0, str(ROOT / "tools/pusht_v2"))
import stage_b2 as B  # noqa: E402
from oracle_probe import make_env  # noqa: E402

SPEC = json.loads((HERE / "smoke.json").read_text())
STEP2 = json.loads((HERE / "step2.json").read_text())
DYN, GUIDE, CAL, SMOKE = SPEC["dynamics"], SPEC["guidance"], SPEC["calibration"], SPEC["smoke"]
S0, S1 = SPEC["policy"]["executed_slots"]
N_EXEC = S1 - S0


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


def write_json(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(path)


def check_checkpoint(ckpt: Path) -> str:
    got = sha(ckpt / "model.safetensors")
    if got != SPEC["policy"]["model_sha256"]:
        sys.exit(f"refused: the checkpoint is not #50's {SPEC['policy']['unit']} ({got[:12]})")
    return got


def seed_of(*key) -> int:
    return int(np.random.SeedSequence([92, *key]).generate_state(1, np.uint32)[0])


# ---------- normalized states ----------

def normalized(pol, agent: np.ndarray, kp: np.ndarray, action: np.ndarray | None = None) -> tuple:
    """(N, 2), (N, 16)[, (N, 2)] raw -> (N, 18) state[, (N, 2) action], through the checkpoint's own preprocessor."""
    torch = pol.torch
    obs = pol.prep({"agent_pos": agent.astype(np.float64), "environment_state": kp.astype(np.float64)})
    obs["task"] = [""] * len(agent)
    if action is not None:
        obs["action"] = torch.as_tensor(action, dtype=torch.float32)
    b = pol.pre(obs)
    s = torch.cat([b["observation.state"], b["observation.environment_state"]], -1).float().cpu().numpy()
    return (s, b["action"].float().cpu().numpy()) if action is not None else (s,)


def episodes(root: str) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    hf = LeRobotDataset("local/split", root=root).hf_dataset.with_format("numpy")
    cols = {k: np.stack(hf[k]) for k in ("observation.state", "observation.environment_state", "action",
                                         "episode_index", "frame_index")}
    order = np.lexsort((cols["frame_index"], cols["episode_index"]))
    return {k: v[order] for k, v in cols.items()}


def pairs(s: np.ndarray, a: np.ndarray, ep: np.ndarray) -> tuple:
    """Every (t-1, t, a_t..a_{t+7}) -> o_{t+8} - o_t within one episode; o_{-1} = o_0."""
    xs, ys = [], []
    for e in np.unique(ep):
        r = np.flatnonzero(ep == e)
        se, ae = s[r], a[r]
        for t in range(len(r) - N_EXEC):
            xs.append(np.concatenate([se[max(t - 1, 0)], se[t], ae[t:t + N_EXEC].reshape(-1)]))
            ys.append(se[t + N_EXEC] - se[t])
    return np.array(xs, np.float32), np.array(ys, np.float32)


def dynamics_net(torch, d_in: int, d_out: int):
    layers, d = [], d_in
    for h in DYN["hidden"]:
        layers += [torch.nn.Linear(d, h), torch.nn.SiLU()]
        d = h
    return torch.nn.Sequential(*layers, torch.nn.Linear(d, d_out))


def load_dynamics(torch, run: Path, device: str):
    blob = torch.load(run / "dynamics.pt", map_location=device)
    net = dynamics_net(torch, blob["d_in"], blob["d_out"]).to(device)
    net.load_state_dict(blob["state_dict"])
    return net.eval()


# ---------- fit ----------

def fit(args):
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint)
    model_sha = check_checkpoint(ckpt)
    pol = B.Policy(ckpt, device="cpu")
    torch = pol.torch
    out = {}
    for role, root in (("train", args.train), ("held_out", args.held_out)):
        d = episodes(root)
        n_ep, n_fr = len(np.unique(d["episode_index"])), len(d["episode_index"])
        if (n_ep, n_fr) != (SPEC["data"][f"{role}_episodes"], SPEC["data"][f"{role}_frames"]):
            sys.exit(f"refused: {role} has {n_ep} episodes and {n_fr} frames, not the protocol's")
        s, a = normalized(pol, d["observation.state"], d["observation.environment_state"], d["action"])
        back = pol.post(torch.as_tensor(a)).numpy()
        out[role] = {"s": s, "a": a, "ep": d["episode_index"], "frames": n_fr, "episodes": n_ep,
                     "action_roundtrip_max_err": float(np.abs(back - d["action"]).max()),
                     "action_norm_range": [float(a.min()), float(a.max())]}
    np.savez(run / "demonstrations.npz", state=out["train"]["s"], episode=out["train"]["ep"])
    xtr, ytr = pairs(out["train"]["s"], out["train"]["a"], out["train"]["ep"])
    xho, yho = pairs(out["held_out"]["s"], out["held_out"]["a"], out["held_out"]["ep"])
    torch.manual_seed(DYN["seed"])
    net = dynamics_net(torch, xtr.shape[1], ytr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=DYN["optimizer"]["lr"])
    X, Y = torch.from_numpy(xtr), torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(DYN["seed"])
    t0 = time.time()
    for epoch in range(DYN["epochs"]):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), DYN["batch_size"]):
            j = perm[i:i + DYN["batch_size"]]
            loss = ((net(X[j]) - Y[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (epoch + 1) % 20 == 0:
            log(f"epoch {epoch + 1} train mse {float(loss):.3e}")
    with torch.no_grad():
        mse = {r: float(((net(torch.from_numpy(x)) - torch.from_numpy(y)) ** 2).mean()) for r, x, y in
               (("train", xtr, ytr), ("held_out", xho, yho))}
    zero = {r: float((y ** 2).mean()) for r, y in (("train", ytr), ("held_out", yho))}
    torch.save({"state_dict": net.state_dict(), "d_in": xtr.shape[1], "d_out": ytr.shape[1]}, run / "dynamics.pt")
    rec = {"schema": "ilsb.pusht_lpb.fit 1", "code": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
           "model_sha256": model_sha, "dynamics_sha256": sha(run / "dynamics.pt"),
           "demonstrations_sha256": sha(run / "demonstrations.npz"),
           "pairs": {"train": len(xtr), "held_out": len(xho)}, "mse": mse, "zero_delta_mse": zero,
           "fit_seconds": time.time() - t0,
           **{f"{r}_{k}": out[r][k] for r in out for k in ("frames", "episodes", "action_roundtrip_max_err",
                                                          "action_norm_range")}}
    write_json(run / "fit.json", rec)
    log(json.dumps(rec))


# ---------- calibrate ----------

def nearest(torch, x, demo):
    """Distance from each row of x to its nearest demonstration frame (differentiable in x). Written out rather than
    torch.cdist so its backward runs under deterministic algorithms."""
    return ((x[:, None] - demo[None]) ** 2).sum(-1).min(-1).values.sqrt()


def calibrate(args):
    run = Path(args.run)
    ckpt = Path(args.checkpoint)
    model_sha = check_checkpoint(ckpt)
    pol, env = B.Policy(ckpt, device="cuda"), make_env()
    torch = pol.torch
    demo = torch.from_numpy(np.load(run / "demonstrations.npz")["state"]).cuda()
    rows = {k: [] for k in ("start", "step", "chunk", "seed", "distance", "hist")}
    successes, t0 = 0, time.time()
    for start in range(CAL["start_seed"], CAL["start_seed"] + CAL["n_episodes"]):
        env.reset(seed=start)
        pol.policy.reset()
        cur = B.obs_of(env)
        prev = cur
        for i in range(CAL["max_steps"]):
            s = None
            if pol.needs_chunk():
                k = i // N_EXEC
                s = seed_of(start, k)
                h, = normalized(pol, np.stack([prev[0], cur[0]]), np.stack([prev[1], cur[1]]))
                d = float(nearest(torch, torch.from_numpy(h[1:]).cuda(), demo)[0])
                for key, v in zip(rows, (start, i, k, s, d, h)):
                    rows[key].append(v)
            a = pol.act(*cur, s)
            _, _, _, _, info = env.step(a)
            prev, cur = cur, B.obs_of(env)
            if info["is_success"]:
                successes += 1
                break
        log(f"start {start}: {i + 1} steps, success {bool(info['is_success'])}")
    dist = np.array(rows["distance"])
    threshold = float(np.percentile(dist, CAL["percentile"]))
    np.savez(run / "calibration.npz", **{k: np.array(v) for k, v in rows.items()})
    rec = {"schema": "ilsb.pusht_lpb.calibration 1", "code": git("rev-parse", "HEAD"),
           "dirty": bool(git("status", "--porcelain")), "model_sha256": model_sha,
           "calibration_sha256": sha(run / "calibration.npz"), "episodes": CAL["n_episodes"], "successes": successes,
           "boundaries": len(dist), "threshold": threshold, "percentile": CAL["percentile"],
           "distance_quantiles": {q: float(np.percentile(dist, q)) for q in (0, 25, 50, 75, 90, 95, 99, 100)},
           "seconds": time.time() - t0}
    write_json(run / "calibration.json", rec)
    log(json.dumps(rec))


# ---------- Step 2 threshold ----------

def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """The smallest x whose cumulative weight reaches fraction q of the total."""
    o = np.argsort(x, kind="stable")
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, q * c[-1])])


def chunk_change(a: np.ndarray) -> np.ndarray:
    """(..., 8, 2) vs (..., 8, 2): mean over the executed actions of their Euclidean distance."""
    return np.linalg.norm(a, axis=-1).mean(-1)


def threshold(args):
    run = Path(args.run)
    ckpt = Path(args.checkpoint)
    model_sha = check_checkpoint(ckpt)
    c = np.load(run / "calibration.npz")
    d, start = c["distance"], c["start"]
    eps, n_i = np.unique(start, return_counts=True)
    if len(eps) != CAL["n_episodes"] or len(d) != json.loads((run / "calibration.json").read_text())["boundaries"]:
        sys.exit("refused: calibration.npz does not match its record")
    w = 1.0 / n_i[np.searchsorted(eps, start)]
    th = weighted_quantile(d, w, STEP2["threshold"]["percentile"] / 100)
    trig = d > th
    pol = B.Policy(ckpt, device="cpu")
    tr = episodes(args.train)
    if (len(np.unique(tr["episode_index"])), len(tr["episode_index"])) != (SPEC["data"]["train_episodes"],
                                                                          SPEC["data"]["train_frames"]):
        sys.exit("refused: the training split is not the protocol's")
    _, a = normalized(pol, tr["observation.state"], tr["observation.environment_state"], tr["action"])
    changes = []
    for e in np.unique(tr["episode_index"]):
        ae = a[tr["episode_index"] == e]
        k = len(ae) // N_EXEC
        ch = ae[:k * N_EXEC].reshape(k, N_EXEC, -1)
        changes.append(chunk_change(ch[1:] - ch[:-1]))
    changes = np.concatenate(changes)
    rec = {"schema": "ilsb.pusht_lpb.threshold 1", "code": git("rev-parse", "HEAD"),
           "dirty": bool(git("status", "--porcelain")), "model_sha256": model_sha,
           "calibration_sha256": sha(run / "calibration.npz"), "episodes": len(eps), "boundaries": len(d),
           "boundaries_per_episode": {"min": int(n_i.min()), "median": float(np.median(n_i)), "max": int(n_i.max())},
           "threshold": th, "unweighted_threshold_step1": float(np.percentile(d, CAL["percentile"])),
           "triggering_boundaries": int(trig.sum()), "boundary_trigger_fraction": float(trig.mean()),
           "triggering_episodes": int(len(np.unique(start[trig]))),
           "episode_trigger_fraction": float(len(np.unique(start[trig])) / len(eps)),
           "weighted_trigger_fraction": float(w[trig].sum() / w.sum()),
           "triggering_boundaries_by_start": {int(s): int(n) for s, n in zip(*np.unique(start[trig],
                                                                                         return_counts=True))},
           "reference_change": {"median": float(np.median(changes)), "pairs": len(changes),
                                "quantiles": {q: float(np.percentile(changes, q)) for q in (10, 25, 50, 75, 90)},
                                "required_movement": STEP2["scale"]["required_movement_fraction"]
                                * float(np.median(changes))}}
    write_json(Path(args.out) if args.out else run / "threshold.json", rec)
    log(json.dumps(rec))


# ---------- guided sampling ----------

def guided_sample(diff, torch, global_cond, hist, demo, dyn, threshold: float, scale: float, enabled: bool) -> tuple:
    """LeRobot's conditional_sample with LPB guidance. With guidance off or not triggered it performs exactly stock
    LeRobot's operations and random draws. hist is the normalized two-frame state (1, 2, 18)."""
    sched, cfg = diff.noise_scheduler, diff.config
    cost = float(nearest(torch, hist[:, -1], demo)[0])
    triggered = enabled and cost > threshold
    p = next(diff.parameters())
    sample = torch.randn(size=(1, cfg.horizon, cfg.action_feature.shape[0]), dtype=p.dtype, device=p.device)
    sched.set_timesteps(diff.num_inference_steps)
    grads, x0_check = [], []
    for t in sched.timesteps:
        tt = torch.full(sample.shape[:1], t, dtype=torch.long, device=sample.device)
        if triggered and t < GUIDE["guided_timesteps_below"]:
            with torch.enable_grad():
                x = sample.detach().requires_grad_()
                eps = diff.unet(x, tt, global_cond=global_cond)
                ab = sched.alphas_cumprod[t].to(x.device)
                x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-cfg.clip_sample_range, cfg.clip_sample_range)
                inp = torch.cat([hist.reshape(1, -1), x0[:, S0:S1].reshape(1, -1)], -1)
                loss = nearest(torch, hist[:, -1] + dyn(inp), demo).mean()
                g = torch.autograd.grad(loss, x)[0]
            ref = sched.step(eps.detach(), t, x.detach(),
                             generator=torch.Generator(device=x.device).manual_seed(0)).pred_original_sample
            x0_check.append(float((ref - x0.detach()).abs().max()))
            grads.append({"t": int(t), "finite": bool(torch.isfinite(g).all()), "norm": float(g.norm()),
                          "loss": float(loss)})
            sample = x.detach() + scale * (1 - ab).sqrt() * (-g)
            model_output = eps.detach()
        else:
            model_output = diff.unet(sample, tt, global_cond=global_cond)
        sample = sched.step(model_output, t, sample).prev_sample
    return sample, {"cost": cost, "triggered": triggered, "grads": grads, "x0_closed_form_max_err": max(x0_check,
                                                                                                         default=None)}


def smoke(args):
    run = Path(args.run)
    ckpt = Path(args.checkpoint)
    model_sha = check_checkpoint(ckpt)
    pol = B.Policy(ckpt, device="cuda")
    torch = pol.torch
    from lerobot.utils.constants import OBS_ENV_STATE, OBS_STATE
    diff = pol.policy.diffusion
    demo = torch.from_numpy(np.load(run / "demonstrations.npz")["state"]).cuda()
    dyn = load_dynamics(torch, run, "cuda")
    cal = json.loads((run / "calibration.json").read_text())
    c = np.load(run / "calibration.npz")
    th, d = cal["threshold"], c["distance"]
    picks = {"below": int(np.argmin(np.abs(d - np.median(d)))), "above": int(np.argmax(d))}
    assert d[picks["below"]] <= th < d[picks["above"]]
    seed = SMOKE["seed"]
    rec = {"schema": "ilsb.pusht_lpb.smoke 1", "code": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
           "model_sha256": model_sha, "dynamics_sha256": sha(run / "dynamics.pt"),
           "demonstrations_sha256": sha(run / "demonstrations.npz"), "calibration_sha256": cal["calibration_sha256"],
           "threshold": th, "scale": GUIDE["scale"], "seed": seed, "observations": {}}
    for name, i in picks.items():
        h = torch.from_numpy(c["hist"][i][None]).cuda()  # (1, 2, 18)
        batch = {OBS_STATE: h[..., :2], OBS_ENV_STATE: h[..., 2:]}
        with torch.no_grad():
            gc = diff._prepare_global_conditioning(batch)

            def stock():
                torch.manual_seed(seed)
                return diff.conditional_sample(1, global_cond=gc)

            def ours(enabled, threshold, scale):
                torch.manual_seed(seed)
                return guided_sample(diff, torch, gc, h, demo, dyn, threshold, scale, enabled)

            ref = stock()
            cases = {"stock_repeat": (stock(), None),
                     "disabled": ours(False, th, GUIDE["scale"])}
            if name == "below":
                cases["enabled"] = ours(True, th, GUIDE["scale"])
            else:
                cases["triggered_scale_0"] = ours(True, th, 0.0)
                cases["triggered"] = ours(True, th, GUIDE["scale"])
        exe = lambda x: pol.post(x[:, S0:S1].reshape(-1, x.shape[-1])).cpu().numpy()  # noqa: E731
        out = {"calibration_row": i, "start": int(c["start"][i]), "step": int(c["step"][i]),
               "distance": float(d[i]), "cases": {}}
        for case, (x, info) in cases.items():
            out["cases"][case] = {"bitwise_equal_stock": bool(torch.equal(x, ref)),
                                  "executed_max_abs_diff": float(np.abs(exe(x) - exe(ref)).max()),
                                  **({k: v for k, v in info.items()} if info else {})}
        rec["observations"][name] = out
        log(f"{name}: {json.dumps(out)}")
    b, a = rec["observations"]["below"]["cases"], rec["observations"]["above"]["cases"]
    tr = a["triggered"]
    rec["checks"] = {
        "stock_repeats": b["stock_repeat"]["bitwise_equal_stock"] and a["stock_repeat"]["bitwise_equal_stock"],
        "disabled_is_stock": b["disabled"]["bitwise_equal_stock"] and a["disabled"]["bitwise_equal_stock"],
        "below_threshold_is_stock": (not b["enabled"]["triggered"]) and b["enabled"]["bitwise_equal_stock"],
        "triggered_scale_0_is_stock": a["triggered_scale_0"]["triggered"] and a["triggered_scale_0"]["bitwise_equal_stock"],
        "triggered_gradient_finite_nonzero": tr["triggered"] and len(tr["grads"]) > 0
        and all(g["finite"] and g["norm"] > 0 for g in tr["grads"]),
        "triggered_changes_executed_action": tr["executed_max_abs_diff"] > 0}
    rec["passed"] = all(rec["checks"].values())
    write_json(Path(args.out) if args.out else run / "smoke-record.json", rec)
    log(json.dumps(rec["checks"]) + f" passed={rec['passed']}")
    if not rec["passed"]:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("fit", "calibrate", "smoke", "threshold"))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--train")
    ap.add_argument("--held-out")
    ap.add_argument("--out")
    args = ap.parse_args()
    {"fit": fit, "calibrate": calibrate, "smoke": smoke, "threshold": threshold}[args.command](args)


if __name__ == "__main__":
    main()
