"""Train the reference railway agent: masked PPO on the reference domain only.

Evaluated every ``--eval-every`` steps on both domains; ``best.pt`` keeps the best reference
score (the KPIs' ``model_path``), ``history.json`` the curves.

    conda activate ds_railway
    python scripts/railway/train_reference.py --config configs/railway_adaptation_time.ini \
        --steps 1000000 --out trained_models/railway/scene_1_starterkit_seed0
    # on an HPC cluster, see scripts/railway/hpc/README.md (resubmit with --resume after a time limit)
"""
import argparse
import json
import torch
import logging
import os
import time
import warnings

from domain_shift_kpis.domains import get_domain
from domain_shift_kpis.utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="KPI configuration: its [env] and [train] sections are used")
    parser.add_argument("--init", default="starterkit",
                        help="'starterkit' (warm start from the ECML 2026 checkpoint), 'scratch' or a checkpoint path")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--eval-every", type=int, default=50_000)
    parser.add_argument("--n-eval", type=int, default=None, help="overrides n_eval_episodes of [env]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true",
                        help="continue from <out>/resume.pt if it exists (e.g. after an HPC time limit)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s: %(message)s")
    log = logging.getLogger("train_reference")
    log.setLevel(logging.INFO)

    config = load_config(args.config)
    env_kwargs = dict(config.get("env", {}))
    if args.n_eval is not None:
        env_kwargs["n_eval_episodes"] = args.n_eval
    domain = get_domain("railway")
    pair = domain.make_env_pair(**env_kwargs)
    agent = domain.make_agent(pair, checkpoint=None if args.init == "scratch" else args.init,
                              seed=args.seed, train_kwargs=config.get("train", {}))
    os.makedirs(args.out, exist_ok=True)

    history = {"init": args.init, "seed": args.seed, "env": env_kwargs, "train": config.get("train", {}),
               "steps": [], "reference": [], "shift": [], "train_stats": []}
    best = -float("inf")
    steps = 0
    resume_path = os.path.join(args.out, "resume.pt")
    if args.resume and os.path.exists(resume_path):
        # everything but the episode in progress
        state = torch.load(resume_path, weights_only=False, map_location="cpu")
        agent.policy.load_state_dict(state["model"])
        agent.trainer.optimizer.load_state_dict(state["optimizer"])
        agent.trainer.total_steps = steps = state["steps"]
        pair.env._next_train_seed = state["next_train_seed"]
        history, best = state["history"], state["best"]
        log.info("resumed from %s at %d steps (best reference score %.3f)", resume_path, steps, best)

    def evaluate(steps):
        nonlocal best
        ref, shift = agent.evaluate(pair.env), agent.evaluate(pair.env_shift)
        history["steps"].append(steps)
        history["reference"].append(ref.to_dict())
        history["shift"].append(shift.to_dict())
        history["train_stats"].append(dict(agent.trainer.stats))
        log.info("%8d steps | reference %.3f (success %.2f) | shift %.3f (success %.2f)", steps,
                 ref.mean_reward, ref.metrics["success_rate"], shift.mean_reward, shift.metrics["success_rate"])
        if ref.mean_reward > best:
            best = ref.mean_reward
            agent.save(os.path.join(args.out, "best.pt"))
        agent.save(os.path.join(args.out, "last.pt"))
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=2, default=str)
        torch.save({"model": agent.policy.state_dict(), "optimizer": agent.trainer.optimizer.state_dict(),
                    "steps": steps, "next_train_seed": pair.env._next_train_seed,
                    "history": history, "best": best}, resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)  # never leave a half-written resume file

    if steps == 0:
        evaluate(0)
    start = time.time()
    while steps < args.steps:
        chunk = min(args.eval_every, args.steps - steps)
        agent.train(pair.env, chunk)
        steps += chunk
        log.info("%d steps in %.0f s", steps, time.time() - start)
        evaluate(steps)
    log.info("best reference score %.3f, checkpoint %s", best, os.path.join(args.out, "best.pt"))


if __name__ == "__main__":
    main()
