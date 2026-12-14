"""Is there a domain shift worth measuring? Evaluate policies on candidate railway domains.

Evaluates ActorCritic checkpoints (default: the starterkit one) and the ``shortest_path``
and ``do_nothing`` baselines on the same held-out scenarios of each domain. A good shift
makes the agent lose performance without being simply harder for the baselines.

    conda activate ds_railway
    python scripts/railway/gap_check.py --n-eval 20 --out results/railway/gap_check
    python scripts/railway/gap_check.py --checkpoint trained_models/railway/scene_1_starterkit_seed0/best.pt \
        --zenodo-root /path/to/environments_v2
    # merge the per-domain results of an HPC job array (scripts/railway/hpc/gap_check.sbatch)
    python scripts/railway/gap_check.py --collect results/railway/gap_check
"""
import glob
import argparse
import json
import logging
import os
import time
import warnings

from domain_shift_kpis.domains.railway import ActorCritic, baseline_act_many, evaluate_policy, make_scenarios
from domain_shift_kpis.domains.railway.envs import ASSETS

BASE = {"scene": "scene_1", "line_length": 2, "n_agents": 10}

#: name -> (source, spec); the first one is the reference
CANDIDATES = {
    "scene_1": ("ecml2026", BASE),
    "scene_2": ("ecml2026", {**BASE, "scene": "scene_2"}),
    "scene_3": ("ecml2026", {**BASE, "scene": "scene_3"}),
    "scene_1_ll3": ("ecml2026", {**BASE, "line_length": 3}),
    "scene_1_20trains": ("ecml2026", {**BASE, "n_agents": 20}),
    "scene_1_malf100": ("ecml2026", {**BASE, "malfunction_interval": 100}),
    "scene_1_speeds": ("ecml2026", {**BASE, "speed_ratios": {1.0: 0.25, 0.5: 0.25, 0.33: 0.25, 0.25: 0.25}}),
    # random sparse maps with the parameters of Zenodo Test_00 (metadata.csv), new map per seed
    "random_30x30": ("generator", {"n_agents": 7, "x_dim": 30, "y_dim": 30, "n_cities": 2,
                                   "max_rail_pairs_in_city": 2, "max_rails_between_cities": 2,
                                   "malfunction_interval": 540, "malfunction_duration_min": 20,
                                   "malfunction_duration_max": 50,
                                   "speed_ratios": {1.0: 0.25, 0.5: 0.25, 0.33: 0.25, 0.25: 0.25}}),
}


def zenodo_candidates(root):
    # Test_00 == Test_01 byte for byte: Test_00 and Test_02 are the first two distinct sets
    return {
        "zenodo_test00": ("files", {"root": root, "train_files": "Test_00/Level_[0-6].pkl",
                                    "eval_files": "Test_00/Level_[7-9].pkl"}),
        "zenodo_test02": ("files", {"root": root, "train_files": "Test_02/Level_[0-6].pkl",
                                    "eval_files": "Test_02/Level_[7-9].pkl"}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", action="append", default=None,
                        help="ActorCritic checkpoint(s) to evaluate; default: the starterkit one")
    parser.add_argument("--domains", nargs="*", default=None, help="subset of the candidate domains")
    parser.add_argument("--zenodo-root", default=None, help="extracted environments_v2.zip of Zenodo 17182258")
    parser.add_argument("--n-eval", type=int, default=20)
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--out", default="results/railway/gap_check")
    parser.add_argument("--collect", metavar="ROOT", help="only merge and print the results found under ROOT")
    parser.add_argument("--list-domains", action="store_true", help="print the candidate domain names and exit")
    args = parser.parse_args()
    if args.collect:
        return collect(args.collect)
    if args.list_domains:
        print(" ".join(list(CANDIDATES) + list(zenodo_candidates(None))))
        return
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING)

    candidates = dict(CANDIDATES)
    if args.zenodo_root:
        candidates.update(zenodo_candidates(args.zenodo_root))
    names = args.domains or list(candidates)

    policies = {}
    for path in args.checkpoint or [str(ASSETS / "starterkit_checkpoint.pt")]:
        policy = ActorCritic.from_checkpoint(path)
        policy.eval()
        # <run directory>/<file> for trained agents, whose checkpoints are all called best.pt
        stem = os.path.splitext(os.path.basename(path))[0]
        parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
        label = stem if os.path.abspath(os.path.dirname(path)) == str(ASSETS) else f"{parent}/{stem}"
        policies[label] = (lambda p: (lambda: (lambda env, handles, obs: p.act_many(handles, obs))))(policy)
    if not args.no_baselines:
        policies["shortest_path"] = baseline_act_many("shortest_path")
        policies["do_nothing"] = baseline_act_many("do_nothing")

    results = {}
    for name in names:
        source, spec = candidates[name]
        results[name] = {"source": source, "spec": spec, "policies": {}}
        for label, factory in policies.items():
            start = time.time()
            scenarios = make_scenarios(name, source, spec, n_eval_episodes=args.n_eval)
            res = evaluate_policy(factory, scenarios)
            results[name]["policies"][label] = res.to_dict()
            print(f"{name:20s} {label:24s} score {res.mean_reward:.3f} +/- {res.std_reward:.3f}  "
                  f"success {res.metrics['success_rate']:.3f}  ({time.time() - start:.0f} s)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "gap_check.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print_table(results)


def print_table(results):
    labels = list(dict.fromkeys(label for res in results.values() for label in res["policies"]))
    width = max(16, *(len(label) for label in labels)) + 2
    print("\nnormalized score (success rate)")
    print(f"{'domain':20s}" + "".join(f"{label:>{width}s}" for label in labels))
    for name, res in results.items():
        row = res["policies"]
        print(f"{name:20s}" + "".join(
            f"{row[l]['mean_reward']:>{width - 7}.3f} ({row[l]['metrics']['success_rate']:.2f})" if l in row
            else f"{'-':>{width}s}" for l in labels))


def collect(root):
    """Merge the gap_check.json files found under ``root`` (one per array task)."""
    results = {}
    for path in sorted(glob.glob(os.path.join(root, "**", "gap_check.json"), recursive=True)):
        with open(path) as f:
            for name, res in json.load(f).items():
                results.setdefault(name, {"source": res["source"], "spec": res["spec"], "policies": {}})
                results[name]["policies"].update(res["policies"])
    if not results:
        raise SystemExit(f"No gap_check.json under {root}")
    order = [name for name in CANDIDATES if name in results] + sorted(set(results) - set(CANDIDATES))
    results = {name: results[name] for name in order}
    with open(os.path.join(root, "gap_check_merged.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print_table(results)

if __name__ == "__main__":
    main()
