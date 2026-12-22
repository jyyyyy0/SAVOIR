"""Exercise the file contracts with fictional dialogues and additive scores."""
import argparse
import importlib.util
import json
import logging
import math
from pathlib import Path
import statistics
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(script, *args):
    subprocess.run([sys.executable, script, *args], check=True)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose an empty directory. Step 03 resumes from existing results.")
    source = ROOT / "examples/synthetic.jsonl"
    recon, paths, scored, rewards = [
        out / f"{name}.jsonl" for name in ("subsets", "paths", "scored", "rewards")
    ]
    policy, rm = out / "policy.json", out / "rm.json"
    run(ROOT / "training/scripts/prepare_sft.py", source, policy)
    run(SCRIPTS / "01_kernelshap_reconstruction.py", "--input-file", source,
        "--output-file", recon, "--seed", "42", "--variant", "coalition")
    first = next(row for row in read_rows(recon) if row["subset_key"] == "0")
    assert first["reconstructed_history"] == ""
    assert first["sampling_weight"] == 0.5
    assert "When do you need it?" in first["simulation_history"]
    assert "finish before two" not in first["simulation_history"]

    spec = importlib.util.spec_from_file_location("simulation", SCRIPTS / "02_future_path_simulation.py")
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    sim.logger.setLevel(logging.WARNING)
    sim.LLM_MODEL = "synthetic"
    with patch.object(sim, "call_llm_api", return_value="[leave]"):
        sim.process_reconstructed_histories(str(recon), str(paths), 2, 1)

    with scored.open("w", encoding="utf-8") as stream:
        for row in read_rows(paths):
            meta = row["_simulation_info"]
            assert meta["total_target_messages"] == 2 and math.isfinite(meta["sampling_weight"])
            assert meta["target_agent_id"] in ("Rae", "Kit")
            key = meta["subset_key"]
            members = [] if key == "empty" else list(map(int, key.split(",")))
            row["model_scores"] = {
                "goal.score": 3 + sum(i + 1 for i in members),
                "knowledge.score": len(members),
                "relationship.score": -0.5 * len(members),
            }
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    run(SCRIPTS / "03_calculate_reward.py", scored, rewards, "--include-utility")
    run(SCRIPTS / "04_build_rm_dataset.py", "--reward_jsonl", rewards,
        "--reconstruction_jsonl", recon, "--output_json", rm)
    assert len(read_rows(rewards)) == 4
    for row in read_rows(rewards):
        scores = row["rewards_by_metric"]["goal.score"]["shapley_rewards"]
        assert [item["reward"] for item in scores] == [1, 2]
        utility = row["rewards_by_metric"]["utility.score"]["shapley_rewards"]
        assert [item["reward"] for item in utility] == [0.55, 1.05]
    actions = [json.loads(row["output"])["argument"] for row in json.loads(policy.read_text())]
    assert len(actions) == 4 and "Can we share the studio?" in actions
    assert "Yes. I need it at three." in actions
    values = [row["value"] for row in json.loads(rm.read_text())]
    assert len(values) == 8
    assert abs(statistics.mean(values)) < 1e-7
    assert math.isclose(statistics.stdev(values), 5, abs_tol=1e-6)
    alternate = out / "rm_minmax10.json"
    run(SCRIPTS / "04_build_rm_dataset.py", "--reward_jsonl", rewards,
        "--reconstruction_jsonl", recon, "--output_json", alternate, "--aggregation", "minmax10")
    assert sorted(row["value"] for row in json.loads(alternate.read_text())) == [0.0] * 4 + [3.333] * 4
    weighted = out / "rm_utility10.json"
    run(SCRIPTS / "04_build_rm_dataset.py", "--reward_jsonl", rewards,
        "--reconstruction_jsonl", recon, "--output_json", weighted, "--aggregation", "utility10")
    assert sorted(row["value"] for row in json.loads(weighted.read_text())) == [0.0] * 4 + [10.0] * 4
    print("OK: 4 policy rows, 8 RM rows, known goal contributions [1, 2], sample SD 5.")


if __name__ == "__main__":
    main()
