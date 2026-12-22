"""Preview, validate or run a SOTOPIA-All or SOTOPIA-Hard evaluation."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def load_split(name):
    splits = {}
    for key, size in (("all", 90), ("hard", 14)):
        ids = json.loads((ROOT / f"{key}.json").read_text())
        if len(ids) != size or len(set(ids)) != size or not all(isinstance(i, str) and i for i in ids):
            raise ValueError(f"Expected {size} unique environment IDs in {key}.json")
        splits[key] = ids
    if not set(splits["hard"]) <= set(splits["all"]):
        raise ValueError("Hard contains an environment outside All")
    return splits[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["all", "hard"])
    parser.add_argument("--agent1", required=True)
    parser.add_argument("--agent2", help="Defaults to agent1 for self-play")
    parser.add_argument("--judge", default="gpt-4o-2024-08-06")
    parser.add_argument("--tag", required=True, help="Use a new tag for each experiment")
    parser.add_argument("--batch-size", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Import the runtime and parse Gin only")
    mode.add_argument("--run", action="store_true", help="Call models and write episodes to Redis")
    args = parser.parse_args()
    if args.batch_size < 1 or not args.tag.strip():
        parser.error("Use a positive batch size and a non-empty tag")
    ids = load_split(args.split)
    command = [sys.executable, "examples/experiment_eval.py"]
    for gin in ("generation_utils_conf/generate", "server_conf/server", "run_async_server_in_batch"):
        command.extend(["--gin_file", f"sotopia_conf/{gin}.gin"])
    bindings = dict(ENV_IDS=ids, ENV_MODEL=args.judge, AGENT1_MODEL=args.agent1,
                    AGENT2_MODEL=args.agent2 or args.agent1, BATCH_SIZE=args.batch_size,
                    TAG=args.tag, PUSH_TO_DB=True)
    command.extend(f"--gin.{name}={value!r}" for name, value in bindings.items())
    print(f"SOTOPIA-{args.split.title()} ({len(ids)} environments)", flush=True)
    if args.check:
        command.append("--check_config")
    elif args.run:
        if not os.environ.get("REDIS_OM_URL"):
            parser.error("Set REDIS_OM_URL to the prepared SOTOPIA database")
    else:
        print("Preview only. Command from evaluation/:")
        print(shlex.join(command))
        return
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
