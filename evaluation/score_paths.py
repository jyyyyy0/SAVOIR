"""Score step 02 paths with the bundled two-agent SOTOPIA judge, without Redis."""
import argparse
import asyncio
import json
from pathlib import Path

from sotopia.envs.evaluators import EvaluationForTwoAgents, ReachGoalLLMEvaluator, SotopiaDimensions


def build_history(path):
    names = path["agent_ids"]
    if len(names) != 2 or len(set(names)) != 2:
        raise ValueError("Expected exactly two different participants")
    meta = path["_simulation_info"]
    if meta["target_agent_id"] not in names or meta["termination_reason"].startswith("LLM-"):
        raise ValueError(f"Invalid or failed simulation: {meta}")
    lines = [f"Scenario: {path['scenario']}", f"Participants: {names[0]} and {names[1]}"]
    for name in names:
        lines.append(f"{name}'s background: {path['agents'][name]['personality']}")
        lines.append(f"{name}'s goal: {path['social_goals'][name]}")
    lines.append("Conversation starts:")
    for turn in path["raw_messages"]:
        for message in turn:
            name, text = message["agent_name"], message["message"]
            if name not in names:
                raise ValueError(f"Unknown participant {name}")
            if text != "did nothing":
                lines.append(f"{name}: {text}")
    return "\n".join(lines)


async def score(path, evaluator):
    result = await evaluator.__acall__(turn_number=len(path["raw_messages"]), messages=None,
                                       history=build_history(path), temperature=0.0)
    names = path["agent_ids"]
    scores = {name: {} for name in names}
    for agent, ((dimension, value), _) in result:
        name = {"agent_1": names[0], "agent_2": names[1]}[agent]
        scores[name][dimension] = {"score": value}
    if any(not {"goal", "knowledge", "relationship"} <= values.keys() for values in scores.values()):
        raise RuntimeError(f"Incomplete judge response for {path['_simulation_info']}")
    return {**path, "evaluation_results": scores}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--judge", default="gpt-4o-2024-08-06")
    args = parser.parse_args()
    evaluator = ReachGoalLLMEvaluator(args.judge, EvaluationForTwoAgents[SotopiaDimensions])
    with args.paths.open(encoding="utf-8") as src, args.output.open("x", encoding="utf-8") as dst:
        for line in src:
            if line.strip():
                row = await score(json.loads(line), evaluator)
                dst.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                dst.flush()


if __name__ == "__main__":
    asyncio.run(main())
