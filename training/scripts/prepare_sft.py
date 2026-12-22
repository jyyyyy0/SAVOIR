"""Prepare policy rows from Sotopia-RL episodes or existing demonstrations.

Adapted from Sotopia-RL's db-free role selection and prompt templates.
See training/LICENSE. No Redis or model download is needed.
"""
import argparse
import json
import random
from pathlib import Path

PROMPT_TEMPLATE = """Imagine you are {agent}, your task is to act/speak as {agent} would, keeping in mind {agent}'s social goal.
You can find {agent}'s background and goal in the 'Here is the context of the interaction' field.
Note that {agent}'s secret and goal is only visible to you.
You should try your best to achieve {agent}'s goal in a way that align with their character traits.
Additionally, maintaining the conversation's naturalness and realism is essential (e.g., do not repeat what other people has already said before).
{history}.
You are at Turn #{turn_number}."""

FORMAT_TEMPLATE = """ Your available action types are
"none action speak non-verbal communication leave".
Note: You can "leave" this conversation if 1. you have achieved your social goals, 2. this conversation makes you uncomfortable, 3. you find it uninteresting/you lose your patience, 4. or for other reasons you want to leave.

Please only generate a JSON string including the action type and the argument.
Your action should follow the given format:
\nAs an example, for the schema {\"properties\": {\"foo\": {\"title\": \"Foo\", \"description\": \"a list of strings\", \"type\": \"array\", \"items\": {\"type\": \"string\"}}}, \"required\": [\"foo\"]}
the object {\"foo\": [\"bar\", \"baz\"]} is a well-formatted instance of the schema. The object {\"properties\": {\"foo\": [\"bar\", \"baz\"]}} is not well-formatted.
\nHere is the output schema:\n```\n{\"description\": \"An interface for messages.\\nThere is only one required method: to_natural_language\", \"properties\": {\"action_type\": {\"title\": \"Action Type\", \"description\": \"whether to speak at this turn or choose to not do anything\", \"enum\": [\"none\", \"speak\", \"non-verbal communication\", \"action\", \"leave\"], \"type\": \"string\"}, \"argument\": {\"title\": \"Argument\", \"description\": \"the utterance if choose to speak, the expression or gesture if choose non-verbal communication, or the physical action if choose action\", \"type\": \"string\"}}, \"required\": [\"action_type\", \"argument\"]}\n```
"""


def detect_action(msg: str) -> str:
    # first detect what action type is, default at none
    if msg.startswith("said:"):
        action = "speak"
    elif msg.startswith("left"):
        action = "leave"
    elif msg.startswith("[non-verbal communication]"):
        action = "non-verbal communication"
    elif msg.startswith("[action]"):
        action = "action"
    else:
        action = "none"

    return action


def generate_result(msg: str) -> str:
    action = detect_action(msg)
    result = {}
    result["action_type"] = action
    result["argument"] = ""
    # know formating argument based on action type
    match action:
        case "speak":
            # NOTE: this assume that the speech is in quotes, not ending without punctuation
            result["argument"] = msg.replace("said: ", "")[1:-1]
        case "action":
            result["argument"] = msg
        case "non-verbal communication":
            result["argument"] = msg

    str_result = json.dumps(result)

    return str_result


def select_roles(episodes):
    """Pick the best episode separately for each environment and speaker."""
    best = {}
    for ep in episodes:
        for role, reward in enumerate(ep["raw_rewards"]):
            if not reward:
                continue
            dims = reward[1]
            rank = (float(dims["goal"]), float(dims.get("overall_score", reward[0])))
            key = ep["environment_id"], role
            if key not in best or rank > best[key][0]:
                best[key] = rank, ep
    for (_, role), (_, ep) in best.items():
        yield ep, role


def role_rows(episode, role):
    turns = episode["raw_messages"]
    speaker = turns[0][-2 + role][0]
    history = []
    for i, messages in enumerate(turns):
        if len(messages) != 4 and i < len(turns) - 1:
            continue
        action = None
        for sender, receiver, text in messages:
            if sender == "Environment" and receiver == speaker:
                history.append(text)
            if sender == speaker:
                action = generate_result(text)
        if i % 2 != role or not action or json.loads(action)["action_type"] == "none":
            continue
        prompt = PROMPT_TEMPLATE.format(agent=speaker, history="\n".join(history), turn_number=i)
        yield {"input": prompt + FORMAT_TEMPLATE, "output": action}


def prepare(source, tag=None, seed=42):
    text = source.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        rows = []
        for d in json.loads(text):
            prompt = d.get("input") or d.get("instruction")
            if not prompt or not prompt.strip():
                raise ValueError("Missing prompt in demonstration")
            action = d["output"]
            if isinstance(action, dict):
                action = json.dumps(action, ensure_ascii=False)
            if json.loads(action)["action_type"] == "none":
                continue
            if "Here is the output schema:" not in prompt:
                prompt = prompt.rstrip() + FORMAT_TEMPLATE
            rows.append({"input": prompt, "output": action})
    else:
        episodes = (json.loads(line) for line in text.splitlines() if line.strip())
        if tag:
            episodes = (ep for ep in episodes if ep.get("experiment_tag") == tag)
        rows = [row for ep, role in select_roles(episodes) for row in role_rows(ep, role)]
        random.Random(seed).shuffle(rows)
    if not rows:
        raise ValueError("No usable demonstrations. Check the tag and input schema.")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tag", help="Filter episode JSONL by experiment_tag before selection")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = prepare(args.source, args.tag, args.seed)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} policy rows to {args.output}")
