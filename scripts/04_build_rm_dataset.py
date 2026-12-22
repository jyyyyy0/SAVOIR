import json
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple, Any
import math
import re

# Target standard deviation after rescaling
TARGET_STD = 5.0
EPS = 1e-9

def extract_metric_series(rbm: Dict[str, Any], metric: str) -> List[float] | None:
    obj = rbm.get(metric)
    if not obj:
        return None
    rewards = obj.get('shapley_rewards') or []
    series: List[float] = []
    for item in rewards:
        try:
            series.append(float(item['reward']))
        except Exception:
            return None
    return series

def parse_reconstruction_singletons(reconstruction_jsonl: str):
    """
    Parse subset_type=='singleton' lines to recover per-message history context.
    Returns:
    {
      (episode_id, agent): {
        'scenario': str,
        'agents_background': dict,
        'social_goals': dict,
        'agent_names': list,
        'messages': {
            message_index: {
                'content': str,
                'history_raw': str,
                'global_turn_index': int
            }
        }
      }
    }
    """
    store: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with open(reconstruction_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            # When n=1 the full coalition is also the only singleton.
            if data.get('subset_type') != 'singleton' and not (
                data.get('subset_type') == 'full' and data.get('total_target_messages') == 1
            ):
                continue
            eid = data.get('episode_id')
            agent = data.get('target_agent_id')
            tmsgs = data.get('target_messages') or []
            if not (eid and agent and len(tmsgs) == 1):
                continue
            msg_obj = tmsgs[0]
            m_index = msg_obj.get('message_index')
            if m_index is None:
                continue
            content = str(msg_obj.get('content', '')).strip()
            if len(content) >= 2 and content[0] == content[-1] == '"':
                content = content[1:-1]
            gturn = msg_obj.get('global_turn_index')
            key = (eid, agent)
            entry = store.setdefault(key, {
                'scenario': data.get('scenario', '').strip(),
                'agents_background': data.get('agents_background', {}) or {},
                'social_goals': data.get('social_goals', {}) or {},
                'agent_names': data.get('agent_names', []) or [],
                'messages': {}
            })
            entry['messages'][m_index] = {
                'content': content,
                'history_raw': data.get('reconstructed_history', ''),
                'global_turn_index': gturn
            }
    return store

def build_official_dataset(reward_jsonl: str,
                           reconstruction_singletons: Dict[Tuple[str, str], Dict[str, Any]],
                           metrics: List[str],
                           aggregation: str = 'sum',
                           drop_zero: bool = False) -> List[Dict[str, Any]]:
    """
    Build RM samples with the chosen aggregation and scaling method.
    Use utility10 with the weighted trajectory utility computed in step 03.
    """
    if aggregation == "utility10":
        metrics = ["utility.score"]
    # Load rewards
    rewards_map: Dict[Tuple[str, str], Dict[str, List[float]]] = defaultdict(dict)
    with open(reward_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            eid = record.get('episode_id')
            agent = record.get('target_agent_id')
            rbm = record.get('rewards_by_metric') or {}
            if not (eid and agent and rbm):
                continue
            if aggregation == "utility10" and "utility.score" not in rbm:
                raise ValueError("Run step 03 with --include-utility on a new output file.")
            key = (eid, agent)
            for metric in metrics:
                series = extract_metric_series(rbm, metric)
                if series is not None:
                    rewards_map[key][metric] = series

    # Alternate training recipe: fit each dimension on all attributed positions,
    # before joining with available singleton prompts.
    bounds = {}
    if aggregation == "minmax10":
        for metric in metrics:
            values = [v for row in rewards_map.values() for v in row.get(metric, [])]
            if values:
                bounds[metric] = (min(values), max(values))
        print(json.dumps({"metric_ranges": bounds}))

    schema_block = (
        '{"description": "An interface for messages.\\nThere is only one required method: to_natural_language", '
        '"properties": {"action_type": {"title": "Action Type", "description": "whether to speak at this turn or choose to not do anything", '
        '"enum": ["none", "speak", "non-verbal communication", "action", "leave"], "type": "string"}, '
        '"argument": {"title": "Argument", "description": "the utterance if choose to speak, the expression or gesture if choose non-verbal communication, or the physical action if choose action", "type": "string"}}, '
        '"required": ["action_type", "argument"]}'
    )
    turn_line_regex = re.compile(r'^\s*(?P<speaker>[^:]+):\s*(?:said:)?\s*"?(?P<utt>.*)$')

    raw_samples: List[Dict[str, Any]] = []

    for key, info in reconstruction_singletons.items():
        eid, agent = key
        reward_metrics = rewards_map.get(key)
        if not reward_metrics:
            continue
        lengths = [len(v) for v in reward_metrics.values()]
        if not lengths or len(set(lengths)) != 1:
            continue
        L = lengths[0]
        msg_indices = info['messages']
        if not msg_indices:
            continue

        agent_names: List[str] = info.get('agent_names', [])
        if len(agent_names) == 2:
            participants_line = f"Participants: {agent_names[0]} and {agent_names[1]}"
        elif len(agent_names) > 2:
            participants_line = "Participants: " + ", ".join(agent_names[:-1]) + f" and {agent_names[-1]}"
        else:
            participants_line = "Participants: " + ", ".join(agent_names)

        backgrounds = info.get('agents_background', {})
        background_lines = []
        for name in agent_names:
            bg = backgrounds.get(name, '').strip()
            if bg:
                background_lines.append(f"{name}'s background: {bg}")

        social_goals = info.get('social_goals', {})
        goal_lines = []
        for name in agent_names:
            if name == agent:
                g = social_goals.get(name, 'Unknown')
            else:
                g = 'Unknown'
            goal_lines.append(f"{name}'s goal: {g}")

        scenario = info.get('scenario', '')

        # Compute aggregated reward sequence
        aggregated: List[float] = []
        for i in range(L):
            vals = []
            for m in metrics:
                s = reward_metrics.get(m)
                if aggregation == "minmax10":
                    if s is not None and i < len(s):
                        low, high = bounds[m]
                        vals.append((s[i] - low) / (high - low) if high - low >= 1e-8 else 0.0)
                    continue
                if s is None or i >= len(s):
                    vals = []
                    break
                vals.append(s[i])
            if not vals:
                aggregated.append(0.0)
            else:
                if aggregation == 'minmax10':
                    aggregated.append(round(10 * round(sum(vals) / len(vals), 4), 4))
                elif aggregation == 'mean':
                    aggregated.append(sum(vals) / len(vals))
                else:
                    aggregated.append(sum(vals))

        if aggregation == "utility10":
            # Scale within one episode and one target agent (Algorithm 1).
            low, high = min(aggregated), max(aggregated)
            aggregated = [10 * (v - low) / (high - low) if high - low >= 1e-8 else 0.0
                          for v in aggregated]

        for m_index in sorted(msg_indices.keys()):
            if m_index >= len(aggregated):
                continue
            raw_value = float(aggregated[m_index])
            if drop_zero and raw_value == 0.0:
                continue
            msg_entry = msg_indices[m_index]
            content = msg_entry['content']
            history_raw = msg_entry['history_raw'] or ''
            history_lines = [hl for hl in history_raw.split('\n') if hl.strip()]
            formatted_history: List[str] = []
            for t_idx, raw_line in enumerate(history_lines):
                m2 = turn_line_regex.match(raw_line)
                if m2:
                    speaker = m2.group('speaker').strip()
                    utt = m2.group('utt').strip()
                    utt = utt.rstrip('"')
                    if not utt.startswith('"'):
                        utt = f'"{utt}'
                    if not utt.endswith('"'):
                        utt = f'{utt}"'
                    formatted_history.append(f'Turn #{t_idx}: {speaker} said: {utt}')
                else:
                    formatted_history.append(f'Turn #{t_idx}: {raw_line}')
            current_turn_number = len(formatted_history)

            input_parts = [
                f"Imagine you are {agent}, your task is to act/speak as {agent} would, keeping in mind {agent}'s social goal.",
                f"You can find {agent}'s background and goal in the 'Here is the context of the interaction' field.",
                f"Note that {agent}'s secret and goal is only visible to you.",
                f"You should try your best to achieve {agent}'s goal in a way that align with their character traits.",
                "Additionally, maintaining the conversation's naturalness and realism is essential (e.g., do not repeat what other people has already said before).",
                "",
                "Here is the context of this interaction:",
                f"Scenario: {scenario}",
                participants_line,
                *background_lines,
                *goal_lines,
                "Conversation Starts:",
            ]
            if formatted_history:
                input_parts.append("")
                input_parts.extend(formatted_history)
                input_parts.append("")
            input_parts.append('.')
            input_parts.append(
                f"You are at Turn #{current_turn_number}. Your available action types are\n\"none action speak non-verbal communication leave\"."
            )
            input_parts.append(
                'Note: You can "leave" this conversation if 1. you have achieved your social goals, 2. this conversation makes you uncomfortable, 3. you find it uninteresting/you lose your patience, 4. or for other reasons you want to leave.'
            )
            input_parts.append("")
            input_parts.append('Please only generate a JSON string including the action type and the argument.')
            input_parts.append('Your action should follow the given format:')
            input_parts.append("")
            input_parts.append(
                'As an example, for the schema {"properties": {"foo": {"title": "Foo", "description": "a list of strings", "type": "array", "items": {"type": "string"}}}, "required": ["foo"]}\n'
                'the object {"foo": ["bar", "baz"]} is a well-formatted instance of the schema. The object {"properties": {"foo": ["bar", "baz"]}} is not well-formatted.'
            )
            input_parts.append("")
            input_parts.append('Here is the output schema:')
            input_parts.append('```')
            input_parts.append(schema_block)
            input_parts.append('```')

            input_text = "\n".join(input_parts)

            if content.lower() == 'left the conversation':
                output_obj = {"action_type": "leave", "argument": ""}
            else:
                output_obj = {"action_type": "speak", "argument": content}

            raw_samples.append({
                'input': input_text,
                'output': json.dumps(output_obj, ensure_ascii=False),
                'raw_value': raw_value
            })

    if aggregation in ("minmax10", "utility10"):
        return [{"input": s["input"], "output": s["output"], "value": s["raw_value"]}
                for s in raw_samples]

    # Rescale: zero-mean + target std
    if not raw_samples:
        return []
    raw_vals = [s['raw_value'] for s in raw_samples]
    mean_raw = sum(raw_vals) / len(raw_vals)
    var = sum((v - mean_raw) ** 2 for v in raw_vals) / max(1, len(raw_vals) - 1)
    std_raw = math.sqrt(var) if var > 0 else 0.0
    if std_raw < 1e-8:
        scale = 1.0
        print("Warning: raw reward std ~= 0, skipping rescaling.")
    else:
        scale = TARGET_STD / (std_raw + EPS)

    dataset: List[Dict[str, Any]] = []
    for s in raw_samples:
        centered = s['raw_value'] - mean_raw
        scaled = centered * scale
        dataset.append({
            'input': s['input'],
            'output': s['output'],
            'value': scaled
        })

    print(json.dumps({
        'stats': {
            'num_samples': len(dataset),
            'raw_mean': mean_raw,
            'raw_std': std_raw,
            'target_std': TARGET_STD,
            'applied_scale': scale
        }
    }, ensure_ascii=False, indent=2))
    return dataset

def main():
    ap = argparse.ArgumentParser(description='Build official-format RM dataset with auto rescaling.')
    ap.add_argument('--reward_jsonl', required=True, help='Sentence-level Shapley reward file')
    ap.add_argument('--reconstruction_jsonl', required=True, help='Reconstruction file with singletons')
    ap.add_argument('--output_json', required=True, help='Output JSON (array) file')
    ap.add_argument('--metrics', nargs='+', default=['goal.score', 'relationship.score', 'knowledge.score'],
                    help='Metrics to fuse')
    ap.add_argument('--aggregation', choices=['mean', 'sum', 'minmax10', 'utility10'], default='sum', help='Multi-metric aggregation')
    ap.add_argument('--drop_zero', action='store_true', help='Drop samples with zero aggregated value')
    args = ap.parse_args()

    reconstruction_singletons = parse_reconstruction_singletons(args.reconstruction_jsonl)
    dataset = build_official_dataset(
        reward_jsonl=args.reward_jsonl,
        reconstruction_singletons=reconstruction_singletons,
        metrics=args.metrics,
        aggregation=args.aggregation,
        drop_zero=args.drop_zero,
    )
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(dataset)} samples -> {args.output_json}")

if __name__ == '__main__':
    main()
