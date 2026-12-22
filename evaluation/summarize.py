"""Aggregate EpisodeLog scores by environment and dimension.

Usage (from repo root):
    python summarize.py --tag my_tag
    python summarize.py --env-id ENV_UUID --no-per-env
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import mean
from typing import DefaultDict, Iterable, List, Sequence

import typer

from sotopia.database import EnvironmentProfile, EpisodeLog
from sotopia.database.serialization import get_rewards_from_episode

app = typer.Typer(help="Summarize Sotopia EpisodeLog rewards.")


def _load_episodes(tag: str | None, env_ids: Sequence[str] | None) -> list[EpisodeLog]:
    if tag:
        episodes = EpisodeLog.find(EpisodeLog.tag == tag).all()  # type: ignore[attr-defined]
    else:
        episodes = EpisodeLog.all()  # type: ignore[attr-defined]

    if env_ids:
        env_set = set(env_ids)
        episodes = [ep for ep in episodes if ep.environment in env_set]
    return episodes


def _safe_mean(values: Iterable[float]) -> float:
    values = list(values)
    return mean(values) if values else math.nan


def _collapse(dim_map: dict[str, list[float]]) -> dict[str, float]:
    return {
        dim: _safe_mean(vals)
        for dim, vals in dim_map.items()
        if vals
    }


def _format_score(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.2f}"

@dataclass
class AgentAggregate:
    dimension_values: DefaultDict[str, list[float]] = field(
        default_factory=lambda: defaultdict(list)
    )


@dataclass
class EnvAggregate:
    count: int = 0
    agents: list[AgentAggregate] = field(
        default_factory=lambda: [AgentAggregate(), AgentAggregate()]
    )


def _export_episodes(episodes: list[EpisodeLog], output_path: str) -> None:
    """Export episodes to CSV or JSONL."""
    data = []
    for episode in episodes:
        rewards = get_rewards_from_episode(episode)
        # Flatten rewards for CSV
        # Assuming 2 agents
        row = {
            "episode_id": episode.pk,
            "environment_id": episode.environment,
            "tag": episode.tag,
            "agent1_id": episode.agents[0] if len(episode.agents) > 0 else "",
            "agent2_id": episode.agents[1] if len(episode.agents) > 1 else "",
            "model_env": episode.models[0] if episode.models else "",
            "model_agent1": episode.models[1] if episode.models and len(episode.models) > 1 else "",
            "model_agent2": episode.models[2] if episode.models and len(episode.models) > 2 else "",
        }

        # Add scores
        for i, (overall_score, dimension_scores) in enumerate(rewards):
            prefix = f"agent{i+1}"
            row[f"{prefix}_overall_score"] = overall_score
            for dim, score in dimension_scores.items():
                row[f"{prefix}_{dim}"] = score

        # Add dialogue content (concatenated)
        dialogue_text = ""
        for turn in episode.messages:
            for sender, receiver, content in turn:
                dialogue_text += f"{sender}->{receiver}: {content}\n"
        row["dialogue"] = dialogue_text

        data.append(row)

    if output_path.endswith(".jsonl"):
        with open(output_path, "w") as f:
            for row in data:
                f.write(json.dumps(row) + "\n")
    else:
        # CSV
        if not data:
            print("No data to export.")
            return

        # Collect all keys
        keys = list(data[0].keys())
        # Ensure all keys are present in all rows
        all_keys = set()
        for row in data:
            all_keys.update(row.keys())

        # Sort keys to make it readable
        sorted_keys = [k for k in keys if k in all_keys] + sorted(list(all_keys - set(keys)))

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sorted_keys)
            writer.writeheader()
            writer.writerows(data)

    print(f"Exported {len(data)} episodes to {output_path}")


@app.command()
def summarize(
    tag: str | None = typer.Option(None, help="Filter EpisodeLog by tag."),
    env_id: List[str] = typer.Option(
        [],
        "--env-id",
        help="Only include specific environment UUIDs (repeatable).",
    ),
    limit: int = typer.Option(
        0, help="Process at most N episodes (0 means no limit)."
    ),
    per_env: bool = typer.Option(
        True, "--per-env/--no-per-env", help="Show per-environment breakdown."
    ),
    top_k: int = typer.Option(
        0,
        help="Show at most K dimensions per agent (0 means show all).",
    ),
    output: str = typer.Option(
        None, "--output", "-o", help="Output file path (csv or jsonl) to export episode details."
    ),
) -> None:
    """Summarize per-agent scores and dimensions."""

    episodes = _load_episodes(tag, env_id or [])
    if limit > 0:
        episodes = episodes[:limit]

    if output:
        _export_episodes(episodes, output)

    env_stats: dict[str, EnvAggregate] = defaultdict(EnvAggregate)
    overall_stats: EnvAggregate = EnvAggregate()
    skipped = 0

    for episode in episodes:
        if not episode.rewards or isinstance(episode.rewards[0], float):
            skipped += 1
            continue
        rewards = get_rewards_from_episode(episode)
        env_stat = env_stats[episode.environment]
        env_stat.count += 1
        overall_stats.count += 1

        for agent_idx, reward in enumerate(rewards):
            overall_score, dimensions = reward
            agent_dim_map = env_stat.agents[agent_idx].dimension_values
            global_dim_map = overall_stats.agents[agent_idx].dimension_values
            merged_dimensions = dict(dimensions)
            merged_dimensions.setdefault("overall_score", float(overall_score))

            for dim_name, value in merged_dimensions.items():
                if isinstance(value, (int, float)):
                    agent_dim_map[dim_name].append(float(value))
                    global_dim_map[dim_name].append(float(value))

    print(f"Total episodes fetched: {len(episodes)}")
    print(f"Episodes with complete rewards: {overall_stats.count}")
    print(f"Episodes skipped (missing rewards): {skipped}")

    def _print_agent_summary(agent_idx: int, aggregate: EnvAggregate) -> None:
        dim_map = aggregate.agents[agent_idx].dimension_values
        collapse = _collapse(dim_map)
        overall_value = collapse.pop("overall_score", math.nan)
        if top_k > 0:
            collapse_items = list(sorted(collapse.items(), key=lambda item: item[0]))[:top_k]
        else:
            collapse_items = sorted(collapse.items())
        print(
            f"    Agent {agent_idx + 1} overall: {_format_score(overall_value)}"
        )
        for dim_name, value in collapse_items:
            print(f"      - {dim_name}: {_format_score(value)}")

    if per_env:
        for env_id_key in sorted(env_stats.keys()):
            aggregate = env_stats[env_id_key]
            try:
                profile = EnvironmentProfile.get(pk=env_id_key)
                env_title = f"{profile.codename} ({env_id_key})"
            except Exception:
                env_title = env_id_key
            print(f"\nEnvironment: {env_title}\n  Episodes: {aggregate.count}")
            _print_agent_summary(0, aggregate)
            _print_agent_summary(1, aggregate)

    if overall_stats.count:
        print("\n==== Overall across all environments ====")
        _print_agent_summary(0, overall_stats)
        _print_agent_summary(1, overall_stats)


if __name__ == "__main__":
    app()
