"""
KernelSHAP-based History Reconstruction Script for SOTOPIA-EVAL

Key ideas:
1. Use KernelSHAP smart sampling instead of enumerating all 2^N subsets
2. Prioritize: empty set, full set, singletons, subsets near size N/2
3. Much lower compute cost while maintaining Shapley value accuracy

Sampling strategy:
- Required: empty set, full set
- High weight: singleton subsets {i}
- Medium weight: subsets near size N/2
- Low weight: random subsets of other sizes
"""

import json
import itertools
import logging
import random
import math
from typing import List, Dict, Any, Optional, FrozenSet, Set, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import time
import numpy as np
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Message:
    speaker: str
    content: str
    turn: int
    timestamp: Optional[str] = None

@dataclass
class Episode:
    episode_id: str
    messages: List[Message]
    scenario: str
    agent_names: List[str]
    social_goals: Dict[str, str]
    agents_background: Dict[str, str]
    raw_data: Optional[Dict[str, Any]] = None

@dataclass
class ReconstructedSubset:
    """A single reconstructed subset ready for SOTOPIA-EVAL scoring."""
    episode_id: str
    target_agent_id: str
    subset_indices: List[int]
    subset_labels: List[str]
    subset_size: int
    reconstructed_history: str
    target_messages: List[Dict[str, Any]]

    # Episode metadata
    scenario: str
    agents_background: Dict[str, str]
    social_goals: Dict[str, str]
    agent_names: List[str]

    # KernelSHAP sampling metadata
    total_target_messages: int
    subset_key: str
    sampling_weight: float  # KernelSHAP weight
    subset_type: str  # 'empty', 'full', 'singleton', 'random'

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dict for JSONL output."""
        return asdict(self)

class KernelSHAPSampler:
    """KernelSHAP subset sampler."""

    def __init__(self, max_samples: int = 100, random_seed: int = 42):
        self.max_samples = max_samples
        self.random_seed = random_seed
        random.seed(random_seed)
        np.random.seed(random_seed)

    def calculate_shapley_weight(self, subset_size: int, total_features: int) -> float:
        """
        Compute KernelSHAP weight:
        w(|S|) = (M-1) / (C(M,|S|) * |S| * (M-|S|))
        Boundary cases (empty/full set) get a large finite weight.
        """
        M = total_features
        s = subset_size

        # Boundary: empty and full set get highest weight
        if s == 0 or s == M:
            return 1e10

        if M <= 1:
            return 1.0

        try:
            comb = math.comb(M, s)
            if comb == 0 or s == 0 or (M - s) == 0:
                return 1.0
            weight = (M - 1) / (comb * s * (M - s))
            return max(weight, 1e-10)
        except (ValueError, ZeroDivisionError, OverflowError):
            return 1.0

    def sample_subsets(self, n_features: int) -> List[Tuple[List[int], float, str]]:
        """
        Sample subsets using KernelSHAP strategy.

        Returns:
            List[Tuple[subset_indices, weight, subset_type]]
        """
        sampled_subsets = []

        # 1. Required: empty and full set
        sampled_subsets.append(([], 1e10, 'empty'))
        sampled_subsets.append((list(range(n_features)), 1e10, 'full'))

        # 2. High priority: all singleton subsets
        for i in range(n_features):
            weight = self.calculate_shapley_weight(1, n_features)
            sampled_subsets.append(([i], weight, 'singleton'))

        # 3. High priority: all n-1 subsets (leave-one-out)
        for i in range(n_features):
            subset = [j for j in range(n_features) if j != i]
            weight = self.calculate_shapley_weight(n_features - 1, n_features)
            sampled_subsets.append((subset, weight, 'n_minus_1'))

        used_samples = len(sampled_subsets)
        remaining_samples = max(0, self.max_samples - used_samples)

        # 4. Random subsets of other sizes
        if remaining_samples > 0:
            size_samples = {}
            total_weight = 0

            for size in range(2, n_features - 1):
                if size < n_features:
                    weight = self.calculate_shapley_weight(size, n_features)
                    size_samples[size] = weight
                    total_weight += weight

            # Allocate samples proportional to weight
            if total_weight > 0:
                allocated_samples = {}
                total_allocated = 0

                for size, weight in size_samples.items():
                    proportion = weight / total_weight
                    allocated = max(1, int(remaining_samples * proportion))
                    allocated_samples[size] = allocated
                    total_allocated += allocated

                # Scale down if over budget
                if total_allocated > remaining_samples:
                    scale = remaining_samples / total_allocated
                    for size in allocated_samples:
                        allocated_samples[size] = max(1, int(allocated_samples[size] * scale))

                # Do the random sampling
                for size, count in allocated_samples.items():
                    if size >= n_features or count <= 0:
                        continue

                    all_subsets = list(itertools.combinations(range(n_features), size))

                    sampled_count = min(count, len(all_subsets))
                    if sampled_count > 0:
                        selected_subsets = random.sample(all_subsets, sampled_count)

                        weight = self.calculate_shapley_weight(size, n_features)
                        for subset in selected_subsets:
                            sampled_subsets.append((list(subset), weight, 'random'))

        # Deduplicate, keeping highest weight
        unique_subsets = {}
        for subset, weight, subset_type in sampled_subsets:
            key = tuple(sorted(subset))
            if key not in unique_subsets or weight > unique_subsets[key][1]:
                unique_subsets[key] = (list(subset), weight, subset_type)

        final_subsets = list(unique_subsets.values())

        logger.info(f"KernelSHAP sampling: {len(final_subsets)} subsets (n_features={n_features})")
        logger.info(f"  - empty/full: 2")
        logger.info(f"  - singletons: {n_features}")
        logger.info(f"  - n-1 subsets: {n_features}")
        logger.info(f"  - random: {len(final_subsets) - 2 - 2*n_features}")

        return final_subsets

class KernelSHAPHistoryReconstructor(KernelSHAPSampler):
    """Reconstruct dialogue history using KernelSHAP sampling."""

    def __init__(self, max_samples: int = 100, random_seed: int = 42, reconstruction_mode: str = 'shapley', variant: str = 'prefix'):
        """
        Args:
            max_samples: max number of KernelSHAP samples
            random_seed: random seed
            reconstruction_mode: 'shapley' or 'reward_model'
        """
        self.max_samples = max_samples
        self.random_seed = random_seed
        self.reconstruction_mode = reconstruction_mode
        self.variant = variant
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)

    def calculate_shapley_weight(self, subset_size: int, n_features: int) -> float:
        """Compute KernelSHAP weight."""
        if subset_size == 0 or subset_size == n_features:
            return float('inf')

        # Keep the original prefix recipe available for prior experiments.
        if self.variant == "coalition":
            return super().calculate_shapley_weight(subset_size, n_features)
        comb = math.comb(n_features - 1, subset_size)
        weight = (n_features - 1) / (comb * subset_size * (n_features - subset_size))
        return weight

    def sample_subsets(self, n: int) -> List[Tuple[List[int], float, str]]:
        """
        Sample subsets based on reconstruction mode.

        Args:
            n: number of features (messages)

        Returns:
            List[Tuple[subset_indices, weight, subset_type]]
        """
        if self.reconstruction_mode == 'reward_model':
            # Reward model mode: only empty set + singletons
            sampled_subsets = [([], 1.0, "empty")]
            for i in range(n):
                sampled_subsets.append(([i], 1.0, "singleton"))
            logger.info(f"Reward model mode: {len(sampled_subsets)} subsets (empty + {n} singletons)")
            return sampled_subsets

        # Shapley mode: sample by KernelSHAP weights
        sampled_subsets = []

        # 1. Always include empty and full set
        sampled_subsets.append(([], float('inf'), "empty"))
        sampled_subsets.append((list(range(n)), float('inf'), "full"))

        # 2. All singleton subsets
        for i in range(n):
            weight = self.calculate_shapley_weight(1, n)
            sampled_subsets.append(([i], weight, 'singleton'))

        # 3. All n-1 subsets (leave-one-out)
        for i in range(n):
            subset = [j for j in range(n) if j != i]
            weight = self.calculate_shapley_weight(n - 1, n)
            sampled_subsets.append((subset, weight, 'n_minus_1'))

        used_samples = len(sampled_subsets)
        remaining_samples = max(0, self.max_samples - used_samples)

        # 4. Random subsets of other sizes
        if remaining_samples > 0:
            size_samples = {}
            total_weight = 0

            for size in range(2, n - 1):
                if size < n:
                    weight = self.calculate_shapley_weight(size, n)
                    size_samples[size] = weight
                    total_weight += weight

            if total_weight > 0:
                allocated_samples = {}
                total_allocated = 0

                for size, weight in size_samples.items():
                    proportion = weight / total_weight
                    allocated = max(1, int(remaining_samples * proportion))
                    allocated_samples[size] = allocated
                    total_allocated += allocated

                if total_allocated > remaining_samples:
                    scale = remaining_samples / total_allocated
                    for size in allocated_samples:
                        allocated_samples[size] = max(1, int(allocated_samples[size] * scale))

                for size, count in allocated_samples.items():
                    if size >= n or count <= 0:
                        continue

                    all_subsets = list(itertools.combinations(range(n), size))
                    sampled_count = min(count, len(all_subsets))
                    if sampled_count > 0:
                        selected_subsets = random.sample(all_subsets, sampled_count)
                        weight = self.calculate_shapley_weight(size, n)
                        for subset in selected_subsets:
                            sampled_subsets.append((list(subset), weight, 'random'))

        # Deduplicate, keeping highest weight
        unique_subsets = {}
        for subset, weight, subset_type in sampled_subsets:
            key = tuple(sorted(subset))
            if key not in unique_subsets or weight > unique_subsets.get(key, (None, -1))[1]:
                unique_subsets[key] = (list(subset), weight, subset_type)

        final_subsets = list(unique_subsets.values())

        logger.info(f"KernelSHAP sampling: {len(final_subsets)} subsets (n_features={n})")
        return final_subsets

    def process_episode(self, episode: Episode, target_agent_id: str) -> List[ReconstructedSubset]:
        """
        Reconstruct subset histories for a given episode and target agent using KernelSHAP sampling.

        Returns:
            List[ReconstructedSubset]: reconstructed results for sampled subsets
        """
        # Extract target agent's messages
        agent_messages = [m for m in episode.messages if m.speaker == target_agent_id]
        if not agent_messages:
            logger.warning(f"No messages found for agent {target_agent_id} in episode {episode.episode_id}")
            return []

        n = len(agent_messages)
        logger.info(f"Reconstructing {n} messages from {target_agent_id} (episode {episode.episode_id})")

        # Sample subsets via KernelSHAP
        sampled_subsets_info = self.sample_subsets(n)
        reconstructed_subsets = []

        for i, (subset_indices, weight, subset_type) in enumerate(sampled_subsets_info):
            subset_labels = [f"a{idx+1}" for idx in subset_indices] if subset_indices else ["∅"]
            subset_key = ",".join(map(str, sorted(subset_indices))) if subset_indices else "empty"

            logger.info(f"Processing subset {i+1}/{len(sampled_subsets_info)}: {subset_labels} (type={subset_type}, weight={weight:.6f})")

            # Reconstruct history
            reconstructed_history = self._reconstruct_history_from_original_data(
                episode, agent_messages, subset_indices
            )

            # Build target messages list
            target_messages = []
            for idx in subset_indices:
                msg = agent_messages[idx]
                global_turn_index = next(
                    (i for i, m in enumerate(episode.messages) if m.turn == msg.turn and m.speaker == msg.speaker),
                    -1
                )
                target_messages.append({
                    "message_index": idx,
                    "global_turn_index": global_turn_index,
                    "speaker": msg.speaker,
                    "content": msg.content,
                    "turn": msg.turn,
                    "timestamp": msg.timestamp
                })

            reconstructed_subset = ReconstructedSubset(
                episode_id=episode.episode_id,
                target_agent_id=target_agent_id,
                subset_indices=subset_indices,
                subset_labels=subset_labels,
                subset_size=len(subset_indices),
                reconstructed_history=reconstructed_history,
                target_messages=target_messages,
                scenario=episode.scenario,
                agents_background=episode.agents_background,
                social_goals=episode.social_goals,
                agent_names=episode.agent_names,
                total_target_messages=n,
                subset_key=subset_key,
                # Keep boundary rows valid in strict JSON and sklearn.
                sampling_weight=weight if math.isfinite(weight) else 1e10,
                subset_type=subset_type
            )

            reconstructed_subsets.append(reconstructed_subset)

        return reconstructed_subsets

    def _reconstruct_history_from_original_data(self, episode: Episode, messages: List[Message],
                                              subset_indices: List[int]) -> str:
        """
        Reconstruct history H(S) from original dialogue data.
        Logic:
        1. Find the latest turn among all selected messages.
        2. Include all original dialogue before that turn as history.
        Earlier selected turns may also be in this prefix.
        """
        if not subset_indices:
            return ""

        # Find the latest turn in the subset
        selected_messages = [messages[i] for i in subset_indices]
        if not selected_messages:
            return ""
        latest_turn_in_subset = max(msg.turn for msg in selected_messages)

        reconstructed_history = []

        # Build history from all turns before the latest subset turn
        if episode.raw_data and 'raw_messages' in episode.raw_data:
            for turn_idx, turn_messages in enumerate(episode.raw_data['raw_messages']):
                if turn_idx >= latest_turn_in_subset:
                    break

                for msg_data in turn_messages:
                    speaker, _, content = msg_data[0], msg_data[1], msg_data[2]
                    if speaker != "Environment" and content and content.strip() and content.strip() != "did nothing":
                        if "left the conversation" in content:
                            content = "left the conversation"
                        elif content.strip().startswith("said:"):
                            content = content.strip()[6:].strip()

                        if content:
                            reconstructed_history.append(f"{speaker}: {content}")

        return "\n".join(reconstructed_history)

def coalition_history(episode: Episode, subset: ReconstructedSubset) -> str:
    """Retain each selected turn and the immediately following partner reply."""
    selected = {message["global_turn_index"] for message in subset.target_messages}
    lines = []
    for index, message in enumerate(episode.messages):
        reply = index - 1 in selected and message.speaker != subset.target_agent_id
        if index in selected or reply:
            lines.append(f"{message.speaker}: {message.content}")
    return "\n".join(lines)


def load_episode_from_jsonl(json_line: str) -> Episode:
    """Load an Episode from a JSONL line."""
    data = json.loads(json_line)

    episode_id = data.get('episode_id', '')
    scenario = data.get('scenario', '')
    agents_background = data.get('agents_background', {})
    agent_names = list(agents_background.keys())
    social_goals = {}

    if 'raw_messages' in data and data['raw_messages']:
        initial_prompts = data['raw_messages'][0]
        for prompt_data in initial_prompts:
            if len(prompt_data) >= 3:
                agent_name = prompt_data[1]
                context_text = prompt_data[2]
                if agent_name in agent_names:
                    for line in context_text.split('\n'):
                        goal_marker = f"{agent_name}'s goal:"
                        if goal_marker in line:
                            goal_description = line.split(goal_marker, 1)[1].strip()
                            if goal_description and goal_description.lower() != "unknown":
                                social_goals[agent_name] = goal_description
                                break

    messages = []
    if 'raw_messages' in data:
        for turn_idx, turn_messages in enumerate(data['raw_messages']):
            for msg_data in turn_messages:
                if len(msg_data) >= 3:
                    speaker = msg_data[0]
                    content = msg_data[2]

                    if speaker != "Environment" and content and content.strip() != "did nothing":
                        if "left the conversation" in content:
                            content = "left the conversation"
                        elif content.strip().startswith("said:"):
                            content = content.strip()[6:].strip()

                        if content:
                            messages.append(Message(
                                speaker=speaker,
                                content=content,
                                turn=turn_idx
                            ))

    return Episode(
        episode_id=episode_id,
        messages=messages,
        scenario=scenario,
        agent_names=agent_names,
        social_goals=social_goals,
        agents_background=agents_background,
        raw_data=data
    )

def process_jsonl_with_kernelshap(input_file: str, output_file: str,
                                target_agent_pattern: Optional[str] = None,
                                max_samples: int = 100,
                                random_seed: int = 42,
                                reconstruction_mode: str = 'shapley', variant: str = 'prefix') -> None:
    """
    Batch-process a JSONL file using KernelSHAP sampling.

    Args:
        input_file: input JSONL path
        output_file: output JSONL path
        target_agent_pattern: regex to match target agent IDs
        max_samples: max number of sampled subsets
        random_seed: random seed
        reconstruction_mode: 'shapley' or 'reward_model'
    """
    reconstructor = KernelSHAPHistoryReconstructor(
        max_samples=max_samples,
        random_seed=random_seed,
        reconstruction_mode=reconstruction_mode, variant=variant
    )

    total_subsets = 0
    total_episodes = 0

    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:

        for line_num, line in enumerate(infile, 1):
            line = line.strip()
            if not line:
                continue

            try:
                logger.info(f"Processing episode on line {line_num}...")
                total_episodes += 1

                episode = load_episode_from_jsonl(line)

                # Determine target agents
                target_agent_ids = [name for name in episode.agent_names if not target_agent_pattern or re.search(target_agent_pattern, name)]
                if not target_agent_ids:
                    logger.warning(f"Line {line_num}: no agent matched pattern '{target_agent_pattern}' in episode {episode.episode_id}. Skipping.")
                    continue

                for target_agent_id in target_agent_ids:
                    logger.info(f"Processing episode={episode.episode_id}, agent={target_agent_id}")

                    # Generate reconstructed subsets for each agent
                    reconstructed_subsets = reconstructor.process_episode(episode, target_agent_id)

                    if reconstructed_subsets:
                        total_subsets += len(reconstructed_subsets)
                        for subset_data in reconstructed_subsets:
                            row = subset_data.to_dict()
                            row["variant"] = variant
                            if variant == "coalition":
                                # Keep the pre-action prefix for RM training separate from H(S).
                                row["simulation_history"] = coalition_history(episode, subset_data)
                            outfile.write(json.dumps(row, allow_nan=False) + '\n')

            except json.JSONDecodeError:
                logger.error(f"JSON decode failed on line {line_num}. Skipping.")
                continue
            except Exception as e:
                logger.error(f"Error on line {line_num}: {e}", exc_info=True)
                error_record = {
                    "error": True,
                    "episode_id": f"error_line_{line_num}",
                    "error_message": str(e),
                    "original_line": line[:200] + "..." if len(line) > 200 else line
                }
                outfile.write(json.dumps(error_record) + '\n')

    logger.info(f"KernelSHAP reconstruction done:")
    logger.info(f"  - Processed {total_episodes} episodes")
    logger.info(f"  - Generated {total_subsets} sampled subsets")
    logger.info(f"  - Output saved to: {output_file}")

def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(
        description='KernelSHAP-based History Reconstruction Script',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
KernelSHAP sampling strategy:
  - Required: empty set, full set
  - High weight: singletons {i}, n-1 subsets
  - Smart sampling: random subsets of other sizes

Cost comparison:
  - Brute force: O(2^N) exponential
  - KernelSHAP: O(max_samples) linear

Examples:
  python kernelshap_history_reconstruction.py input.jsonl output.jsonl --max-samples 50
  python kernelshap_history_reconstruction.py input.jsonl output.jsonl --target-agent agent_0 --max-samples 100
        """
    )

    parser.add_argument("--input-file", required=True, help="Input JSONL file path")
    parser.add_argument("--output-file", required=True, help="Output JSONL file path")
    parser.add_argument("--agent", help="Regex pattern for target agent ID (e.g., 'agent1')")
    parser.add_argument("--max-samples", type=int, default=100, help="Max sampled subsets per contributor")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--mode", type=str, default="shapley", choices=['shapley', 'reward_model'], help="Reconstruction mode: 'shapley' for Shapley values, 'reward_model' for reward model data")
    parser.add_argument("--variant", choices=["prefix", "coalition"], default="prefix",
                        help="Original prefix recipe or selected utterances with immediate replies and symmetric kernel")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    process_jsonl_with_kernelshap(
        input_file=args.input_file,
        output_file=args.output_file,
        target_agent_pattern=args.agent,
        max_samples=args.max_samples,
        random_seed=args.seed,
        reconstruction_mode=args.mode, variant=args.variant
    )

if __name__ == "__main__":
    main()
