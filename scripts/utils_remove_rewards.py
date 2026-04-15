#!/usr/bin/env python3
"""
Script to remove all reward, scoring, and evaluation fields from JSONL files.

Processes JSONL files and removes various reward and scoring fields
commonly found in dialogue evaluation data, creating clean files without
any evaluation metrics.

Usage:
    python remove_rewards_from_jsonl.py input.jsonl output.jsonl
    python remove_rewards_from_jsonl.py --input input.jsonl --output output.jsonl
    python remove_rewards_from_jsonl.py --batch data/
"""

import json
import argparse
import os
from pathlib import Path
from typing import Dict, Any, List, Set
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Comprehensive list of reward/scoring fields to remove
REWARD_FIELDS_TO_REMOVE: Set[str] = {
    # Direct reward fields
    'reward', 'rewards', 'score', 'scores', 'rating', 'ratings',
    'evaluation', 'evaluations', 'assessment', 'assessments',
    'reward_prompt', 'rewards_prompt', 'score_prompt', 'scores_prompt',
    'eval_prompt', 'evaluation_prompt', 'scoring_prompt',

    # Specific evaluation metrics
    'believability', 'relationship', 'knowledge', 'secret', 'social_rules',
    'goal', 'goal_completion', 'goal_progress', 'goal_achievement',
    'utility', 'utilities', 'shapley_values', 'shapley_value',
    'eu_shapley', 'eu_shapley_values', 'marginal_contribution',

    # Model-specific scores
    'sotopia_score', 'sotopia_scores', 'gpt_score', 'gpt_scores',
    'llm_score', 'llm_scores', 'judge_score', 'judge_scores',
    'human_score', 'human_scores', 'annotator_score', 'annotator_scores',
    'model_score', 'model_scores', 'ai_score', 'ai_scores',

    # Performance metrics
    'performance', 'performance_metrics', 'quality_score', 'quality_scores',
    'coherence', 'coherence_score', 'relevance', 'relevance_score',
    'helpfulness', 'helpfulness_score', 'accuracy', 'accuracy_score',
    'success', 'success_rate', 'failure', 'failure_rate',

    # Preference and ranking
    'preference', 'preferences', 'ranking', 'rankings', 'rank',
    'comparison', 'comparisons', 'winner', 'loser', 'tie',
    'better', 'worse', 'preferred', 'chosen', 'rejected',

    # Numbered scores
    'score_1', 'score_2', 'score_3', 'score_4', 'score_5',
    'rating_1', 'rating_2', 'rating_3', 'rating_4', 'rating_5',
    'reward_1', 'reward_2', 'reward_3', 'reward_4', 'reward_5',
    'agent_1_score', 'agent_2_score', 'agent1_score', 'agent2_score',
    'player_1_score', 'player_2_score', 'player1_score', 'player2_score',

    # Other evaluation fields
    'feedback', 'comment', 'comments', 'explanation', 'explanations',
    'justification', 'justifications', 'reason', 'reasons',
    'critique', 'critiques', 'analysis', 'analyses',
    'review', 'reviews', 'evaluation_text', 'score_explanation',

    # Sotopia-specific fields
    'social_score', 'social_scores', 'believability_score',
    'relationship_score', 'knowledge_score', 'secret_score',
    'social_rules_score', 'goal_score', 'sotopia_eval',
    'sotopia_evaluation', 'environment_score', 'episode_score',

    # Additional common fields
    'verdict', 'decision', 'judgment', 'judgement', 'label', 'labels',
    'classification', 'category', 'categories', 'tag', 'tags',
    'metric', 'metrics', 'measure', 'measures', 'value', 'values',

    # Prompt-related fields
    'prompt', 'prompts', 'instruction', 'instructions',
    'eval_instruction', 'score_instruction', 'rating_instruction',

    # Result and outcome fields
    'result', 'results', 'outcome', 'outcomes', 'output', 'outputs',
    'response_score', 'response_rating', 'response_evaluation'
}

# Nested field patterns to check
NESTED_REWARD_PATTERNS: List[str] = [
    'agent_1', 'agent_2', 'agent1', 'agent2', 'player_1', 'player_2',
    'participant_1', 'participant_2', 'user', 'assistant', 'bot'
]


def should_remove_field(field_name: str) -> bool:
    """Check if a field should be removed based on its name."""
    field_lower = field_name.lower()

    if field_lower in REWARD_FIELDS_TO_REMOVE:
        return True

    reward_patterns = [
        'score', 'rating', 'reward', 'evaluation', 'assessment',
        'judge', 'eval', 'metric', 'measure', 'value', 'result',
        'outcome', 'performance', 'quality', 'success', 'failure',
        'preference', 'ranking', 'feedback', 'comment', 'critique',
        'analysis', 'review', 'verdict', 'decision', 'judgment',
        'classification', 'label', 'tag', 'prompt', 'instruction',
        'explanation', 'justification', 'reason', 'shapley',
        'utility', 'believability', 'relationship', 'knowledge',
        'secret', 'social', 'goal', 'sotopia', 'gpt', 'llm',
        'human', 'annotator', 'model', 'ai', 'bot'
    ]

    for pattern in reward_patterns:
        if pattern in field_lower:
            # Avoid removing essential non-reward fields
            essential_patterns = ['message', 'agent_id', 'action_type', 'episode_idx',
                                'environment', 'models', 'persona', 'background', 'context']
            if any(essential in field_lower for essential in essential_patterns):
                continue
            return True

    import re
    if re.match(r'.*(agent|player|participant|user|assistant|bot).*(_\d+|[12345]).*', field_lower):
        if any(pattern in field_lower for pattern in ['score', 'rating', 'reward', 'eval']):
            return True

    if any(field_lower.endswith(suffix) for suffix in ['_prompt', '_instruction', '_explanation', '_comment', '_feedback']):
        return True

    return False


def clean_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively remove reward and scoring fields from a dictionary."""
    if not isinstance(data, dict):
        return data

    cleaned = {}

    for key, value in data.items():
        if should_remove_field(key):
            logger.debug(f"Removing field: {key}")
            continue

        if isinstance(value, dict):
            cleaned_value = clean_dict(value)
            if cleaned_value:
                cleaned[key] = cleaned_value
        elif isinstance(value, list):
            cleaned_list = []
            for item in value:
                if isinstance(item, dict):
                    cleaned_item = clean_dict(item)
                    if cleaned_item:
                        cleaned_list.append(cleaned_item)
                else:
                    cleaned_list.append(item)
            if cleaned_list:
                cleaned[key] = cleaned_list
        else:
            cleaned[key] = value

    return cleaned


def process_jsonl_file(input_path: str, output_path: str) -> None:
    """Process a single JSONL file to remove reward fields."""
    input_file = Path(input_path)
    output_file = Path(output_path)

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    processed_count = 0
    removed_fields_count = 0

    logger.info(f"Processing: {input_path} -> {output_path}")

    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:

        for line_num, line in enumerate(infile, 1):
            line = line.strip()
            if not line:
                continue

            try:
                original_data = json.loads(line)
                original_field_count = count_fields(original_data)

                cleaned_data = clean_dict(original_data)
                cleaned_field_count = count_fields(cleaned_data)

                fields_removed = original_field_count - cleaned_field_count
                removed_fields_count += fields_removed

                outfile.write(json.dumps(cleaned_data, ensure_ascii=False) + '\n')
                processed_count += 1

                if fields_removed > 0:
                    logger.debug(f"Line {line_num}: Removed {fields_removed} fields")

            except json.JSONDecodeError as e:
                logger.error(f"Error parsing JSON at line {line_num}: {e}")
                continue
            except Exception as e:
                logger.error(f"Error processing line {line_num}: {e}")
                continue

    logger.info(f"Processed {processed_count} records")
    logger.info(f"Removed {removed_fields_count} reward/scoring fields total")
    logger.info(f"Output saved to: {output_path}")


def count_fields(data: Any) -> int:
    """Recursively count the number of fields in a data structure."""
    if isinstance(data, dict):
        count = len(data)
        for value in data.values():
            count += count_fields(value)
        return count
    elif isinstance(data, list):
        count = 0
        for item in data:
            count += count_fields(item)
        return count
    else:
        return 0


def preview_fields_to_remove(input_path: str) -> None:
    """Preview which fields would be removed without actually removing them."""
    input_file = Path(input_path)

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    all_fields_to_remove = set()
    sample_count = 0
    max_samples = 10

    logger.info(f"Previewing fields to remove from: {input_path}")

    with open(input_file, 'r', encoding='utf-8') as infile:
        for line_num, line in enumerate(infile, 1):
            if sample_count >= max_samples:
                break

            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                fields_to_remove = find_fields_to_remove(data)
                all_fields_to_remove.update(fields_to_remove)
                sample_count += 1

            except json.JSONDecodeError as e:
                logger.error(f"Error parsing JSON at line {line_num}: {e}")
                continue

    if all_fields_to_remove:
        print(f"\nFields that will be removed (found in first {sample_count} records):")
        for field in sorted(all_fields_to_remove):
            print(f"  - {field}")
        print(f"\nTotal: {len(all_fields_to_remove)} field types will be removed")
    else:
        print("No reward/scoring fields found to remove.")


def find_fields_to_remove(data: Any, prefix: str = "") -> Set[str]:
    """Recursively find all fields that would be removed."""
    fields_to_remove = set()

    if isinstance(data, dict):
        for key, value in data.items():
            current_path = f"{prefix}.{key}" if prefix else key

            if should_remove_field(key):
                fields_to_remove.add(current_path)
            else:
                nested_fields = find_fields_to_remove(value, current_path)
                fields_to_remove.update(nested_fields)
    elif isinstance(data, list):
        for i, item in enumerate(data):
            nested_fields = find_fields_to_remove(item, f"{prefix}[{i}]" if prefix else f"[{i}]")
            fields_to_remove.update(nested_fields)

    return fields_to_remove


from typing import Optional

def process_batch(input_dir: str, output_dir: Optional[str] = None) -> None:
    """Process all JSONL files in a directory."""
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if output_dir is None:
        output_dir = str(input_path) + "_cleaned"

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    jsonl_files = list(input_path.glob("*.jsonl")) + list(input_path.glob("*.json"))

    if not jsonl_files:
        logger.warning(f"No JSONL files found in {input_dir}")
        return

    logger.info(f"Found {len(jsonl_files)} files to process")

    for input_file in jsonl_files:
        output_file = output_path / input_file.name
        try:
            process_jsonl_file(str(input_file), str(output_file))
        except Exception as e:
            logger.error(f"Failed to process {input_file}: {e}")

    logger.info(f"Batch processing complete. Output directory: {output_dir}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Remove all reward and scoring fields from JSONL files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process single file
  python remove_rewards_from_jsonl.py input.jsonl output.jsonl

  # Process single file with explicit arguments
  python remove_rewards_from_jsonl.py --input data/episodes.jsonl --output data/episodes_clean.jsonl

  # Process all JSONL files in a directory
  python remove_rewards_from_jsonl.py --batch data/

  # Process directory with custom output location
  python remove_rewards_from_jsonl.py --batch data/ --output-dir data_cleaned/
        """
    )

    parser.add_argument('input_file', nargs='?', help='Input JSONL file')
    parser.add_argument('output_file', nargs='?', help='Output JSONL file')

    parser.add_argument('--input', '-i', help='Input JSONL file')
    parser.add_argument('--output', '-o', help='Output JSONL file')
    parser.add_argument('--batch', '-b', help='Process all JSONL files in directory')
    parser.add_argument('--output-dir', help='Output directory for batch processing')
    parser.add_argument('--verbose', '-v', action='store_true', help='Enable verbose logging')
    parser.add_argument('--list-fields', action='store_true', help='List all fields that would be removed')
    parser.add_argument('--preview', '-p', help='Preview which fields would be removed from a file without actually removing them')

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.list_fields:
        print("Fields that will be removed:")
        for field in sorted(REWARD_FIELDS_TO_REMOVE):
            print(f"  - {field}")
        print(f"\nTotal: {len(REWARD_FIELDS_TO_REMOVE)} field patterns")
        return

    if args.preview:
        preview_fields_to_remove(args.preview)
        return

    try:
        if args.batch:
            process_batch(args.batch, args.output_dir)
        else:
            input_file = args.input or args.input_file
            output_file = args.output or args.output_file

            if not input_file or not output_file:
                parser.error("Must specify input and output files, or use --batch mode")

            process_jsonl_file(input_file, output_file)

    except Exception as e:
        logger.error(f"Error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
