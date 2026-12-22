# calculate_rewards_robust.py

import json
import os
import argparse
import logging
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LinearRegression
from typing import List, Dict, Any, Tuple, Set

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Evaluation metric paths to compute
METRIC_PATHS = [
    "goal.score",
    "relationship.score",
    "knowledge.score",
]

def get_nested_value(data: Dict[str, Any], full_key_path: str) -> Any:
    """Safely retrieve a value from a nested dict using dot-separated path."""
    keys = full_key_path.split('.')
    value = data
    for key in keys:
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return None
    return value

def load_completed_tasks(output_file: str) -> Set[Tuple[str, str]]:
    """Load already-completed (episode_id, agent_id) pairs from the output file."""
    completed = set()
    if not os.path.exists(output_file):
        logger.info("Output file does not exist; will create a new one.")
        return completed

    with open(output_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                task_id = (data.get('episode_id'), data.get('target_agent_id'))
                if all(task_id):
                    completed.add(task_id)
            except (json.JSONDecodeError, KeyError):
                continue  # skip corrupted lines
    logger.info(f"Loaded {len(completed)} completed tasks from output file.")
    return completed


def normalize_total_messages(raw):
    """Normalize total_messages to int; return None if unparseable."""
    if isinstance(raw, list):
        for v in raw:
            try:
                return int(v)
            except (TypeError, ValueError):
                continue
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None

def calculate_all_rewards_robustly(input_file: str, output_file: str, include_utility: bool = False):
    """Read scored simulations, compute per-message Shapley rewards, and append to output."""
    metrics = METRIC_PATHS + (["utility.score"] if include_utility else [])
    # 1. Read and group all simulation results
    grouped_simulations = defaultdict(list)
    logger.info(f"Reading and grouping simulation data from {input_file}...")
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                info = data.get('_simulation_info', {})

                # Unified field extraction (root first, fallback to _simulation_info)
                episode_id = data.get('episode_id') or info.get('episode_id')
                target_agent_id_raw = data.get('target_agent_id') or info.get('target_agent_id') or info.get('target_agent_name')
                if episode_id is None or target_agent_id_raw is None:
                    continue
                target_agent_id = str(target_agent_id_raw)

                # Extract scores dict
                scores_source = None
                # Case 1: nested evaluation_results.{agent}.{metric_path}
                evaluation_results = info.get('evaluation_results') or data.get('evaluation_results')
                if isinstance(evaluation_results, dict) and target_agent_id in evaluation_results:
                    agent_evals = evaluation_results[target_agent_id]
                    scores_source = {}
                    for metric_path in METRIC_PATHS:
                        val = get_nested_value(agent_evals, metric_path)
                        if val is not None:
                            scores_source[metric_path] = val
                # Case 2: flat model_scores at root level
                if (not scores_source) and 'model_scores' in data and isinstance(data['model_scores'], dict):
                    flat_scores = data['model_scores']
                    scores_source = {m: flat_scores[m] for m in METRIC_PATHS if m in flat_scores}

                if not scores_source:
                    continue

                if include_utility:
                    if not all(m in scores_source for m in METRIC_PATHS):
                        raise ValueError("Weighted utility needs goal, relationship and knowledge")
                    scores_source["utility.score"] = (
                        0.5 * float(scores_source["goal.score"])
                        + 0.3 * float(scores_source["relationship.score"])
                        + 0.2 * float(scores_source["knowledge.score"])
                    )

                subset_key = data.get('subset_key') or info.get('subset_key')
                sampling_weight = data.get('sampling_weight') or info.get('sampling_weight')
                total_messages = (data.get('total_target_messages') or info.get('total_target_messages') or
                                   data.get('total_messages') or info.get('total_messages'))

                record = {
                    'subset_key': subset_key,
                    'sampling_weight': sampling_weight if sampling_weight is not None else 1.0,
                    'total_messages': total_messages,
                    'scores': scores_source
                }
                grouped_simulations[(episode_id, target_agent_id)].append(record)
            except json.JSONDecodeError:
                continue
            except Exception as e:
                if include_utility:
                    raise
                logger.debug(f"Failed to parse line: {e}")

    logger.info(f"Found {len(grouped_simulations)} independent SHAP experiments.")

    # 2. Load completed tasks
    completed_tasks = load_completed_tasks(output_file)

    # 3. Process each experiment and append results
    successful_writes = 0
    with open(output_file, 'a', encoding='utf-8') as f_out:
        for (episode_id, agent_id), records in grouped_simulations.items():

            # Skip already completed tasks
            if (episode_id, agent_id) in completed_tasks:
                logger.debug(f"Skipping already-completed task: {episode_id} / {agent_id}")
                continue

            logger.debug(f"Computing rewards for agent '{agent_id}' in episode '{episode_id}'...")

            episode_result = {
                "episode_id": episode_id,
                "target_agent_id": agent_id,
                "rewards_by_metric": {}
            }

            for metric_path in metrics:
                aggregated_scores = {}
                for rec in records:
                    if metric_path in rec['scores']:
                        subset_key = rec['subset_key']
                        if subset_key is None:
                            continue
                        if subset_key not in aggregated_scores:
                            aggregated_scores[subset_key] = {
                                'scores': [],
                                'weight': None,
                                'total_messages': rec['total_messages']
                            }
                        aggregated_scores[subset_key]['scores'].append(rec['scores'][metric_path])
                        if aggregated_scores[subset_key]['weight'] is None:
                            aggregated_scores[subset_key]['weight'] = rec['sampling_weight']
                            if aggregated_scores[subset_key]['total_messages'] is None:
                                aggregated_scores[subset_key]['total_messages'] = rec['total_messages']

                if not aggregated_scores:
                    logger.warning(f"  -> No score data for metric '{metric_path}' in episode {episode_id} / agent {agent_id}. Skipping.")
                    continue

                try:
                    if 'empty' not in aggregated_scores:
                        raise KeyError("Missing 'empty' subset data.")

                    N = normalize_total_messages(aggregated_scores['empty']['total_messages'])
                    if N is None:
                        raise TypeError("'total_messages' is not a valid integer.")

                    full_set_key = ",".join(str(i) for i in range(N))
                    if full_set_key not in aggregated_scores:
                        raise KeyError(f"Missing full set '{full_set_key}' data.")

                    v_empty = np.mean(aggregated_scores['empty']['scores'])
                    v_full = np.mean(aggregated_scores[full_set_key]['scores'])
                except (KeyError, TypeError) as e:
                    logger.error(f"  -> Missing critical subset or metadata for metric '{metric_path}' in episode {episode_id} / agent {agent_id}: {e}")
                    continue

                # Build design matrix for weighted linear regression
                X_rows, y_rows, w_rows = [], [], []
                for subset_key, subset_data in aggregated_scores.items():
                    z = np.zeros(N)
                    if subset_key != 'empty':
                        try:
                            indices = [int(i) for i in subset_key.split(',') if i != '']
                        except ValueError:
                            logger.debug(f"  -> Invalid subset_key skipped: {subset_key}")
                            continue
                        for idx in indices:
                            if 0 <= idx < N:
                                z[idx] = 1
                    X_rows.append(z)
                    y_rows.append(np.mean(subset_data['scores']))
                    weight_val = subset_data.get('weight')
                    if weight_val is None:
                        weight_val = 1.0
                    elif weight_val == float("inf"):
                        weight_val = 1e10
                    w_rows.append(weight_val)

                if not X_rows:
                    logger.warning(f"  -> No usable subsets for metric '{metric_path}'.")
                    continue

                X = np.array(X_rows)
                y = np.array(y_rows)
                weights = np.array(w_rows)
                y_adjusted = y - v_empty

                try:
                    model = LinearRegression(fit_intercept=False)
                    model.fit(X, y_adjusted, sample_weight=weights)
                    shapley_values = model.coef_
                except Exception as e:
                    logger.error(f"  -> Linear regression failed for metric {metric_path}: {e}")
                    continue

                metric_result = {
                    "total_messages": N,
                    "shapley_rewards": [
                        {"message_index": i, "reward": round(float(val), 4)} for i, val in enumerate(shapley_values)
                    ],
                    "diagnostics": {
                        "num_subsets_used": len(aggregated_scores),
                        "v_empty": round(float(v_empty), 4),
                        "v_full": round(float(v_full), 4),
                        "sum_of_rewards": round(float(np.sum(shapley_values)), 4),
                        "v_full_minus_v_empty": round(float(v_full - v_empty), 4)
                    }
                }
                episode_result["rewards_by_metric"][metric_path] = metric_result
                logger.debug(f"  -> Metric '{metric_path}' done.")

            # Write result if any metric was successfully computed
            if episode_result["rewards_by_metric"]:
                f_out.write(json.dumps(episode_result, ensure_ascii=False) + '\n')
                successful_writes += 1
                logger.debug(f"Wrote result for agent '{agent_id}' in episode '{episode_id}'.")

    logger.info("All computable tasks processed.")
    logger.info(f"Appended {successful_writes} new results to {output_file}.")


def main():
    parser = argparse.ArgumentParser(
        description="Robustly compute and append per-message rewards (KernelSHAP) across multiple metrics.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('input_file', help="Input JSONL file with scored simulation results.")
    parser.add_argument('output_file', help="Output JSONL file for reward results (append mode).")
    parser.add_argument(
        '--log-level',
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help="Logging level (default: INFO)."
    )

    parser.add_argument("--include-utility", action="store_true",
                        help="Also fit weighted trajectory utility (goal 0.5, relationship 0.3, knowledge 0.2)")
    args = parser.parse_args()

    logging.getLogger().setLevel(args.log_level.upper())

    calculate_all_rewards_robustly(args.input_file, args.output_file, args.include_utility)

if __name__ == "__main__":
    main()
