
import json
import argparse
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Score dimensions to keep
REQUIRED_SCORES = {
    "goal.score",
    "relationship.score",
    "knowledge.score",
}

def format_data_for_reward_calculation(input_file: str, output_file: str):
    """
    Reformat inference output into the structure expected by the reward calculation script.

    Args:
        input_file: JSONL file from the inference script.
        output_file: reformatted JSONL for reward calculation.
    """
    input_path = Path(input_file)
    output_path = Path(output_file)

    if not input_path.exists():
        logger.error(f"Input file not found: {input_file}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed_lines = 0
    error_lines = 0

    logger.info(f"Converting '{input_file}'...")
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:

        for i, line in enumerate(f_in):
            try:
                original_data = json.loads(line)

                # Extract model scores
                model_scores = original_data.get("model_scores")
                if not model_scores or not isinstance(model_scores, dict):
                    logger.warning(f"Line {i+1}: missing or invalid 'model_scores', skipping.")
                    error_lines += 1
                    continue

                # Get target agent ID (root level first, then _simulation_info)
                target_agent_id = original_data.get('target_agent_id') or \
                                  original_data.get('_simulation_info', {}).get('target_agent_name')

                if not target_agent_id:
                    logger.warning(f"Line {i+1}: cannot determine 'target_agent_id', skipping.")
                    error_lines += 1
                    continue

                # Build nested evaluation_results structure
                new_evaluation_results = {
                    target_agent_id: {
                        "goal": {},
                        "relationship": {},
                        "knowledge": {}
                    }
                }

                found_scores = 0
                for key, value in model_scores.items():
                    if key in REQUIRED_SCORES:
                        # e.g. "goal.score" -> ["goal", "score"]
                        parts = key.split('.')
                        if len(parts) == 2:
                            category, score_name = parts
                            if category in new_evaluation_results[target_agent_id]:
                                new_evaluation_results[target_agent_id][category][score_name] = value
                                found_scores += 1

                if found_scores < len(REQUIRED_SCORES):
                    logger.warning(f"Line {i+1}: only found {found_scores}/{len(REQUIRED_SCORES)} required scores.")

                # Copy original data and swap model_scores -> evaluation_results
                final_data = original_data.copy()
                final_data.pop("model_scores", None)
                final_data["evaluation_results"] = new_evaluation_results

                f_out.write(json.dumps(final_data, ensure_ascii=False) + '\n')
                processed_lines += 1

            except json.JSONDecodeError:
                logger.error(f"JSON parse error on line {i+1}, skipping.")
                error_lines += 1
            except Exception as e:
                logger.error(f"Unexpected error on line {i+1}: {e}", exc_info=True)
                error_lines += 1

    logger.info("Conversion done.")
    logger.info(f"Processed: {processed_lines}, Skipped/errors: {error_lines}")
    logger.info(f"Output saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Reformat inference output JSONL into the nested evaluation_results structure for reward calculation.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        'input_file',
        type=str,
        help="Input JSONL file with 'model_scores' field."
    )
    parser.add_argument(
        'output_file',
        type=str,
        help="Output JSONL file with nested 'evaluation_results'."
    )

    args = parser.parse_args()

    format_data_for_reward_calculation(args.input_file, args.output_file)

if __name__ == "__main__":
    main()
