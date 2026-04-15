import json
import re
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import os

def extract_key_from_text(text):
    """Extract a stable key from the instruction/input text for matching across datasets."""
    if not isinstance(text, str):
        return None

    # Normalize text by replacing the placeholder agent name
    agent_name_match = re.search(r"Imagine you are ([\w\s]+),", text)
    if agent_name_match:
        agent_name = agent_name_match.group(1)
        text = text.replace("{agent}", agent_name)

    scenario_match = re.search(r"Scenario:([\s\S]*)Participants:", text)
    scenario = scenario_match.group(1).strip() if scenario_match else ""

    conversation_match = re.search(r"Conversation Starts:([\s\S]*)You are at Turn", text)
    conversation = conversation_match.group(1).strip() if conversation_match else ""

    turn_match = re.search(r"You are at Turn #(\d+)", text)
    turn = f"Turn #{turn_match.group(1)}" if turn_match else ""

    participants_match = re.search(r"Participants:([\s\S]*)Sasha Ramirez's background:", text)
    participants = participants_match.group(1).strip() if participants_match else ""

    first_two_turns_match = re.search(r"Conversation Starts:([\s\S]*?Turn #2:)", text)
    first_two_turns = first_two_turns_match.group(1).strip() if first_two_turns_match else ""

    if not scenario or not turn:
        return None

    return f"{scenario}|{participants}|{first_two_turns}|{turn}"

def load_and_process_data(file_path, key_field):
    """Load a JSON file and build a dict keyed by extracted text key."""
    data_map = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        for item in data:
            text = item.get(key_field)
            key = extract_key_from_text(text)
            if key:
                data_map[key] = item.get("value")
    return data_map

def main():
    # File paths (update these to match your actual paths)
    official_file = 'path/to/official_rewards.json'
    rm_file = 'path/to/rm_dataset.json'
    output_dir = 'path/to/comparison_results'
    os.makedirs(output_dir, exist_ok=True)

    print("Loading and processing official dataset...")
    official_rewards = load_and_process_data(official_file, 'instruction')
    print(f"Loaded {len(official_rewards)} valid records from official data.")

    print("Loading and processing RM dataset...")
    rm_rewards = load_and_process_data(rm_file, 'input')
    print(f"Loaded {len(rm_rewards)} valid records from RM data.")

    # Find overlapping entries
    overlapping_keys = set(official_rewards.keys()).intersection(set(rm_rewards.keys()))

    print(f"\nFound {len(overlapping_keys)} overlapping records.")

    if not overlapping_keys:
        print("No overlapping records found. Cannot perform correlation analysis.")
        return

    paired_data = []
    for key in overlapping_keys:
        paired_data.append({
            'key': key,
            'official_reward': official_rewards[key],
            'rm_reward': rm_rewards[key]
        })

    df = pd.DataFrame(paired_data)

    # Normalize RM reward scale to [0, 10]
    df['rm_reward'] = (df['rm_reward'] + 10) / 2
    df['rm_reward'] = df['rm_reward'].clip(lower=0, upper=10)

    official_scores = df['official_reward']
    rm_scores = df['rm_reward']

    # Correlation
    pearson_corr, p_pearson = pearsonr(official_scores, rm_scores)
    spearman_corr, p_spearman = spearmanr(official_scores, rm_scores)

    summary = {
        "total_official_records": len(official_rewards),
        "total_rm_records": len(rm_rewards),
        "overlapping_records": len(df),
        "overlap_percentage_official": f"{len(df) / len(official_rewards) * 100:.2f}%" if official_rewards else "N/A",
        "overlap_percentage_rm": f"{len(df) / len(rm_rewards) * 100:.2f}%" if rm_rewards else "N/A",
        "correlation": {
            "pearson": {
                "coefficient": pearson_corr,
                "p_value": p_pearson
            },
            "spearman": {
                "coefficient": spearman_corr,
                "p_value": p_spearman
            }
        },
        "official_reward_stats": official_scores.describe().to_dict(),
        "rm_reward_stats": rm_scores.describe().to_dict()
    }

    # Grouped analysis by scenario and participants
    grouped_results = {}
    for group_key in ['Scenario', 'Participants']:
        grouped_results[group_key] = {}
        for group, group_df in df.groupby(df['key'].str.split('|').str[0 if group_key == 'Scenario' else 1]):
            if len(group_df) > 1:
                pearson_corr, _ = pearsonr(group_df['official_reward'], group_df['rm_reward'])
                spearman_corr, _ = spearmanr(group_df['official_reward'], group_df['rm_reward'])
                grouped_results[group_key][group] = {
                    'pearson': pearson_corr,
                    'spearman': spearman_corr,
                    'count': len(group_df)
                }

    summary['grouped_analysis'] = grouped_results

    print("\n--- Analysis Summary ---")
    print(json.dumps(summary, indent=4))

    summary_path = os.path.join(output_dir, 'summary.json')
    csv_path = os.path.join(output_dir, 'paired_rewards.csv')
    plot_path = os.path.join(output_dir, 'reward_scatter_plot.png')

    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"\nSummary saved to {summary_path}")

    df.to_csv(csv_path, index=False)
    print(f"Paired data saved to {csv_path}")

    # Scatter plot
    try:
        plt.figure(figsize=(10, 8))
        plt.scatter(df['official_reward'], df['rm_reward'], alpha=0.5)
        plt.title('Official vs. RM Reward Scores')
        plt.xlabel('Official Reward (0 to 10)')
        plt.ylabel('RM Reward (-10 to 10)')
        plt.grid(True)
        plt.savefig(plot_path)
        print(f"Scatter plot saved to {plot_path}")
    except Exception as e:
        print(f"\nCould not generate scatter plot. Error: {e}")
        print("Please ensure matplotlib is installed (`pip install matplotlib`)")

if __name__ == '__main__':
    main()
