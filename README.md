# SOTOPIA-RL Data Generation Pipeline

Data generation pipeline for utterance-level reward attribution in social dialogue, using KernelSHAP-based credit assignment. This repository contains the scripts used to produce training data for the reward model described in our ACL 2026 paper.

## Overview

The pipeline transforms raw multi-turn social dialogue episodes into per-utterance Shapley-value rewards. These rewards are then formatted into datasets suitable for training a reward model (RM) via supervised fine-tuning.

```
Raw Episodes
    │
    ▼
[Step 1] KernelSHAP History Reconstruction
    │     Intelligent subset sampling of dialogue histories
    ▼
[Step 2] Future Path Simulation
    │     LLM-based dialogue continuation for each subset
    ▼
[Step 3] Evaluation (external)
    │     Multi-dimensional scoring (7 social metrics)
    ▼
[Step 4] KernelSHAP Reward Calculation
    │     Shapley value attribution per utterance
    ▼
[Step 5] Dataset Construction & Formatting
    │     RM dataset building, SFT format conversion
    ▼
[Step 6] Train / Test Split
```

## Pipeline Scripts

All scripts are located in the `scripts/` directory, numbered by execution order.

### Core Pipeline

| Step | Script | Description |
|------|--------|-------------|
| 1 | `01_kernelshap_reconstruction.py` | Generates dialogue history subsets using KernelSHAP sampling. Reduces the exponential 2^N subset space to O(N) by prioritizing empty/full sets, single-feature subsets, and high-weight random samples. |
| 2 | `02_future_path_simulation.py` | Simulates future dialogue continuations using an LLM API. Supports parallel execution, checkpointing, and token cost tracking. Default: J=2 rollouts per subset, up to 20 turns each. |
| 3 | `03_calculate_reward.py` | Computes per-utterance Shapley values via KernelSHAP weighted linear regression. Groups by (episode, agent) and produces attribution scores across 7 evaluation dimensions. |
| 4 | `04_build_rm_dataset.py` | Constructs the reward model training dataset from Shapley values and original dialogues, with metric normalization. |
| 5a | `05_format_for_reward_calculation.py` | Converts inference outputs into the format expected by the reward calculation script. Retains three core dimensions: goal, relationship, and knowledge. |
| 5b | `06_trans_dev.py` | Converts datasets to SFT-compatible formats: plain text (prompt + JSON output) and ChatML (system/user/assistant messages). Normalizes scores to integers in [0, 10]. |
| 6 | `07_split_data.py` | Splits the final dataset into train/test partitions at a configurable ratio. |

### Utilities

| Script | Description |
|--------|-------------|
| `utils_remove_rewards.py` | Strips all reward, score, and evaluation fields from JSONL files. Used to remove labels before certain processing steps. |
| `utils_compare_rewards.py` | Computes correlation metrics between different reward calculation methods for analysis. |

## Evaluation Dimensions

Step 3 (external evaluation) scores each simulated dialogue along seven social dimensions defined by the SOTOPIA framework:

- `goal.score` — Goal achievement
- `relationship.score` — Rapport and relationship quality
- `believability.score` — Behavioral believability
- `knowledge.score` — Knowledge demonstration
- `secret.score` — Secret keeping
- `social_rules.score` — Social norm adherence
- `financial_and_material_benefits.score` — Material outcome

## Requirements

- Python 3.8+
- Access to an OpenAI-compatible LLM API (for Step 2)
- SOTOPIA evaluation service or equivalent (for Step 3)

## Usage

```bash
# Step 1: Reconstruct dialogue history subsets
python scripts/01_kernelshap_reconstruction.py --input episodes.jsonl --output recon.jsonl

# Step 2: Simulate future paths (requires LLM API credentials)
python scripts/02_future_path_simulation.py --input recon.jsonl --output future.jsonl

# Step 3: External evaluation (not included in this repo)
# → produces eval.jsonl with multi-dimensional scores

# Step 4: Calculate Shapley rewards
python scripts/03_calculate_reward.py --input eval.jsonl --output shap.jsonl

# Step 5: Build RM dataset and convert to SFT format
python scripts/04_build_rm_dataset.py --input shap.jsonl --output rm_dataset.json
python scripts/06_trans_dev.py --input rm_dataset.jsonl --output_prefix sft_data

# Step 6: Split
python scripts/07_split_data.py --input sft_data_chat.jsonl --train_ratio 0.9
```

> **Note:** Command-line arguments vary by script. Run each script with `--help` for full usage details.
