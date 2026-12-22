# SAVOIR

**Learning Social Savoir-Faire via Shapley-based Reward Attribution** · Findings of ACL 2026

This repository covers utterance-level attribution, supervised policy initialization, scalar reward modeling, GRPO and SOTOPIA evaluation. The only example dialogues are [two fictional studio bookings](examples/synthetic.jsonl). The research episodes, 7,500 paper annotations, trained adapters, Redis database and API credentials are excluded.

**Where does interaction happen?** The [annotation simulator](scripts/02_future_path_simulation.py) and [benchmark](evaluation/run.py) alternate between speakers. During [GRPO](training/sotopia_rl/grpo_trainer.py) the policy samples several new single replies to one fixed conversation prefix. A frozen RM scores each reply. The training loop never calls a dialogue partner.

## Start offline

Run from the repository root with Python 3.11. The first test needs no model, Redis server or API key. Use an empty output directory on each run.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python examples/offline_demo.py --out outputs/demo
```

The demo replaces the simulator response with a deterministic leave action and supplies additive fixture scores. It checks 16 coalitions, two rollouts per coalition, known goal contributions `[1, 2]`, four policy rows and eight RM rows. Inspect `outputs/demo/` in order.

| File | What to check |
| --- | --- |
| `subsets.jsonl`, `paths.jsonl` | Selected turns, partner replies, pre-action context, speaker ID, coalition key and kernel weight |
| `scored.jsonl`, `rewards.jsonl` | Per-path scores, per-utterance contributions and the sum of contributions versus full minus empty |
| `policy.json` | Selected demonstrations with the action encoded as a JSON string |
| `rm.json`, `rm_minmax10.json`, `rm_utility10.json` | Same training interface with three reward scales |

To check actual model updates on CPU, install the training stack and run the [tiny training example](examples/tiny_training.py). It initializes a random one-layer Qwen2 and a toy tokenizer, trains SFT and RM adapters, loads both into GRPO, samples replies and checks adapter saves. Temporary models are discarded. This checks the interfaces only.

```bash
.venv/bin/python -m pip install -r training/requirements.txt
.venv/bin/python examples/tiny_training.py
```

For an independent reproduction, keep your scored paths and RM inputs so you can compare each intermediate file. This release combines training and annotation code with new adapters between stages. Exact correspondence to the paper's training run has not been verified.

## Prepare demonstrations

[prepare_sft.py](training/scripts/prepare_sft.py) accepts either episode JSONL or a JSON array of existing demonstrations. For JSONL, use the field layout in [synthetic.jsonl](examples/synthetic.jsonl).

- Give every episode a unique `episode_id`, an `environment_id`, a scenario and an ordered two-person `agents_background` dictionary. The initial observations should contain lines like `Rae's goal: Reserve the studio at noon.`
- Each turn in `raw_messages` holds two environment observations followed by two agent actions. Each message is a triple of sender, recipient and text. Speakers alternate, starting with role 0. Use `said: "…"` for speech and `did nothing` for inactivity.
- For each role, `raw_rewards` contains `[overall, {"goal": 9, "overall_score": 8}]`. After optional `--tag` filtering, select the highest goal score per environment and role. Break ties by overall score, falling back to the first element, then keep the first tied episode.
- Each prompt uses the acting role's observation history and the action schema. Skip `none` actions. For existing demonstrations provide `input` or `instruction` and an `output` action. This array path bypasses role selection.

```bash
mkdir -p outputs/train
.venv/bin/python training/scripts/prepare_sft.py data/episodes.jsonl outputs/train/policy.json
```

Each trainer consumes a JSON **array**. A policy row has a string `input` and a string `output`, for example `{"input":"…","output":"{\"action_type\":\"speak\",\"argument\":\"At noon.\"}"}`. RM rows add a finite numeric `value`. The [chat template](training/qwen2.5-7b.jinja) renders the roles. [SFTDataset](training/sotopia_rl/data.py) masks prompt and padding labels with `-100`. RM examples must end in the tokenizer's EOS after truncation.

## Annotate dialogue paths

Use a separate evaluation environment for the bundled SOTOPIA runtime, which uses Pydantic v1.

```bash
python3.11 -m venv .venv-eval
.venv-eval/bin/python -m pip install -r evaluation/requirements.txt
```

For online simulation, configure `LLM_API_URL` with the full chat completions endpoint, `LLM_API_KEY` and `LLM_MODEL`. The judge defaults to `gpt-4o-2024-08-06` and reads `OPENAI_API_KEY`. These steps send dialogue content to the selected providers and may incur charges. Keep credentials in the environment. Use a new output directory for each configuration.

```bash
D=outputs/annotation
mkdir -p "$D"
.venv/bin/python scripts/01_kernelshap_reconstruction.py \
  --input-file data/episodes.jsonl --output-file "$D/subsets.jsonl" \
  --variant coalition --max-samples 100 --seed 42
.venv/bin/python scripts/02_future_path_simulation.py \
  "$D/subsets.jsonl" "$D/paths.jsonl" -j 2 --max-turns 20
.venv-eval/bin/python evaluation/score_paths.py "$D/paths.jsonl" "$D/scored.jsonl"
.venv/bin/python scripts/03_calculate_reward.py \
  "$D/scored.jsonl" "$D/rewards.jsonl" --include-utility
.venv/bin/python scripts/04_build_rm_dataset.py \
  --reward_jsonl "$D/rewards.jsonl" --reconstruction_jsonl "$D/subsets.jsonl" \
  --aggregation utility10 --output_json "$D/rm.json"
```

1. [Reconstruction](scripts/01_kernelshap_reconstruction.py) samples empty, full, singleton and leave-one-out subsets, then samples other sizes within a target budget. Deduplication and mandatory subsets affect the final count. The example uses a fixed budget. In `coalition` mode, `simulation_history` contains selected utterances and their immediate partner replies. The kernel for size s is `(n−1) / (C(n,s) · s · (n−s))`, with boundary weight `1e10`. The original `prefix` default reconstructs the history before the latest selected utterance, so different subsets can share the same prefix. It retains the earlier `C(n−1,s)` denominator. In both modes the RM uses the singleton's **pre-action** context.
2. [Simulation](scripts/02_future_path_simulation.py) alternates speakers using the configured endpoint until a leave action, failure or the turn limit. [score_paths.py](evaluation/score_paths.py) maps both participants' SOTOPIA scores back to their names. This new bridge uses the bundled evaluator without Redis and requires a fresh output file. For an existing judge, preserve `_simulation_info` and supply either nested `evaluation_results[agent][dimension]["score"]` or top-level `model_scores` with keys `goal.score`, `relationship.score` and `knowledge.score` for the target.
3. [Attribution](scripts/03_calculate_reward.py) averages repeated scores for each subset, subtracts the empty score and fits a weighted linear regression without intercept on binary membership vectors. Check the diagnostics and row counts. Empty and full scores are required. The script appends and skips completed episode and speaker pairs. Always start a fresh file after changing scoring settings.
4. [RM preparation](scripts/04_build_rm_dataset.py) joins contributions to singleton prompts. Choose the scale explicitly when comparing results.

| `--aggregation` | Reward construction |
| --- | --- |
| `utility10` | Implementation of the paper's weighting and range formula added for comparison. Step 03 with `--include-utility` computes 0.5 × goal + 0.3 × relationship + 0.2 × knowledge **before** regression. Step 04 maps the resulting contributions to [0, 10] within each episode and speaker. Constant groups map to zero. |
| `sum` (default) or `mean` | Aggregate the three per-dimension contributions, center across all retained rows and scale by `5 / (sample_std + 1e-9)`. Near-zero variance uses centering only. |
| `minmax10` | Apply global min-max scaling separately to each dimension across attributed positions. Constant dimensions map to zero. Average the available dimensions, round to four places, multiply by ten and round again. |

For global scaling, the statistics cover the full input file before the trainer's split. Keep held-out benchmark data separate. The older scripts 05–07 are optional conversion and splitting utilities. The trainers read the arrays above directly.

## Train and evaluate

- [Training commands, advantage normalization and KL](training/README.md)
- [SOTOPIA-All and SOTOPIA-Hard launch instructions](evaluation/README.md)
- [Upstream components and licenses](THIRD_PARTY.md)
