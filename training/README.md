# Policy and reward training

Use Python 3.11 from the repository root. Follow the [data preparation guide](../README.md) to create the arrays. Use a Qwen2.5-Instruct checkpoint with a separate padding token and `<|im_end|>` as EOS. The examples below assume two BF16-capable GPUs. Choose a PyTorch build appropriate for your CUDA setup. W&B reporting is disabled by default.

These are runnable example settings for the included trainers. The paper reports different hyperparameters, including a GRPO learning rate of 5e-7, temperature 0.7 and KL coefficient 0.05. The commands below expose the fixed-prefix training implementation and should be treated as a starting point. For an offline CPU check use [tiny_training.py](../examples/tiny_training.py).

```bash
source .venv/bin/activate
python -m pip install -r training/requirements.txt
MODEL=Qwen/Qwen2.5-7B-Instruct
TEMPLATE=training/qwen2.5-7b.jinja
POLICY=outputs/train/policy.json
REWARDS=outputs/annotation/rm.json
```

## 1. Supervised cold start

[The SFT trainer](sotopia_rl/sft_trainer.py) loads a causal LM and applies LoRA. The loss covers the assistant response. Increase the length limit if a prompt leaves no supervised tokens.

```bash
accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 \
  training/scripts/train_sft.py --model_name "$MODEL" --template_path "$TEMPLATE" \
  --sft_data_path "$POLICY" --use_lora --target_modules q_proj,v_proj \
  --learning_rate 1e-5 --train_batch_size 2 --val_batch_size 2 --accumulation_steps 4 \
  --num_epochs 5 --max_length 2096 --evaluation_steps 50 --checkpoint_dir outputs/sft
```

## 2. Scalar reward model

[The RM trainer](sotopia_rl/rm_trainer.py) loads `AutoModelForSequenceClassification(num_labels=1)` from the base checkpoint. Qwen2 uses its built-in linear `score` head on the last non-padding token. The LoRA checkpoint includes this head. Training takes `logits.squeeze(-1)` and computes `MSELoss(prediction.float(), value.float())` with one target per example. The head has no output clamp. Choose the reward construction in step 04 before training.

```bash
accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 \
  training/scripts/train_rm.py --model_name "$MODEL" --template_path "$TEMPLATE" \
  --reward_data_path "$REWARDS" --target_modules q_proj,v_proj \
  --learning_rate 1e-5 --train_batch_size 2 --val_batch_size 2 --accumulation_steps 8 \
  --num_epochs 5 --max_length 4096 --evaluation_steps 50 --checkpoint_dir outputs/rm
```

Both trainers use a seeded 95/5 random row split (seed 42). Rows from one dialogue may appear on both sides. For an independent holdout, set aside whole episodes before building training files.

## 3. Fixed-prefix GRPO

```bash
accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 \
  training/scripts/train_grpo.py --model_name "$MODEL" --template_path "$TEMPLATE" \
  --policy_adapter_path outputs/sft --reward_adapter_path outputs/rm \
  --grpo_data_path "$POLICY" --use_lora_train_grpo --sanitize_completion --strip_think \
  --per_device_train_batch_size 8 --per_device_eval_batch_size 8 \
  --gradient_accumulation_steps 8 --num_generations 16 --num_train_epochs 3 \
  --temperature 1.0 --learning_rate 5e-6 --beta 0.04 --output_dir outputs/grpo
```

- [GRPODataset](sotopia_rl/data.py) renders the fixed user context with a generation prompt. The stored action is carried as metadata. TRL samples fresh completions from the trainable SFT adapter. There is no environment step or partner policy in this loop. The example uses 16 candidates per prompt. Keep the global generation batch divisible by this number.
- [The reward callback](sotopia_rl/grpo_trainer.py) optionally strips thinking spans and extracts the first flat JSON object if present. It scores prompt + cleaned completion + EOS with the frozen RM, returning `logits[:, 0]`. The scorer truncates at 4096 tokens. Leave space for the completion and EOS. The policy loss uses the tokens that were actually sampled.
- [TRL 0.23.0 group scaling](https://github.com/huggingface/trl/blob/v0.23.0/trl/trainer/grpo_trainer.py#L1444-L1464) computes `A = (r − mean_group) / (std_group + 1e-4)` using the sample standard deviation. A constant group has zero advantage.
- With this [PEFT reference path](https://github.com/huggingface/trl/blob/v0.23.0/trl/trainer/grpo_trainer.py#L1396-L1415), TRL disables the adapter to obtain the base policy's reference log probabilities. For `d = log π_ref − log π`, the [per-token penalty](https://github.com/huggingface/trl/blob/v0.23.0/trl/trainer/grpo_trainer.py#L1651-L1712) is `beta × (exp(d) − d − 1)`. The coefficient is fixed. Zero disables KL. The configuration uses one iteration per sampled batch, group scaling and DAPO loss normalized over active completion tokens.

Use a separate output directory for each run. Supply the same base model when loading both adapters. For evaluation, serve the policy with its adapter through an OpenAI-compatible chat endpoint.
