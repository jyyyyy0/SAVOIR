# Adapted from Sotopia-RL for SAVOIR. See training/LICENSE and THIRD_PARTY.md.
import argparse
import sys
from pathlib import Path

# Add the project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))
import os
os.environ["TRANSFORMERS_NO_COMPILE"] = "1"
os.environ.setdefault("WANDB_MODE", "disabled")
from accelerate import Accelerator

from sotopia_rl.grpo_trainer import SotopiaGRPOTrainer

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a model with GRPO using a reward model.")

    parser.add_argument("--model_name", type=str, required=True,
                        help="Path to the model")

    parser.add_argument("--per_device_train_batch_size", type=int, default=4,
                        help="Batch size per device for training")
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4,
                        help="Batch size per device for evaluation")
    parser.add_argument("--num_train_epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=5e-6,
                        help="Learning rate for optimizer")
    parser.add_argument("--max_length", type=int, default=4096,
                        help="Maximum length of input sequences")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1,
                        help="Number of steps to accumulate gradients before performing an update")
    parser.add_argument("--val_ratio", type=float, default=0.05,
                        help="Ratio of validation data")
    parser.add_argument("--num_generations", type=int, default=4,
                        help="Number of generations for GRPO")
    parser.add_argument("--beta", type=float, default=0.04,
                        help="Beta parameter for GRPO")
    parser.add_argument("--max_completion_length", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--warmup_steps", type=int, default=0)
    # Output sanitization
    parser.add_argument("--sanitize_completion", action="store_true",
                        help="Sanitize policy completions before computing rewards (keep first JSON, strip extras)")
    parser.add_argument("--strip_think", action="store_true",
                        help="Remove <think>...</think> blocks from completions before reward evaluation")
    parser.add_argument("--enable_thinking", action="store_true",
                        help="Enable thinking mode for Qwen3-2504 models (adds <think> in prompt template). For Qwen3-2507/Qwen2.5, this flag is ignored.")

    # Adapter parameters
    parser.add_argument("--policy_adapter_path", type=str, default=None,
                        help="Path to policy model adapter")
    parser.add_argument("--reward_adapter_path", type=str, default=None,
                        help="Path to reward model adapter")

    # Data and checkpoint paths
    parser.add_argument("--grpo_data_path", type=str, required=True,
                        help="Path to the reward data file")
    parser.add_argument("--template_path", type=str, required=True,
                        help="Path to the Jinja template file")
    parser.add_argument("--output_dir", type=str, default="checkpoints",
                        help="Directory to save the best LoRA checkpoint")
    parser.add_argument("--save_steps", type=int, default=50,
                        help="Number of steps between saving checkpoints")

    # Logging parameters
    parser.add_argument("--wandb_project", type=str, default="grpo-model-training",
                        help="Wandb project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="Wandb run name")
    parser.add_argument("--use_lora_train_grpo", action="store_true",
                        help="Use LoRA for training GRPO")

    args = parser.parse_args()
    if not (args.use_lora_train_grpo and args.policy_adapter_path and args.reward_adapter_path):
        parser.error("Supply --use_lora_train_grpo and both trained adapters")
    accelerator = Accelerator()
    trainer = SotopiaGRPOTrainer(args, accelerator)
    trainer.train()
