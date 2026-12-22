# Adapted from Sotopia-RL for SAVOIR. See training/LICENSE and THIRD_PARTY.md.
import os

import torch
import wandb
from accelerate import Accelerator
from jinja2 import Environment, FileSystemLoader
from peft import PeftModelForCausalLM, PeftModelForSequenceClassification
from torch.utils.data import random_split
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from trl import GRPOConfig, GRPOTrainer, get_kbit_device_map

from sotopia_rl.data import GRPODataset

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


class SotopiaGRPOTrainer:
    def __init__(self, args, accelerator: Accelerator):
        self.args = args
        self.accelerator = accelerator

        if accelerator.is_main_process and os.getenv("WANDB_MODE", "disabled") != "disabled":
            self._init_wandb()
        self._setup_tokenizer()
        self._setup_dataset()
        self._setup_policy_models()
        self._setup_classification_models()

        self._setup_grpo_trainer()

    def _init_wandb(self):
        wandb.init(
            project=self.args.wandb_project,
            name=self.args.wandb_run_name,
            config={
                k: v
                for k, v in vars(self.args).items()
                if isinstance(v, (int, float, str))
            },
        )

    def _setup_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.args.model_name, padding_side="left"
        )
        # Avoid resizing embeddings on quantized models: use EOS as PAD if PAD is missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.pad_token)

    def _setup_dataset(self):
        env = Environment(
            loader=FileSystemLoader("/".join(self.args.template_path.split("/")[:-1]))
        )
        template = env.get_template(self.args.template_path.split("/")[-1])
        dataset = GRPODataset(
            data_path=self.args.grpo_data_path,
            tokenizer=self.tokenizer,
            template=template,
            max_length=self.args.max_length,
            enable_thinking=getattr(self.args, 'enable_thinking', False),
        )

        if len(dataset) < 3:
            raise ValueError("GRPO needs at least three rows for the internal split.")
        generator = torch.Generator().manual_seed(42)
        val_ratio = getattr(self.args, "val_ratio", 0.05)
        train_size = min(int(len(dataset) * (1 - val_ratio)), len(dataset) - 2)
        val_size = len(dataset) - train_size
        self.train_dataset, self.val_dataset = random_split(
            dataset, [train_size, val_size], generator=generator
        )
        print(
            f"Dataset split: {len(self.train_dataset)} train, {len(self.val_dataset)} validation"
        )

    def _setup_policy_models(self):
        base = AutoModelForCausalLM.from_pretrained(
            self.args.model_name, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32, device_map=get_kbit_device_map()
        )
        self.policy = PeftModelForCausalLM.from_pretrained(
            base, self.args.policy_adapter_path, is_trainable=True
        )
        self.policy.config.pad_token_id = self.tokenizer.pad_token_id

    def _setup_classification_models(self):
        base = AutoModelForSequenceClassification.from_pretrained(
            self.args.model_name, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32, num_labels=1,
            device_map=get_kbit_device_map()
        )
        self.reward_model = PeftModelForSequenceClassification.from_pretrained(
            base, self.args.reward_adapter_path, is_trainable=False
        ).to(self.accelerator.device)
        self.reward_model.requires_grad_(False)
        self.reward_model.eval()
        self.reward_model.config.pad_token_id = self.tokenizer.pad_token_id

        def wrapped_reward(
            prompts: list[str], completions: list[str], **kwargs
        ) -> list[float]:
            eos = self.tokenizer.eos_token
            completions = [c + eos for c in completions]

            texts = [p + c for p, c in zip(prompts, completions)]

            inputs = self.tokenizer(
                text=texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=4096,
            ).to(self.accelerator.device)

            with torch.inference_mode():
                logits = self.reward_model(**inputs).logits[:, 0]
            return logits.cpu().tolist()

        self.wrapped_reward = wrapped_reward

    def _setup_grpo_trainer(self):
        num_processes = self.accelerator.num_processes
        global_batch_size = (
            self.args.per_device_train_batch_size
            * num_processes
            * self.args.gradient_accumulation_steps
        )

        print(
            f"Using num_generations = {self.args.num_generations} (global_batch_size = {global_batch_size})"
        )

        training_args = GRPOConfig(
            disable_dropout=True,
            max_prompt_length=self.args.max_length,
            max_completion_length=self.args.max_completion_length,
            temperature=self.args.temperature,
            warmup_steps=self.args.warmup_steps,
            scale_rewards="group",
            loss_type="dapo",
            num_iterations=1,
            logging_steps=1,
            report_to="none" if os.getenv("WANDB_MODE", "disabled") == "disabled" else "wandb",
            per_device_train_batch_size=self.args.per_device_train_batch_size,
            per_device_eval_batch_size=self.args.per_device_eval_batch_size,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            num_train_epochs=self.args.num_train_epochs,
            learning_rate=self.args.learning_rate,
            output_dir=self.args.output_dir,
            save_steps=self.args.save_steps,
            num_generations=self.args.num_generations,
            log_completions=False,
            wandb_log_unique_prompts=True,
            beta=self.args.beta,
            bf16=torch.cuda.is_available(),
            fp16=False,
            ddp_find_unused_parameters=False,
        )

        self.grpo_trainer = GRPOTrainer(
            args=training_args,
            model=self.policy,
            reward_funcs=self._wrapped_reward_sanitized,
            processing_class=self.tokenizer,
            reward_processing_classes=self.tokenizer,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
        )
        print("GRPOtrainer setup complete")

    def train(self):
        stats = self.grpo_trainer.train()
        self.grpo_trainer.save_model(self.args.output_dir)
        return stats

    # --- Sanitization helpers ---
    def _strip_think(self, text: str) -> str:
        if not getattr(self.args, 'strip_think', False):
            return text
        import re
        return re.sub(r"<think>[\s\S]*?</think>", "", text)

    def _keep_first_json(self, text: str) -> str:
        if not getattr(self.args, 'sanitize_completion', False):
            return text
        import re
        # Match JSON objects; keep the first, drop any trailing content
        matches = list(re.finditer(r"\{[^{}]*\}", text))
        if matches:
            first = matches[0]
            return text[first.start(): first.end()]
        return text

    def _sanitize_completion(self, c: str) -> str:
        c = self._strip_think(c)
        c = self._keep_first_json(c)
        return c

    def _wrapped_reward_sanitized(self, prompts: list[str], completions: list[str], **kwargs) -> list[float]:
        # Apply sanitization before passing to reward model
        sanitized = [self._sanitize_completion(c) for c in completions]
        return self.wrapped_reward(prompts, sanitized, **kwargs)
