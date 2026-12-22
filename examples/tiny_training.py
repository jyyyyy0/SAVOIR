"""Run the three trainers offline with a random one-layer Qwen2 on CPU."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main(tmp):
    os.environ.update(HF_HUB_OFFLINE="1", WANDB_MODE="disabled", ACCELERATE_USE_CPU="true",
                      CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    import torch

    torch.manual_seed(42)
    base = tmp / "model"
    vocab = ["[UNK]", "<|im_start|>", "<|im_end|>", "[PAD]", "speak", "action_type",
             "Rae", "Kit", "argument", "the", "studio", "at", "assistant", "user", "can", "I"]
    raw = Tokenizer(models.WordLevel({s: i for i, s in enumerate(vocab)}, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, model_input_names=["input_ids", "attention_mask"], unk_token="[UNK]", pad_token="[PAD]",
                                 eos_token="<|im_end|>", additional_special_tokens=["<|im_start|>"])
    tok.save_pretrained(base)
    config = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, bos_token_id=1,
                         eos_token_id=2, pad_token_id=3, max_position_embeddings=4096)
    Qwen2ForCausalLM(config).save_pretrained(base)
    data = tmp / "demo"
    subprocess.run([sys.executable, ROOT / "examples/offline_demo.py", "--out", data], check=True)
    common = ["--model_name", base, "--template_path", ROOT / "training/qwen2.5-7b.jinja"]

    def train(stage, *args):
        subprocess.run([sys.executable, ROOT / f"training/scripts/train_{stage}.py",
                        *common, *args], cwd=tmp, check=True)
        assert (tmp / stage / "adapter_model.safetensors").is_file()

    train("sft", "--use_lora", "--sft_data_path", data / "policy.json",
          "--train_batch_size", "3", "--num_epochs", "1", "--checkpoint_dir", tmp / "sft")
    train("rm", "--reward_data_path", data / "rm.json", "--train_batch_size", "7",
          "--num_epochs", "1", "--accumulation_steps", "1", "--checkpoint_dir", tmp / "rm")
    train("grpo", "--grpo_data_path", data / "policy.json", "--policy_adapter_path", tmp / "sft",
          "--reward_adapter_path", tmp / "rm", "--use_lora_train_grpo", "--num_generations", "2",
          "--per_device_train_batch_size", "2", "--per_device_eval_batch_size", "2",
          "--max_completion_length", "8", "--num_train_epochs", "1", "--output_dir", tmp / "grpo",
          "--sanitize_completion", "--strip_think")
    print("OK: SFT, RM and GRPO saved adapters. Synthetic smoke test only.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        main(Path(folder))
