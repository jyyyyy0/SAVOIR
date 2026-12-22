# Upstream components

- [Sotopia-RL](https://github.com/sotopia-lab/sotopia-rl) provides the training code and prompt preparation adapted under [Apache 2.0](training/LICENSE). Changes include standalone data preparation, configurable paths, validation, LoRA checkpoint handling and explicit GRPO configuration.
- [SOTOPIA](https://github.com/sotopia-lab/sotopia) provides the evaluation runtime and experiment driver adapted from 0.1.0-rc.5 under the [MIT license](evaluation/LICENSE). This subset includes support for custom chat endpoints, evaluation configuration checks, bounded retries and tag-based summaries.
- [Gin utilities](evaluation/sotopia_conf/gin_utils.py) retain the T5X authors' copyright notice and [Apache 2.0 license](training/LICENSE).
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) supplies the chat format used in [the Jinja template](training/qwen2.5-7b.jinja). Model weights must be obtained separately.
- The training environment pins [TRL 0.23.0](https://github.com/huggingface/trl/tree/v0.23.0) for generation, group scaling, KL regularization and the policy optimization objective.
