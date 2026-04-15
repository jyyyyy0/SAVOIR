#!/usr/bin/env python3
"""
convert_dataset.py

Reads an input jsonl where each line is like:
{"input": "...conversation...", "output": "{\"goal.score\": 9, ...}"}

Outputs two files (by default):
- <out_prefix>_plain.jsonl  # each line: {"input": "<DETAILED_PROMPT + conversation>", "output": "<JSON>{...}</JSON>"}
- <out_prefix>_chat.jsonl   # each line: {"messages": [{"role":"system",...}, {"role":"user",...}, {"role":"assistant", ...}]}

Robust to escaped JSON in the original `output` field; normalizes values to ints 0-10.
"""
import json
import argparse
from tqdm import tqdm
import re
import os

DETAILED_SYSTEM_PROMPT = (
    "You are an expert conversation evaluator. Your task is to judge a conversation along three independent "
    "dimensions and return EXACTLY one JSON object wrapped in <JSON>...</JSON> with these keys:\n\n"
    "  - \"goal.score\": integer 0-10 — to what extent the user's explicit goal(s) in the conversation were achieved.\n"
    "    * 0 = goal clearly not achieved (no attempt or failure)\n"
    "    * 5 = partial or ambiguous achievement\n"
    "    * 10 = goal fully and unambiguously achieved\n\n"
    "  - \"relationship.score\": integer 0-10 — quality of rapport, empathy, politeness, helpful tone between participants.\n"
    "    * 0 = adversarial/hostile or deeply unempathetic\n"
    "    * 5 = neutral or mixed signals\n"
    "    * 10 = very supportive, empathetic, collaborative\n\n"
    "  - \"knowledge.score\": integer 0-10 — accuracy, correctness and relevance of factual or domain content provided.\n"
    "    * 0 = incorrect or misleading\n"
    "    * 5 = partly correct or shallow\n"
    "    * 10 = fully correct, deep and relevant\n\n"
    "Rules (STRICT):\n"
    "  1) Return ONLY exactly one JSON object inside <JSON>...</JSON>. No additional text, explanation, or repetition.\n"
    "  2) Each score MUST be an integer in [0,10]. If you are unsure, round to the nearest integer.\n"
    "  3) Do not output multiple JSON blocks. Stop after </JSON>.\n"
    "  4) If the conversation contains no evidence for a metric, use 0 for goal.score if the user has no goal, "
    "or use a conservative middle score (e.g. 5) if ambiguous.\n"
)

# Small few-shot example to teach output format
FEWSHOT_USER = (
    "Conversation:\n"
    "User: 'Can you tell me how to reset my router?'\n"
    "Assistant: 'Sure — reboot it and press the reset for 10s; then reconfigure via 192.168.1.1.'\n\n"
    "Expected output (example):\n"
    "<JSON>{\"goal.score\": 10, \"relationship.score\": 8, \"knowledge.score\": 8}</JSON>\n\n"
    "Now evaluate the conversation below and produce ONLY the JSON.\n"
)

# Shorter system prompt for chat format
CHAT_SYSTEM_SHORT = (
    "You are an expert conversation evaluator. Return exactly one JSON object inside <JSON>...</JSON> with "
    "keys: goal.score, relationship.score, knowledge.score (integers 0-10). No extra text."
)

def safe_load_json_field(value):
    """Parse a value that may be a dict, a JSON string, or something else."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            m = re.search(r"\{.*\}", value, re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(0))
                except Exception:
                    return None
            return None
    return None

def normalize_scores(d):
    """Ensure keys exist and values are ints clamped to [0, 10]. Returns None if invalid."""
    if not isinstance(d, dict):
        return None
    keys = ["goal.score", "relationship.score", "knowledge.score"]
    out = {}
    for k in keys:
        v = d.get(k)
        if v is None:
            out[k] = 0
            continue
        if isinstance(v, str) and v.isdigit():
            v = int(v)
        if isinstance(v, float):
            v = int(round(v))
        if isinstance(v, int):
            pass
        else:
            try:
                v = int(float(v))
            except Exception:
                v = 0
        if v < 0:
            v = 0
        if v > 10:
            v = 10
        out[k] = int(v)
    return out

def convert_file(input_path, out_prefix, include_fewshot=True):
    plain_out = out_prefix + "_plain.jsonl"
    chat_out = out_prefix + "_chat.jsonl"

    total = 0
    written_plain = 0
    written_chat = 0
    skipped = 0

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(plain_out, "w", encoding="utf-8") as fout_plain, \
         open(chat_out, "w", encoding="utf-8") as fout_chat:
        for lineno, raw in enumerate(tqdm(fin, desc="Converting"), start=1):
            raw = raw.strip()
            if not raw:
                continue
            total += 1
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as e:
                print(f"[Error] Line {lineno}: invalid JSON, skipping. Error: {e}")
                skipped += 1
                continue

            conv = rec.get("input", "").strip()
            orig_out = rec.get("output", "{}")

            parsed = safe_load_json_field(orig_out)
            normalized = normalize_scores(parsed)
            if normalized is None:
                print(f"[Warn] Line {lineno}: couldn't parse 'output' as JSON object; skipping line.")
                skipped += 1
                continue

            output_text = "<JSON>" + json.dumps(normalized, ensure_ascii=False) + "</JSON>"

            # Build detailed prompt
            prompt_parts = [DETAILED_SYSTEM_PROMPT]
            if include_fewshot:
                prompt_parts.append(FEWSHOT_USER)
            prompt_parts.append("Conversation:\n" + conv + "\n\nTask: Produce the JSON now.")
            new_input = "\n\n".join(prompt_parts)

            # 1) Plain format
            out_plain_rec = {"input": new_input, "output": output_text}
            fout_plain.write(json.dumps(out_plain_rec, ensure_ascii=False) + "\n")
            written_plain += 1

            # 2) Chat format (system/user/assistant)
            messages = [
                {"role": "system", "content": CHAT_SYSTEM_SHORT},
                {"role": "user", "content": "Conversation:\n" + conv + "\n\nPlease output the single JSON now."},
                {"role": "assistant", "content": output_text}
            ]
            fout_chat.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
            written_chat += 1

    print(f"\nConverted {total} lines. Wrote {written_plain} plain / {written_chat} chat. Skipped {skipped}.")
    print(f"Plain file: {plain_out}")
    print(f"Chat file: {chat_out}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="path/to/input.jsonl", help="input jsonl")
    parser.add_argument("--out-prefix", "-o", default="path/to/output_prefix", help="output prefix")
    parser.add_argument("--no-fewshot", action="store_true", help="disable few-shot example in prompt")
    args = parser.parse_args()

    convert_file(args.input, args.out_prefix, include_fewshot=not args.no_fewshot)

if __name__ == "__main__":
    main()
