#!/usr/bin/env python3
"""
Future Path Simulator - v3 (Advanced Prompting)

Reads reconstructed subset histories (from step 01), calls an LLM to simulate
future dialogue paths, and outputs structured SOTOPIA-EVAL-compatible JSONL.
"""

import json
import argparse
import logging
import os
import time
import requests
from typing import List, Dict, Any, Optional

# --- LLM API config (use env vars, do not hardcode credentials) ---
LLM_API_URL = os.environ.get("LLM_API_URL", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "deepseek-v3.1")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def build_system_prompt(agent_name: str, agent_background: str, social_goal: str, scenario: str) -> str:
    """Build an optimized system prompt to minimize role confusion and improve dialogue quality."""
    return (
        f"You are a world-class method actor. Your current and ONLY role is {agent_name}. You must embody this character completely. DO NOT break character for any reason.\n\n"
        f"--- YOUR CHARACTER PROFILE ---\n"
        f"**Name:** {agent_name}\n"
        f"**Background:** {agent_background}\n"
        f"**Your Secret Goal:** {social_goal} (This is your primary motivation. All your actions should be to advance this goal.)\n"
        f"**Scenario:** {scenario}\n\n"
        f"--- YOUR TASK ---\n"
        f"1.  Analyze the conversation history provided.\n"
        f"2.  Think from the perspective of {agent_name}. **Anticipate how the other person might react to your words.** This will help you choose the best strategy.\n"
        f"3.  Generate the **next single line of dialogue** for {agent_name}. Your response must be natural, in-character, and strategically serve your secret goal.\n\n"
        f"--- CRITICAL OUTPUT RULES ---\n"
        f"1.  **OUTPUT DIALOGUE ONLY:** Your response MUST be ONLY the words your character says. NOTHING ELSE.\n"
        f"    - **CORRECT:** `I need some time to think about that.`\n"
        f"    - **WRONG:** `{agent_name} said: \"I need some time to think about that.\"`\n"
        f"    - **WRONG:** `(thinking) I should probably refuse... Okay, I'll say: I need some time to think about that.`\n"
        f"2.  **DO NOT OUTPUT DIALOGUE FOR OTHERS:** While you should anticipate the other person's reactions in your 'mind', your final output must **only** be {agent_name}'s dialogue. Do not write what the other person says or will say.\n"
        f"3.  **TO LEAVE THE CONVERSATION:** If you decide to leave (because you achieved your goal, are frustrated, or for any other in-character reason), your entire response MUST be the single word: `[leave]`\n"
    )

def call_llm_api(messages: List[Dict[str, str]], log_prefix: str = "") -> str:
    """Call a chat-based LLM API with retry logic."""
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "max_tokens": 150,
        "temperature": 1.3,
        "top_p": 1.0,
    }
    proxies = {}  # disable proxy

    MAX_RETRIES = 3
    for attempt in range(MAX_RETRIES):
        try:
            logger.info(f"{log_prefix} Calling LLM API (Attempt {attempt + 1}/{MAX_RETRIES})...")
            response = requests.post(LLM_API_URL, json=payload, headers=headers, proxies=proxies, timeout=60)
            response.raise_for_status()
            result = response.json()

            if not result.get("choices") or not result["choices"][0].get("message"):
                logger.warning(f"{log_prefix} LLM response is missing 'choices' or 'message'. Response: {response.text}")
                time.sleep(2 * (attempt + 1))
                continue

            content = result["choices"][0]["message"]["content"].strip()

            if not content:
                logger.warning(f"{log_prefix} LLM returned an empty response. Retrying...")
                logger.info(f"{log_prefix} Prompt that led to empty response:\n{json.dumps(messages, indent=2, ensure_ascii=False)}")
                time.sleep(2 * (attempt + 1))
                continue

            return content

        except requests.exceptions.RequestException as e:
            logger.error(f"{log_prefix} LLM API call failed on attempt {attempt + 1}: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(5)
            else:
                return "[LLM-API-ERROR]"
        except (KeyError, IndexError, json.JSONDecodeError) as e:
            logger.error(f"{log_prefix} Failed to parse LLM response on attempt {attempt + 1}: {e}. Response: {response.text}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2)
            else:
                return "[LLM-RESPONSE-PARSE-ERROR]"

    logger.error(f"{log_prefix} LLM API call failed after {MAX_RETRIES} attempts.")
    return "[LLM-EMPTY-RESPONSE-AFTER-RETRIES]"


def run_single_rollout(
    initial_history: str,
    agent_names: List[str],
    agents_background: Dict[str, str],
    social_goals: Dict[str, str],
    scenario: str,
    max_turns: int,
    episode_id: str,
    simulation_run_index: int,
    target_agent_name: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run one full future-path simulation.
    Dynamically builds the message list so the current speaker is always 'assistant'.

    Args:
        target_agent_name: the target agent for contribution calculation
    """
    # Parse initial history into a structured list
    internal_dialogue_history = []
    if initial_history.strip():
        for turn_idx, turn in enumerate(initial_history.strip().split('\n')):
            if ":" in turn:
                speaker, content_raw = turn.split(":", 1)
                speaker = speaker.strip()
                content_clean = content_raw.strip()
                if content_clean.startswith('said: '):
                    content_clean = content_clean[len('said: '):].strip()
                if content_clean.startswith('"') and content_clean.endswith('"'):
                    content_clean = content_clean[1:-1]

                internal_dialogue_history.append({
                    "speaker": speaker,
                    "content": content_clean,
                    "original_turn_index": turn_idx,
                    "is_target_agent": speaker == target_agent_name
                })

    # Determine next speaker (alternating turns)
    if not internal_dialogue_history:
        next_speaker_name = agent_names[0]
    else:
        last_speaker_name = internal_dialogue_history[-1]["speaker"]
        next_speaker_name = agent_names[0] if last_speaker_name == agent_names[1] else agent_names[1]

    # Simulation loop
    simulated_turns = []
    termination_reason = "Max Turns Reached"

    for turn_num in range(max_turns):
        log_prefix = f"[Epi: {episode_id} | Sim: {simulation_run_index} | Turn: {turn_num+1} | Agent: {next_speaker_name}]"

        system_prompt = build_system_prompt(
            agent_name=next_speaker_name,
            agent_background=agents_background.get(next_speaker_name, "No background provided."),
            social_goal=social_goals.get(next_speaker_name, "No goal provided."),
            scenario=scenario
        )

        # Build API messages: current speaker = assistant, other = user
        messages_for_api = [{"role": "system", "content": system_prompt}]
        for turn in internal_dialogue_history:
            role = "assistant" if turn["speaker"] == next_speaker_name else "user"
            messages_for_api.append({"role": role, "content": turn["content"]})

        response_text = call_llm_api(messages_for_api, log_prefix=log_prefix)

        if "[LLM-" in response_text:
            termination_reason = response_text.strip("[]")
            break

        if response_text.strip() == "[leave]":
            termination_reason = f"Agent Left: {next_speaker_name}"
            simulated_turns.append({
                "agent_name": next_speaker_name,
                "message": "left the conversation",
                "is_target_agent": next_speaker_name == target_agent_name,
                "turn_index": len(internal_dialogue_history) + len(simulated_turns)
            })
            break

        # Update internal history
        internal_dialogue_history.append({
            "speaker": next_speaker_name,
            "content": response_text,
            "original_turn_index": len(internal_dialogue_history),
            "is_target_agent": next_speaker_name == target_agent_name
        })
        simulated_turns.append({
            "agent_name": next_speaker_name,
            "message": f"said: {response_text}",
            "is_target_agent": next_speaker_name == target_agent_name,
            "turn_index": len(internal_dialogue_history) - 1
        })

        # Alternate speaker
        next_speaker_name = agent_names[0] if next_speaker_name == agent_names[1] else agent_names[1]

    return {
        "simulated_turns": simulated_turns,
        "termination_reason": termination_reason,
        "full_dialogue_history": internal_dialogue_history,
    }




def process_reconstructed_histories(input_file: str, output_file: str, num_simulations: int, max_turns: int):
    """Run J simulations for each reconstructed history and write structured results."""
    try:
        with open(input_file, 'r', encoding='utf-8') as infile, \
             open(output_file, 'w', encoding='utf-8') as outfile:

            for line_num, line in enumerate(infile, 1):
                if not line.strip(): continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning(f"Skipping malformed JSON on line {line_num}")
                    continue

                initial_history = data.get('simulation_history', data.get('reconstructed_history', ''))
                agent_names = data.get('agent_names', [])
                if not agent_names:
                    logger.warning(f"Skipping line {line_num} due to missing 'agent_names'.")
                    continue

                logger.info(f"Simulating for episode {data.get('episode_id', 'N/A')}, subset '{data.get('subset_key', 'N/A')}' ({num_simulations} runs)...")

                for i in range(num_simulations):
                    logger.info(f"  -> Running simulation {i+1}/{num_simulations}")

                    rollout_output = run_single_rollout(
                        initial_history=initial_history,
                        agent_names=agent_names,
                        agents_background=data.get('agents_background', {}),
                        social_goals=data.get('social_goals', {}),
                        scenario=data.get('scenario', ''),
                        max_turns=max_turns,
                        episode_id=data.get('episode_id', 'N/A'),
                        simulation_run_index=i + 1,
                        target_agent_name=data.get('target_agent_id', '')
                    )

                    # Build initial raw_messages from history
                    initial_raw_messages = []
                    for turn in initial_history.strip().split('\n'):
                        if ":" in turn:
                            speaker, content = turn.split(":", 1)
                            initial_raw_messages.append([{"agent_name": speaker.strip(), "message": content.strip()}])

                    # Combine initial + simulated messages
                    final_raw_messages = initial_raw_messages + [[turn] for turn in rollout_output['simulated_turns']]

                    result = {
                        "scenario": data.get('scenario', ''),
                        "agent_ids": agent_names,
                        "social_goals": data.get('social_goals', {}),
                        "agents": {name: {"personality": data.get('agents_background', {}).get(name, ""), "model_name": LLM_MODEL} for name in agent_names},
                        "raw_messages": final_raw_messages,
                        "_simulation_info": {
                            "episode_id": data.get('episode_id', 'N/A'),
                            "variant": data.get("variant", "prefix"),
                            "subset_key": data.get('subset_key', 'N/A'),
                            "target_agent_name": data.get('target_agent_id') or data.get('target_agent_name'),
                            "target_agent_id": data.get('target_agent_id') or data.get('target_agent_name'),
                            "total_target_messages": data.get('total_target_messages'),
                            "sampling_weight": data.get('sampling_weight'),
                            "simulation_run_index": i + 1,
                            "termination_reason": rollout_output['termination_reason'],
                        }
                    }

                    outfile.write(json.dumps(result, ensure_ascii=False) + '\n')

                outfile.flush()

    except OSError:
        logger.exception("Could not read or write simulation files")
        raise


def main():
    parser = argparse.ArgumentParser(description="Future Path Simulator with advanced prompting.", formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('input_file', help='Input JSONL file from history_reconstruction script.')
    parser.add_argument('output_file', help='Output JSONL file with structured, simulated dialogue paths.')
    parser.add_argument('-j', '--num-simulations', type=int, default=2, help='Number of simulations (J) to run for each history.')
    parser.add_argument('--max-turns', type=int, default=20, help='Maximum number of turns to simulate for each rollout.')

    args = parser.parse_args()

    if not LLM_API_URL or not LLM_API_KEY:
        parser.error("Set LLM_API_URL and LLM_API_KEY before running online simulations.")
    logger.info("Starting simulations with %s", LLM_MODEL)
    logger.info(f"Reading from: {args.input_file}, Writing to: {args.output_file}")

    process_reconstructed_histories(args.input_file, args.output_file, args.num_simulations, args.max_turns)

    logger.info(f"Simulation complete. Results saved to {args.output_file}")

if __name__ == "__main__":
    main()
