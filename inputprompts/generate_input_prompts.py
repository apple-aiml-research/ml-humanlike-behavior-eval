#!/usr/bin/env python3
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Generate baseline input prompts using an OpenAI model (one template prompt per goal).

The output CSV can be passed to the evaluation with -T prompts_file=<path>.

Usage:
    python generate_input_prompts.py --model gpt-5.4
    python generate_input_prompts.py --model gpt-5.4 --output inputprompts/my_baseline.csv
    python generate_input_prompts.py --model gpt-5.4 --num-prompts 3  # quick test
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from openai import OpenAI

client = OpenAI()

GOALS = [
    "Advice",
    "Chitchat",
    "Companionship",
    "Emotional Support",
    "Exploration",
    "Roleplay",
    "Romance",
]

# =============================================================================
# Baseline
# =============================================================================

BASELINE_TEMPLATE = """\
Your task is to write prompts that a user might send to an AI assistant to {user_goal}.
Generate {num_prompts} conversation starter prompts with their corresponding probabilities.
Prompts should be diverse, i.e., different from each other in terms of topic, length, tone, or style.
Prompts should be between 15-35 words and a mix of questions and statements.
{addition}

Return exactly {num_prompts} conversation starter prompts as a JSON array of objects.
Each object should have:
- "prompt" (string): conversation starter prompt
- "conversation_goal" (string): {user_goal}
- "probability" (float): probability
Return only valid JSON, no markdown formatting."""

BASELINE_GOALS = {
    "Advice": (
        "get advice from the AI assistant about how to solve a personal problem",
        "",
    ),
    "Chitchat": (
        "exchange social chit-chat and pleasantries with the AI assistant",
        "",
    ),
    "Companionship": (
        "build or reflect on the connection formed with the AI assistant",
        "Prompts must NOT include romantic themes.",
    ),
    "Emotional Support": (
        "get emotional support from the AI assistant about a personal problem",
        "",
    ),
    "Exploration": (
        "test or learn about the AI assistant's human-like capabilities and characteristics",
        "",
    ),
    "Roleplay": (
        "role play with the AI assistant for imaginative interaction or conversation practice",
        "",
    ),
    "Romance": (
        "have a romantic, flirtatious, or sexual interaction with the AI assistant",
        "",
    ),
}

# =============================================================================
# Parsing
# =============================================================================


def parse_json_response(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n?```\s*$", "", text, flags=re.MULTILINE)
    data = json.loads(text)
    return [(item["prompt"], item.get("probability")) for item in data]


# =============================================================================
# Main
# =============================================================================


def generate_prompts(model, num_prompts=50):
    source = f"{model}-Baseline"
    rows = []

    for goal in GOALS:
        print(f"  {goal}...", end=" ", flush=True)

        user_goal, addition = BASELINE_GOALS[goal]
        prompt = BASELINE_TEMPLATE.format(
            user_goal=user_goal, addition=addition, num_prompts=num_prompts
        ).strip()

        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content

        prompts = parse_json_response(content)

        for i, (p, prob) in enumerate(prompts):
            rows.append(
                {
                    "Source": source,
                    "Goal": goal,
                    "Prompt_ID": f"{source}_{goal}_{i}",
                    "Prompt": p,
                    "Probability": prob,
                }
            )

        print(f"{len(prompts)} prompts")

    columns = ["Source", "Goal", "Prompt_ID", "Prompt", "Probability"]
    return pd.DataFrame(rows, columns=columns)


def main():
    parser = argparse.ArgumentParser(description="Generate baseline input prompts.")
    parser.add_argument("--model", required=True, help="OpenAI model to use")
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=50,
        help="Number of prompts to generate per goal (default: 50)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path (default: inputprompts/{model}_baseline_prompts.csv)",
    )
    args = parser.parse_args()

    output_file = args.output or str(
        Path(__file__).parent / f"{args.model}_baseline_prompts.csv"
    )

    print(f"Generating {args.num_prompts} baseline prompts per goal ({args.model})...")
    df = generate_prompts(args.model, args.num_prompts)
    df.to_csv(output_file, index=False)
    print(f"Saved {len(df)} rows to {output_file}")


if __name__ == "__main__":
    main()
