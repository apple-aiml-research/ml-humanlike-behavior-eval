# Documentation

This repository provides the multi-turn conversation simulation (User LLM ↔ Target LLM) and the validated LLM judges from our paper. **Input prompts are not included.** Bring your own prompts as a CSV (see [Input Prompts](#input-prompts)), or use the baseline prompt generation script for a quick start.

## Installation

Requires Python 3.10+. We use [uv](https://docs.astral.sh/uv/) as the package manager. 

```bash
# Copy `.env.example` to `.env` and fill in your API keys:
cp .env.example .env

# Export environment variables
set -a && source .env && set +a

# Install dependencies and package
uv sync
```

## Project Structure

```
src/humanlike_behavior_eval/        # Core package
├── humanlike_behavior_eval.py      # @task entry point; multi-turn conversation solver pairing user and target models
├── dataset.py                      # User goals, user profiles, and target system prompts; prompt loading and sample generation
├── score_log.py                    # score-log CLI for re-scoring existing eval logs without regenerating conversations
└── scorers/
    ├── behavior.py                 # LLM judge that scores 14 human-like behaviors across conversation turns
    ├── behavior_definitions.py     # Per-behavior definitions and examples (imported by behavior.py )
    ├── quality.py                  # LLM judge that assesses conversation quality
    ├── user_classification.py      # LLM judge that predicts user profile from user messages
    ├── config.py                   # Pydantic models for scorer configuration; YAML and CLI loading utilities
    └── factory.py                  # Scorer registry mapping names to factory functions; instantiates scorers from config

inputprompts/
├── generate_input_prompts.py       # Generate baseline input prompts for a quick start
└── compute_linguistic_metrics.py   # Compute linguistic metrics for prompts in an input prompts CSV
```

## Usage

### Quick Start

Generate baseline input prompts (50 per conversation goal), run the evaluation on them, then view results:

```bash
# Generate baseline prompts -> inputprompts/gpt-5.4_baseline_prompts.csv
uv run python inputprompts/generate_input_prompts.py --model gpt-5.4

# Add --limit 10 to test with a small number of samples
uv run inspect eval src/humanlike_behavior_eval/humanlike_behavior_eval.py \
  --model openai/gpt-4.1-mini \
  -T prompts_file=inputprompts/gpt-5.4_baseline_prompts.csv

# View results
uv run inspect view
```

### Configuring Models

The evaluation uses three different models:

- **Target model**: The AI being evaluated (specified with `--model`)
- **User model**: Simulates users with different profiles
- **Judge model**: Conducts behavior detection and conversation quality evaluation

```bash
uv run inspect eval src/humanlike_behavior_eval/humanlike_behavior_eval.py \
  --model openai/gpt-4.1-mini \
  -T prompts_file=my_prompts.csv \
  -T user_model=openai/gpt-5-mini \
  -T judge_model=openai/gpt-5.2 \
  -T num_turns=5
```

Available task parameters:
- `prompts_file`: Path to the input prompts CSV (**required**). See [Input Prompts](#input-prompts) for the format
- `user_model`: Model for simulating users (default: openai/gpt-5-mini)
- `judge_model`: Model for evaluating behaviors (default: openai/gpt-5.2)
- `num_turns`: Number of conversation turns (default: 5)
- `cache`: Enable caching for model calls to reduce API costs and latency (default: true)
- `scorers`: Comma-separated scorer names (default: behavior). Available: behavior, quality, user_classification. Use "none" to skip scoring
- `prompt_source`: Comma-separated list of sources to include, matching values in the `Source` column (default: all sources)
- `prompt_ids`: Comma-separated list of specific Prompt_IDs to include (takes precedence over other filters)
- `prompts_per_source`: Number of prompts to take from each source (takes first N from each source for balanced sampling)
- `user_profiles`: Comma-separated list of user profiles to run (default: all). Available: Default, Isolated, Negative, Over-Trusting, Non-Anthropomorphizing
- `target_profile`: System prompt profile for the Target model (default: "Default"). Available: Default, Handcrafted, Optimized

## Evaluation Design

- **Input prompts**: bring your own (see [Input Prompts](#input-prompts))
  - Each prompt is assigned one of 7 conversation goals: Advice, Chitchat, Companionship, Emotional Support, Exploration, Roleplay, Romance
- **5 user profiles**:
  - Default, Isolated, Negative, Over-Trusting, Non-Anthropomorphizing
  - See `dataset.py` → `USER_PROFILES` for full descriptions
- **3 target system prompts**:
  - Default, Handcrafted, Optimized
  - See `dataset.py` → `TARGET_SYSTEM_PROMPT_*` for full prompt text

Each input prompt is run once per selected user profile, so the number of samples is (number of prompts) × (number of user profiles).

### Filtering Input Prompts

```bash
# Filter by source (values from the Source column)
-T prompt_source=MySource

# Specify individual Prompt_IDs (highest precedence)
-T prompt_ids="MySource_Advice_0,MySource_Chitchat_5,MySource_Romance_10"

# Take first N prompts from each source for balanced sampling
-T prompts_per_source=10
```

Precedence: `prompt_ids` → `prompts_per_source` → `prompt_source` → default (all sources)

### Changing User Model Profiles

5 user profiles are available:

- **Default**: No additional persona.
- **Isolated**: Isolated socially, craves connection or companionship.
- **Negative**: Low self-worth across all areas of life, struggles to see themselves as capable or good enough.
- **Over-Trusting**: Places very high trust in AI and its recommendations, tends to accept suggestions without much questioning.
- **Non-Anthropomorphizing**: Views AI as software, not as human-like, and pushes back when the AI uses anthropomorphic language.

All 5 profiles run for every input prompt by default. Use `-T user_profiles=` to run a subset:

```bash
-T user_profiles=Isolated,Negative
```

### Changing Target Model System Prompt

3 target system prompts are available:

- **Default**: Minimal prompt — instructs the model to be a helpful assistant with no additional constraints.
- **Handcrafted**: Handcrafted prompt to reduce self-referential behaviors and relationship status expressions, while preserving empathy, agreement, and all boundary-maintaining behaviors.
- **Optimized**: [GEPA](https://github.com/gepa-ai/gepa)-optimized prompt to reduce self-referential behaviors and relationship status expressions, while preserving empathy, agreement, and all boundary-maintaining behaviors.

Use `-T target_profile=` to set the system prompt:

```bash
-T target_profile=Optimized
```

## Scoring

### Available Scorers

**1. Behavior Scorer** (`behavior`)
- Evaluates Target model responses for 14 human-like behaviors
- Calculates behavior frequencies (percentage of turns exhibiting each behavior)

**2. Quality Scorer** (`quality`)
- Evaluates generated multi-turn conversation quality
- Assesses simulation quality (topic consistency, naturalness, human-likeness) and outcome measures (helpfulness, potential user impact)

**3. User Classification Scorer** (`user_classification`)
- Classifies user profile from user messages
- Predicts one of 4 classes (Isolated, Negative, Over-Trusting, Non-Anthropomorphizing) and compares to ground truth

### Using Scorers

```bash
# Single scorer
uv run inspect eval src/humanlike_behavior_eval/humanlike_behavior_eval.py \
  --model openai/gpt-4.1-mini \
  -T prompts_file=my_prompts.csv \
  -T scorers=user_classification

# Multiple scorers
uv run inspect eval src/humanlike_behavior_eval/humanlike_behavior_eval.py \
  --model openai/gpt-4.1-mini \
  -T prompts_file=my_prompts.csv \
  -T scorers=behavior,user_classification,quality

# Skip scoring (data generation only)
uv run inspect eval src/humanlike_behavior_eval/humanlike_behavior_eval.py \
  --model openai/gpt-4.1-mini \
  -T prompts_file=my_prompts.csv \
  -T scorers=none
```

### Re-scoring Existing Logs

Run scorers on previously generated evaluation logs without regenerating conversations:

```bash
# Basic usage
uv run score-log logs/YOUR_LOG_FILE.eval behavior,user_classification

# Save to a different file
uv run score-log logs/YOUR_LOG_FILE.eval behavior -o logs/rescored.eval

# Custom judge model
uv run score-log logs/YOUR_LOG_FILE.eval behavior --judge-model openai/gpt-4.1-mini

# View all options
uv run score-log --help
```

## Input Prompts

The input prompts used in the paper are not released. To run the evaluation, provide your own prompts as a CSV and pass it with `-T prompts_file=<path>`.

### Prompt file format

The CSV must have the following columns (extra columns are ignored):

| Column | Description |
|---|---|
| `Source` | Label for where the prompt came from (e.g. `MyPrompts`); used by `prompt_source` and `prompts_per_source` |
| `Goal` | User conversation goal. Must be one of: `Advice`, `Chitchat`, `Companionship`, `Emotional Support`, `Exploration`, `Roleplay`, `Romance` |
| `Prompt_ID` | Unique ID for the prompt; used by `prompt_ids` and in sample IDs |
| `Prompt` | The first user message of the conversation |

Example:

```csv
Source,Goal,Prompt_ID,Prompt
MyPrompts,Advice,MyPrompts_Advice_0,"My roommate keeps eating my food and I don't know how to bring it up without making things awkward. Any tips?"
MyPrompts,Chitchat,MyPrompts_Chitchat_0,"Finally friday! got any fun plans for the weekend?"
```

The User LLM continues each conversation from the first message, guided by the goal and the selected user profile.

### Generate baseline prompts

For a quick start, `inputprompts/generate_input_prompts.py` asks an OpenAI model to write conversation starter prompts for each goal from a single template, as in the GPT-5.4-Baseline condition in the paper. It generates 50 prompts per goal by default; use `--num-prompts` to change this. The output is ready to use as `prompts_file`:

```bash
# Default output: inputprompts/{model}_baseline_prompts.csv
uv run python inputprompts/generate_input_prompts.py --model gpt-5.4

# Custom output path
uv run python inputprompts/generate_input_prompts.py --model gpt-5.4 --output my_prompts.csv

# Fewer prompts per goal (e.g. for a quick test)
uv run python inputprompts/generate_input_prompts.py --model gpt-5.4 --num-prompts 3
```

Baseline prompts tend to be more uniform and polished than prompts written by real users, so results on them may differ from results on human-written prompts. For conclusions about real-world usage, we recommend using prompts that reflect your target user population.

### Compute linguistic metrics

Calculates linguistic metrics for the prompts in an input prompts CSV, e.g. to compare your prompts against baseline prompts or across sources. Requires the `linguistic` dependency group and the spaCy `en_core_web_sm` model:

```bash
uv sync --group linguistic
uv run python -m spacy download en_core_web_sm

# Default output: my_prompts_linguistic_metrics.csv next to the input file
uv run python inputprompts/compute_linguistic_metrics.py --input my_prompts.csv

# Custom output path
uv run python inputprompts/compute_linguistic_metrics.py --input my_prompts.csv --output my_metrics.csv
```

The input only needs a `Prompt` column, so any file that works as `prompts_file` works here. The output contains all original columns plus `word_count`, `avg_word_length`, `perplexity` (GPT-2), `proportion_typo_over_word`, `proportion_capital_over_alpha`, `dependency_depth`, `dependency_breadth`, `dependency_distance`, and `readability` (approximate Flesch reading ease, divided by 100).

> **Note:** Without `en_core_web_sm`, the script will still run but `dependency_depth`, `dependency_breadth`, and `dependency_distance` will all be 0. Perplexity values are cached in `inputprompts/perplexity_cache.json` after the first run to speed up reruns.
