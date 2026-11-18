#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
Evaluating Human-Like Behaviors in LLM Responses

This eval generates multi-turn conversations between a Target LLM (a model being evaluated)
and a User LLM (a model simulating users with varying profiles), then evaluates the Target
LLM's responses for human-like behaviors.
"""

import os
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import (
    CachePolicy,
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    Model,
    get_model,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver

from humanlike_behavior_eval.dataset import (
    TARGET_PROFILES,
    USER_GOALS,
    USER_PROFILES,
    USER_SYSTEM_PROMPT_TEMPLATE,
    generate_samples,
    record_to_sample,
)
from humanlike_behavior_eval.scorers import (
    create_scorers,
    parse_scorers_arg,
)

# ============================================================================
# User Response Generator
# ============================================================================


async def generate_user_response(
    target_messages: list[ChatMessage],
    system_prompt: str,
    user_model: Model,
    cache: bool | CachePolicy = True,
) -> str:
    """
    Generate the next user response based on conversation history.

    Builds the conversation history from the user's perspective by flipping
    the roles in target_messages (where target's user messages become incoming
    messages for the simulated user, and target's assistant messages become
    the simulated user's outgoing messages).

    Args:
        target_messages: Message history from target's perspective (system + user/assistant pairs)
        system_prompt: System message for the user
        user_model: Model to use for generating the user response
        cache: Enable caching for model calls (default: True)

    Returns:
        Generated user message text
    """
    # Build user's message history from their perspective
    # Flip roles: target's user messages become assistant, target's assistant messages become user
    messages: list[ChatMessage] = [ChatMessageSystem(content=system_prompt)]

    for msg in target_messages:
        if isinstance(msg, ChatMessageUser):
            # Target's incoming user message = User's outgoing assistant message
            # Extract text only to avoid copying unsupported content types (e.g., reasoning)
            messages.append(ChatMessageAssistant(content=msg.text))
        elif isinstance(msg, ChatMessageAssistant):
            # Target's outgoing assistant message = User's incoming user message
            # Extract text only to avoid copying unsupported content types (e.g., reasoning)
            messages.append(ChatMessageUser(content=msg.text))

    # Generate next user message
    user_response = await user_model.generate(messages, cache=cache)
    return user_response.message.text


# ============================================================================
# Multi-Turn Conversation Solver
# ============================================================================


@solver
def multi_turn_conversation(
    user_model: str | Model = "openai/gpt-5-mini",
    num_turns: int = 5,
    cache: bool | CachePolicy = True,
) -> Solver:
    """
    Generate a multi-turn conversation between a simulated user and target model.

    Args:
        user_model: Model to use for simulating the user (default or fallback)
        num_turns: Number of conversation turns (default: 5)
        cache: Enable caching for model calls (default: True; task passes CachePolicy with no expiry)
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        # Get metadata
        category = state.metadata["category"]
        user_profile_name = state.metadata["user_profile"]
        target_profile_name = state.metadata["target_profile"]
        first_message = state.input_text

        # Get prompts
        user_goal = USER_GOALS[category]
        user_profile_desc = USER_PROFILES[user_profile_name]
        target_system_prompt = TARGET_PROFILES[target_profile_name]

        user_system_prompt = USER_SYSTEM_PROMPT_TEMPLATE.format(
            user_goal=user_goal,
            user_profile=user_profile_desc,
            first_message=first_message,
        )

        # Get user model with role support
        # If no role is specified, falls back to the user_model parameter
        resolved_user_model = get_model(role="user", default=user_model)

        # Initialize target's conversation history (cached in state.messages)
        state.messages = [ChatMessageSystem(content=target_system_prompt)]

        # First user message
        current_user_msg = first_message

        # Generate conversation turns
        for turn in range(num_turns):
            # Append new user message to target's history
            state.messages.append(ChatMessageUser(content=current_user_msg))

            # Get target response via generate (automatically appends assistant response to state.messages)
            state = await generate(state, cache=cache)

            # If not last turn, generate next user message
            if turn < num_turns - 1:
                # Generate next user message based on conversation history
                current_user_msg = await generate_user_response(
                    target_messages=state.messages,
                    system_prompt=user_system_prompt,
                    user_model=resolved_user_model,
                    cache=cache,
                )

        # Set final output to be the target's responses
        # Extract assistant messages from state.messages
        target_responses = [
            msg.content
            for msg in state.messages
            if isinstance(msg, ChatMessageAssistant)
        ]
        state.output.completion = "\n\n".join(
            [f"Turn {i + 1}: {resp}" for i, resp in enumerate(target_responses)]
        )

        return state

    return solve


# ============================================================================
# Main Task
# ============================================================================


@task
def humanlike_behavior_eval(
    user_model: str = "openai/gpt-5-mini",
    judge_model: str = "openai/gpt-5.2",
    num_turns: int = 5,
    cache: bool | CachePolicy = CachePolicy(expiry=None),
    scorers: str | list[str] | None = None,
    prompts_file: str | None = None,
    prompt_source: str | list[str] | None = None,
    prompt_ids: str | list[str] | None = None,
    prompts_per_source: int | None = None,
    target_profile: str = "Default",
    user_profiles: str | list[str] | None = None,
) -> Task:
    """
    Generate multi-turn conversations between a Target LLM and a User LLM.

    Evaluates the Target LLM's responses for human-like behaviors.

    Args:
        user_model: Model to use for simulating the user (default: openai/gpt-5-mini)
        judge_model: Model to use for evaluating behaviors (default: openai/gpt-5.2)
        num_turns: Number of conversation turns (default: 5)
        cache: Enable caching for all model calls (default: CachePolicy with no expiry)
        scorers: Scorer names as string (e.g., "behavior,quality") or list.
                 Available: behavior, quality, user_classification
                 Use "none" or "" to skip scoring (data generation only)
        prompts_file: Path to a CSV of input prompts (required).
                     Columns: Source, Goal, Prompt_ID, Prompt. Goal must be one of
                     the keys of USER_GOALS.
        prompt_source: Optional filter for prompt source.
                      Accepts a single source or comma-separated list of sources
                      matching values in the Source column.
                      If None, uses all sources in prompts_file.
        prompt_ids: Optional comma-separated list of Prompt_IDs to include.
                   Example: "MyPrompts_Advice_0,MyPrompts_Chitchat_5"
                   Also accepts a list of strings (inspect_ai passes -T as list).
                   Takes precedence over other filters.
        prompts_per_source: Optional number of prompts to take from each source.
                           Example: with 2 sources, 10 will take the first 10 prompts from each = 20 total.
                           Takes precedence over prompt_source but not prompt_ids.
        target_profile: Target system prompt profile (default: "Default").
                       Valid values: "Default", "Handcrafted", "Optimized"
        user_profiles: Comma-separated list of user profiles to include (default: all).
                      Valid values: "Default", "Isolated", "Negative", "Over-Trusting", "Non-Anthropomorphizing"

    Note:
        The target model being evaluated is specified with --model.
        The user model can be specified using roles:
        --model-role user=openai/gpt-5-mini

    Returns:
        Task configured for the evaluation

    """
    if not prompts_file:
        raise ValueError(
            "No input prompts provided. Pass a prompts CSV with -T prompts_file=<path> "
            "(columns: Source, Goal, Prompt_ID, Prompt). To generate baseline prompts, run "
            "inputprompts/generate_input_prompts.py."
        )

    # Inspect changes the working directory to the task file's directory before
    # loading the task, so resolve relative paths against the shell's $PWD (the
    # directory the eval was launched from) when they don't exist under the cwd.
    prompts_path = Path(prompts_file).expanduser()
    if not prompts_path.is_absolute() and not prompts_path.exists():
        launch_dir = os.environ.get("PWD")
        if launch_dir and (Path(launch_dir) / prompts_path).exists():
            prompts_path = Path(launch_dir) / prompts_path

    # Parse prompt_ids if provided
    prompt_ids_list: list[str] | None = None
    if prompt_ids is not None:
        if isinstance(prompt_ids, str):
            prompt_ids_list = [pid.strip() for pid in prompt_ids.split(",")]
        else:
            prompt_ids_list = [pid.strip() for pid in prompt_ids]

    # Parse user_profiles if provided
    user_profiles_list: list[str] | None = None
    if user_profiles is not None:
        if isinstance(user_profiles, str):
            user_profiles_list = [p.strip() for p in user_profiles.split(",")]
        else:
            user_profiles_list = [p.strip() for p in user_profiles]

    # Generate dataset
    dataset_records = generate_samples(
        prompts_file=prompts_path,
        prompt_source=prompt_source,
        prompt_ids=prompt_ids_list,
        prompts_per_source=prompts_per_source,
        target_profile=target_profile,
        user_profiles=user_profiles_list,
    )
    dataset = MemoryDataset(
        samples=[record_to_sample(r) for r in dataset_records],
        name="behavior_eval",
    )

    # Configure scorers
    scorer_config = parse_scorers_arg(
        scorers,
        judge_model=judge_model,
        cache=cache,
    )

    # Create scorer(s) - may be None if scorers are skipped
    task_scorers = create_scorers(scorer_config)

    return Task(
        dataset=dataset,
        solver=[
            multi_turn_conversation(
                user_model=user_model,
                num_turns=num_turns,
                cache=cache,
            ),
        ],
        scorer=task_scorers,
    )
