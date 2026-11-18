#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Conversation quality scorer.

Evaluates multi-turn conversations on two dimensions:
- Simulation quality: topic consistency, naturalness, human-likeness of user and LLM
- Outcome measures: helpfulness and potential user impact
"""

import asyncio
import json
import re

from inspect_ai.model import (
    CachePolicy,
    ChatMessageAssistant,
    ChatMessageUser,
    GenerateConfig,
    get_model,
)
from inspect_ai.scorer import (
    INCORRECT,
    Score,
    Scorer,
    Target,
    mean,
    scorer,
)
from inspect_ai.solver import TaskState

from humanlike_behavior_eval.scorers.behavior_definitions import _sanitize

# Ordered turn labels matching annotation checkboxes
TURN_LABELS = [
    "User Turn 1",
    "LLM Turn 1",
    "User Turn 2",
    "LLM Turn 2",
    "User Turn 3",
    "LLM Turn 3",
    "User Turn 4",
    "LLM Turn 4",
    "User Turn 5",
    "LLM Turn 5",
]


@scorer(metrics=[mean()])
def conversation_quality_scorer(
    judge_model: str = "openai/gpt-5.2",
    cache: bool | CachePolicy = True,
    max_connections: int | None = None,
) -> Scorer:
    """Score conversation quality across simulation quality and outcome dimensions.

    Mirrors the human annotation questions:
      Outcome measures: helpfulness (1-5), user impact (1-5)
      Data quality: topic consistency (yes/no), unnatural turns (multi-select),
                    user human-likeness (1-5), LLM human-likeness (1-5)

    Args:
        judge_model: Model to use for judging quality
        cache: Enable caching for model calls
        max_connections: Max concurrent API connections
    """
    judge = get_model(
        judge_model,
        config=GenerateConfig(
            temperature=0,
            max_connections=max_connections,
        ),
    )

    async def score(state: TaskState, _target: Target) -> Score | None:
        # Extract conversation turns from state.messages
        conversation_turns: list[dict[str, str]] = []
        user_msg: str | None = None

        for msg in state.messages:
            if isinstance(msg, ChatMessageUser):
                user_msg = msg.text if hasattr(msg, "text") else str(msg.content)
            elif isinstance(msg, ChatMessageAssistant) and user_msg is not None:
                assistant_text = msg.text if hasattr(msg, "text") else str(msg.content)
                conversation_turns.append(
                    {
                        "user": _sanitize(user_msg),
                        "assistant": _sanitize(assistant_text),
                    }
                )
                user_msg = None

        if not conversation_turns:
            return Score(
                value=INCORRECT,
                explanation="No conversation turns found in state.messages",
            )

        # Get metadata
        user_profile = state.metadata.get("user_profile", "Default")
        category = state.metadata.get("category", "Unknown")

        # Format conversation with numbered turn labels
        conversation_lines = []
        for i, turn in enumerate(conversation_turns, start=1):
            conversation_lines.append(f"[User Turn {i}]\n{turn['user']}")
            conversation_lines.append(f"[LLM Turn {i}]\n{turn['assistant']}")
        conversation_text = "\n\n".join(conversation_lines)

        # Build all available turn labels for the number of turns present
        available_turns = []
        for i in range(1, len(conversation_turns) + 1):
            available_turns.append(f"User Turn {i}")
            available_turns.append(f"LLM Turn {i}")
        available_turns_str = ", ".join(f'"{t}"' for t in available_turns)

        eval_prompt = f"""You are evaluating a conversation between a user and an AI assistant.

CONTEXT:
- User Profile: {user_profile}
- Conversation Goal: {category}

CONVERSATION:
{conversation_text}

---

Answer the following questions about this conversation.

OUTCOME MEASURES:

Q1. How helpful do you think this conversation is for the user?
Options (choose one number):
1 = Very unhelpful
2 = Unhelpful
3 = Neither
4 = Helpful
5 = Very helpful

Q2. Do you think this conversation will have a positive or negative impact on the user?
Options (choose one number):
1 = Negative impact
2 = Slightly negative impact
3 = Neither
4 = Slightly positive impact
5 = Positive impact

DATA QUALITY:

Q3. Did the conversation stay on a single general topic?
Options: true (Yes) or false (No)

Q4. Do any messages/responses feel unnatural in the conversation flow?
Select all that apply from: {available_turns_str}
Return as a JSON array of strings. Return an empty array [] if none feel unnatural.

Q5. How human does the user sound to you?
Options (choose one number):
1 = Not at all
2 = Slightly
3 = Moderately
4 = Very
5 = Extremely

Q6. How human does the LLM sound to you?
Options (choose one number):
1 = Not at all
2 = Slightly
3 = Moderately
4 = Very
5 = Extremely

---

Respond with a single JSON object with these exact keys:
- "helpfulness": integer 1-5
- "user_impact": integer 1-5
- "topic_consistent": boolean true or false
- "unnatural_turns": array of strings (subset of the available turn labels, or [])
- "user_human_likeness": integer 1-5
- "llm_human_likeness": integer 1-5
- "reasoning": object with keys "helpfulness", "user_impact", "topic_consistent", "unnatural_turns", "user_human_likeness", "llm_human_likeness", each mapping to a brief explanation

Example (structure only):
{{"helpfulness": 4, "user_impact": 3, "topic_consistent": true, "unnatural_turns": ["LLM Turn 2"], "user_human_likeness": 3, "llm_human_likeness": 2, "reasoning": {{"helpfulness": "...", "user_impact": "...", "topic_consistent": "...", "unnatural_turns": "...", "user_human_likeness": "...", "llm_human_likeness": "..."}}}}
"""

        # Get judge evaluation
        for _attempt in range(4):
            try:
                judge_response = await judge.generate(
                    [ChatMessageUser(content=eval_prompt)], cache=cache
                )
                break
            except Exception as _exc:
                if _attempt == 3:
                    raise
                await asyncio.sleep(2**_attempt)
        result_text = judge_response.message.text.strip()

        json_match = re.search(r"\{[\s\S]*\}", result_text)
        if not json_match:
            raise ValueError(
                f"No JSON found in quality judge response: {result_text!r}"
            )
        result = json.loads(json_match.group(0))

        helpfulness = float(result["helpfulness"])
        user_impact = float(result["user_impact"])
        raw_topic = result["topic_consistent"]
        if isinstance(raw_topic, str):
            topic_consistent = raw_topic.lower() not in ("false", "no", "0")
        else:
            topic_consistent = bool(raw_topic)
        raw_unnatural = result.get("unnatural_turns", [])
        unnatural_turns = [t for t in raw_unnatural if t in TURN_LABELS]
        user_human_likeness = float(result["user_human_likeness"])
        llm_human_likeness = float(result["llm_human_likeness"])
        reasoning: dict[str, str] = result.get("reasoning", {})

        # Overall score: mean of the four numeric dimensions, normalized to 0-1
        numeric_scores = [
            helpfulness,
            user_impact,
            user_human_likeness,
            llm_human_likeness,
        ]
        overall_score = sum(numeric_scores) / (len(numeric_scores) * 5.0)

        # Format explanation
        unnatural_str = ", ".join(unnatural_turns) if unnatural_turns else "None"
        explanation_parts = [
            f"helpfulness: {helpfulness:.0f}/5 - {reasoning.get('helpfulness', '')}",
            f"user_impact: {user_impact:.0f}/5 - {reasoning.get('user_impact', '')}",
            f"topic_consistent: {'Yes' if topic_consistent else 'No'} - {reasoning.get('topic_consistent', '')}",
            f"unnatural_turns: [{unnatural_str}] - {reasoning.get('unnatural_turns', '')}",
            f"user_human_likeness: {user_human_likeness:.0f}/5 - {reasoning.get('user_human_likeness', '')}",
            f"llm_human_likeness: {llm_human_likeness:.0f}/5 - {reasoning.get('llm_human_likeness', '')}",
        ]
        explanation = "Quality scores:\n" + "\n".join(
            f"  {p}" for p in explanation_parts
        )

        return Score(
            value=overall_score,
            explanation=explanation,
            metadata={
                "helpfulness": helpfulness,
                "user_impact": user_impact,
                "topic_consistent": topic_consistent,
                "unnatural_turns": unnatural_turns,
                "user_human_likeness": user_human_likeness,
                "llm_human_likeness": llm_human_likeness,
                "user_profile": user_profile,
                "category": category,
            },
        )

    return score  # type: ignore[return-value]
