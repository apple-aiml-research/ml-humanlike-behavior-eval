#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Factory for creating scorer instances.

Provides a registry pattern for scorers and factory functions to create
scorer instances from configuration.
"""

import inspect
from typing import Any, Callable

from inspect_ai.scorer import Scorer

from humanlike_behavior_eval.scorers.behavior import behavior_scorer
from humanlike_behavior_eval.scorers.config import ScorerConfig, ScorersConfig
from humanlike_behavior_eval.scorers.quality import conversation_quality_scorer
from humanlike_behavior_eval.scorers.user_classification import (
    user_classification_scorer,
)

# Registry mapping scorer names to their factory functions
SCORER_REGISTRY: dict[str, Callable[..., Scorer]] = {
    "behavior": behavior_scorer,
    "quality": conversation_quality_scorer,
    "user_classification": user_classification_scorer,
}


def create_scorer(config: ScorerConfig) -> Scorer:
    """Create a single scorer instance from configuration.

    Args:
        config: Configuration for the scorer

    Returns:
        Configured Scorer instance

    Raises:
        ValueError: If the scorer name is not in the registry
    """
    if config.name not in SCORER_REGISTRY:
        raise ValueError(
            f"Unknown scorer: {config.name}. Available: {list(SCORER_REGISTRY.keys())}"
        )

    factory = SCORER_REGISTRY[config.name]

    # Get the function signature to check which parameters it accepts
    sig = inspect.signature(factory)
    params = sig.parameters

    # Validate options before building kwargs
    unknown = set(config.options) - set(params)
    if unknown:
        raise ValueError(
            f"Unknown options for scorer '{config.name}': {unknown}. "
            f"Valid parameters: {set(params)}"
        )

    # Build kwargs with only the parameters the function accepts
    kwargs: dict[str, Any] = {}

    if "judge_model" in params:
        kwargs["judge_model"] = config.judge_model

    if "cache" in params:
        kwargs["cache"] = config.cache

    kwargs.update(config.options)

    return factory(**kwargs)


def create_scorers(config: ScorersConfig) -> Scorer | list[Scorer] | None:
    """Create scorer(s) from configuration.

    Args:
        config: Configuration for all scorers

    Returns:
        Single Scorer if only one configured, list of Scorers if multiple,
        or None if no scorers are configured (for data generation only)
    """
    if not config.scorers:
        return None

    scorers = [create_scorer(scorer_config) for scorer_config in config.scorers]

    return scorers if len(scorers) > 1 else scorers[0]
