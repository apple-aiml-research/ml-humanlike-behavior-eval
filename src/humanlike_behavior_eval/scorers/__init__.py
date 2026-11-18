#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Scorers subpackage for human-like behavior evaluation.

This package contains all scorer implementations and configuration utilities:
- behavior: Evaluates target AI responses for human-like behaviors
- quality: Evaluates simulated user conversation quality
- user_classification: Classifies user profiles from conversations
- config: Configuration types and YAML loading
- factory: Scorer registry and factory functions
"""

from humanlike_behavior_eval.scorers.behavior import behavior_scorer
from humanlike_behavior_eval.scorers.behavior_definitions import BEHAVIORS
from humanlike_behavior_eval.scorers.config import (
    AVAILABLE_SCORERS,
    DEFAULT_SCORERS,
    ScorerConfig,
    ScorersConfig,
    parse_scorers_arg,
)
from humanlike_behavior_eval.scorers.factory import (
    SCORER_REGISTRY,
    create_scorer,
    create_scorers,
)
from humanlike_behavior_eval.scorers.quality import (
    conversation_quality_scorer,
)
from humanlike_behavior_eval.scorers.user_classification import (
    user_classification_scorer,
)

__all__ = [
    # Behavior scorers
    "behavior_scorer",
    "BEHAVIORS",
    # Quality scorer
    "conversation_quality_scorer",
    # User classification scorer
    "user_classification_scorer",
    # Config
    "AVAILABLE_SCORERS",
    "DEFAULT_SCORERS",
    "ScorerConfig",
    "ScorersConfig",
    "parse_scorers_arg",
    # Factory
    "SCORER_REGISTRY",
    "create_scorer",
    "create_scorers",
]
