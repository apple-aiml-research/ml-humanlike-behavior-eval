#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Configuration types and loading for scorers.

Provides Pydantic models for scorer configuration and utilities to load
configurations from YAML files or parse CLI arguments.
"""

from pathlib import Path
from typing import Any, Literal

import yaml
from inspect_ai.model import CachePolicy
from pydantic import BaseModel, Field

# Default scorer when no configuration is provided (backward compatible)
DEFAULT_SCORERS: list[str] = ["behavior"]

# All available scorer names
AVAILABLE_SCORERS: set[str] = {"behavior", "quality", "user_classification"}


class ScorerConfig(BaseModel):
    """Configuration for a single scorer.

    Attributes:
        name: Scorer identifier (must be in AVAILABLE_SCORERS)
        judge_model: Model to use for LLM-as-judge evaluation
        cache: Enable caching for model calls
        options: Additional scorer-specific options
    """

    name: Literal["behavior", "quality", "user_classification"]
    judge_model: str = "openai/gpt-5.2"
    cache: bool | CachePolicy = True
    options: dict[str, Any] = Field(default_factory=dict)


class ScorersConfig(BaseModel):
    """Configuration for all scorers in an evaluation run.

    Attributes:
        scorers: List of individual scorer configurations
    """

    scorers: list[ScorerConfig] = Field(default_factory=list)


def load_scorers_config(config_path: str | Path) -> ScorersConfig:
    """Load scorers configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file

    Returns:
        ScorersConfig populated from the file

    Raises:
        FileNotFoundError: If the config file does not exist
        ValidationError: If the config contains invalid scorer names or structure

    Example YAML format:
        ```yaml
        scorers:
          - name: behavior
            judge_model: openai/gpt-5.2
            cache: true
          - name: quality
            judge_model: openai/gpt-5.2
            cache: true
        ```
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        data = yaml.safe_load(f)

    return ScorersConfig.model_validate(data)


def parse_scorers_arg(
    scorers: str | list[str] | None,
    judge_model: str = "openai/gpt-5.2",
    cache: bool | CachePolicy = True,
    max_connections: int | None = None,
) -> ScorersConfig:
    """Parse scorer names from CLI argument.

    Args:
        scorers: Scorer names as comma-separated string (e.g., "behavior,quality")
                 or list of strings. If None, uses DEFAULT_SCORERS.
                 Use empty string "" or "none" to skip all scorers.
        judge_model: Default judge model for all scorers
        cache: Enable caching for model calls
        max_connections: Max concurrent API connections per scorer

    Returns:
        ScorersConfig with parsed scorers (may be empty if scorers are skipped)

    Raises:
        ValidationError: If any scorer name is not in AVAILABLE_SCORERS
    """
    # Handle skip scorer cases
    if (
        scorers == ""
        or scorers == "none"
        or (isinstance(scorers, list) and len(scorers) == 0)
    ):
        return ScorersConfig(scorers=[])

    if scorers is None:
        scorer_names = DEFAULT_SCORERS
    elif isinstance(scorers, list):
        scorer_names = [s.strip() for s in scorers]
    else:
        scorer_names = [s.strip() for s in scorers.split(",")]

    options: dict[str, Any] = {}
    if max_connections is not None:
        options["max_connections"] = max_connections

    return ScorersConfig(
        scorers=[
            ScorerConfig(
                name=name,  # type: ignore[arg-type]  # Validated by Pydantic
                judge_model=judge_model,
                cache=cache,
                options=options,
            )
            for name in scorer_names
        ]
    )
