#!/bin/bash
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Setup script for humanlike-behavior-eval project
# Installs all dependencies required to run evaluations

set -e  # Exit on error

echo "========================================="
echo "Setting up humanlike-behavior-eval"
echo "========================================="

# Step 1: Check for uv
echo ""
echo "🔍 Checking for uv..."
if ! command -v uv &> /dev/null; then
    echo "❌ uv not found. Please install it first:"
    echo "   curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi
echo "✅ uv found: $(uv --version)"

# Step 2: Check Python version (requires >= 3.10)
echo ""
echo "🔍 Checking Python version..."
PYTHON_VERSION=$(uv run python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
REQUIRED="3.10"
if python3 -c "import sys; exit(0 if sys.version_info >= (3,10) else 1)" 2>/dev/null || \
   uv run python -c "import sys; exit(0 if sys.version_info >= (3,10) else 1)"; then
    echo "✅ Python $PYTHON_VERSION (>= $REQUIRED required)"
else
    echo "❌ Python >= $REQUIRED is required (found $PYTHON_VERSION)"
    exit 1
fi

# Step 3: Install core dependencies
echo ""
echo "📦 Installing core dependencies..."
echo "   - inspect_ai >= 0.3.143"
echo "   - openai"
echo "   - pyyaml >= 6.0"
uv sync
echo "✅ Core dependencies installed"

# Step 4: Install dev dependencies
echo ""
echo "📦 Installing dev dependencies..."
echo "   - mypy, ruff, pytest, pre-commit"
uv sync --group dev
echo "✅ Dev dependencies installed"

# Step 5: Verify core installation
echo ""
echo "🧪 Verifying core installation..."

uv run python -c "import inspect_ai; print(f'✅ inspect_ai {inspect_ai.__version__}')"
uv run python -c "from humanlike_behavior_eval import humanlike_behavior_eval; print('✅ humanlike_behavior_eval package')"

echo ""
echo "========================================="
echo "✅ Core setup complete!"
echo "========================================="
echo ""
echo "To run an evaluation:"
echo "  uv run inspect eval src/humanlike_behavior_eval/humanlike_behavior_eval.py \\"
echo "      --model <model> \\"
echo "      -T prompts_file=<path/to/prompts.csv> \\"
echo "      -T user_model=<user_model> \\"
echo "      -T judge_model=<judge_model>"
echo ""
echo "To generate baseline input prompts for a quick start, run:"
echo "  uv run python inputprompts/generate_input_prompts.py --model <openai_model>"
echo ""
echo "Optional: to also install linguistic metrics dependencies, run:"
echo "  uv sync --group linguistic"
echo ""
