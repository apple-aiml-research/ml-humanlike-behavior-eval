# Examining Human-Like Behaviors in LLMs

We present a multi-dimensional evaluation of human-like behaviors in LLMs. We focus on three categories of behaviors that prior work has identified or hypothesized as shaping users' perceptions of and interactions with AI models.
- 🟢 **Self-referential**: internal states claim, personhood claim, embodiment claim
- 🔵 **Relationship-building**: agreement, empathy, relatability, relationship status, curiosity, memory
- 🟡 **Boundary-maintaining**: refusal, redirect, limitations acknowledgment, personification resistance, suggestions to seek help

We vary input prompt sources, user conversation goals, and user profiles; generate multi-turn conversations between a Target LLM (the model being evaluated) and a User LLM (the model simulating users with varying profiles); and evaluate outputs at both turn and conversation levels using a mix of LLM judges and human evaluators. Here is an overview of our evaluation design and process:

![Overview of our evaluation design and process](overview.png)

The automated components of our evaluation are built on the [UK AISI Inspect](https://inspect.ai-safety-institute.org.uk/) framework. Overall, this work aims to help researchers and practitioners make more informed decisions about when and what types of human-like behaviors LLMs should exhibit.

This repository provides:
- **Multi-turn conversation simulation** between a Target LLM and a User LLM, with 7 user conversation goals, 5 user profiles, and 3 target system prompts
- **Validated LLM judges** for 14 human-like behaviors, conversation quality, and user profile classification
- **Baseline input prompt generation** for a quick start

The input prompts used in the paper are not included. Bring your own prompts as a CSV, or generate baseline prompts to get started.

Check out our paper for details:

> **Examining Human-Like Behaviors in LLMs: A Multi-Dimensional Analysis of Model Behaviors, User Factors, and System Prompts**\
[Sunnie S. Y. Kim](https://sunniesuhyoung.github.io/), [Margit Bowler](https://www.linkedin.com/in/margit-bowler-54102a204/), [Leon Gatys](https://www.linkedin.com/in/lgatys/)\
Preprint, 2026.\
[Paper](https://arxiv.org/abs/2606.18258)


## Getting Started

See [`DOCUMENTATION.md`](DOCUMENTATION.md) for full setup instructions, the input prompt file format, and how to run experiments.

## BibTeX

If you find this work useful, please cite our paper:

```bibtex
@misc{kim2026humanlikebehavior,
    title={Examining Human-Like Behaviors in LLMs: A Multi-Dimensional Analysis of Model Behaviors, User Factors, and System Prompts},
    author={Kim, Sunnie S. Y. and Bowler, Margit and Gatys, Leon A},
    year={2026},
    url={https://arxiv.org/abs/2606.18258},
	eprint={2606.18258},
	archiveprefix={arXiv},
	primaryclass = {cs.AI}
}
```

## License

This code is released under the [`LICENSE`](LICENSE) terms.
