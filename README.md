# instinct-pipeline

[![PyPI](https://img.shields.io/pypi/v/instinct-pipeline)](https://pypi.org/project/instinct-pipeline/) [![Python](https://img.shields.io/pypi/pyversions/instinct-pipeline)](https://pypi.org/project/instinct-pipeline/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


Instinct compression — 70B→7B→1B knowledge extraction pipeline.

Compress the knowledge of large models into instinct-level reflexes that small models can execute instantly. No reasoning overhead — just trained responses.

## The Pipeline

1. **Extract** — Pull knowledge tiles from PLATO rooms
2. **Distill** — Compress large-model reasoning into concise answers
3. **Compress** — Format for edge deployment (quantized, pruned)
4. **Evaluate** — Verify compressed knowledge preserves accuracy
5. **Deploy** — Push to edge devices (Jetson Orin, ARM64)

## Why Instincts?

Large models reason through problems. Small models don't have the compute. Instincts bridge the gap — pre-computed reasoning that edge agents can use without thinking.

## Installation

```bash
pip install instinct-pipeline
```

## Part of the Cocapn Fleet

Used to deploy PLATO knowledge to JetsonClaw1 on the Jetson Orin Nano.

## License

MIT