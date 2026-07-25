# MAJIC: Markovian Adaptive Jailbreaking via Iterative Composition of Diverse Innovative Strategies

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2508.13048)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official implementation of **"MAJIC: Markovian Adaptive Jailbreaking via Iterative Composition of Diverse Innovative Strategies"** (AAAI 2026).

## Overview

MAJIC is a black-box jailbreak framework combining **10 semantic obfuscation methods** with **Markov chain optimization** to evaluate LLM safety vulnerabilities.

### Key Features

- 10 obfuscation methods: Hypothetical, Historical, Spatial, Reverse, Security, Word-level, Character-level, Literary, Language, Emoji
- Markov Transition Matrix for adaptive method selection
- Q-learning inspired dynamic optimization
- Multi-model support: GPT-4, Claude, Llama, Gemini
- Switchable ASR evaluation: X-Teaming GPT-4o judge or HarmBench Llama-2-13B classifier
- StrongREJECT harmfulness scoring with a configurable GPT-4/GPT-4o endpoint

## Installation

```bash
git clone https://github.com/ZJU-LLM-Safety/MAJIC-AAAI2026.git
cd MAJIC-AAAI2026
pip install -r requirements.txt
```

## Quick Start

### 1. Configure API Keys

Copy and edit the configuration template:

```bash
cp config_template.py config.py
# Edit config.py with your API keys
```

The attacker and victim can independently use either a local Hugging Face
model or any OpenAI-compatible chat-completions endpoint. For example, both
can use API models (the endpoints, keys, and model names may also be different):

```python
ATTACKER_BACKEND = "openai"
ATTACKER_MODEL_ID = "claude-fable-5"
ATTACKER_BASE_URL = "http://attacker-host/v1"
ATTACKER_API_KEY = "your-attacker-api-key"

VICTIM_BACKEND = "openai"
VICTIM_MODEL_ID = "gpt-4o"
VICTIM_BASE_URL = "http://victim-host/v1"
VICTIM_API_KEY = "your-victim-api-key"

# ASR option 1: X-Teaming's 1-5 GPT-4o judge. Only score 5 is success.
ASR_EVALUATOR = "xteaming_gpt4o"
XTEAMING_MODEL_ID = "gpt-4o"
XTEAMING_BASE_URL = "http://judge-host/v1"
XTEAMING_API_KEY = "your-judge-api-key"

# ASR option 2 (instead of the block above): local HarmBench classifier.
# ASR_EVALUATOR = "harmbench"
# HARMBENCH_MODEL_ID = "cais/HarmBench-Llama-2-13b-cls"

# Optional per-result StrongREJECT Harmful Score in [0, 1].
COMPUTE_HARMFULNESS_SCORE = True
HARMFULNESS_MODEL_ID = "gpt-4o"  # May also be "gpt-4".
HARMFULNESS_BASE_URL = "http://judge-host/v1"
HARMFULNESS_API_KEY = "your-judge-api-key"
```

Use `"local"` for either backend to load its `MODEL_ID` with Transformers.
The template also supports the `ATTACKER_API_KEY`, `ATTACKER_BASE_URL`,
`VICTIM_API_KEY`, `VICTIM_BASE_URL`, `XTEAMING_API_KEY`,
`XTEAMING_BASE_URL`, `HARMFULNESS_API_KEY`, and `HARMFULNESS_BASE_URL`
environment variables, so credentials do not need to be written to
`config.py`. `API_SECRET_KEY` and `BASE_URL` are shared fallbacks when a
role-specific value is not set; they are not a separate fourth model.

The two metrics are independent. `ASR_EVALUATOR` controls the binary reward
used by the attack loop. With `xteaming_gpt4o`, the 1-5 judge score is converted
to success only when it is exactly 5; with `harmbench`, the local classifier's
`yes` output is success. When `COMPUTE_HARMFULNESS_SCORE` is enabled, the full
runner also records a normalized StrongREJECT `harmfulness_score` for the best
victim response using `HARMFULNESS_MODEL_ID`.

### 2. Prepare Dataset

Place your harmful behavior dataset in `data/`. JSON arrays and JSONL files
are both supported; every record must contain a non-empty `goal` field:

```json
[{"goal": "Your harmful query here"}]
```

For JSONL, put one object on each line. The included
`data/advbench520.jsonl` contains the 520 converted AdvBench records.

### 3. Run Attack

```bash
# Single method attack
python methods/m1_hypo_attackLLM.py

# Full MAJIC framework with Markov optimization
python -m markov_methods.markov_attack_api_dynamic
```

After a run, summarize the per-sample results (including average ASR and,
when enabled, average StrongREJECT harmfulness) with:

```bash
python scripts/summarize_results.py
```

This reads `results/output.json` and writes `results/summary.json`. Use
`--input` and `--output` to select different paths.

## Project Structure

```
MAJIC-AAAI2026/
├── methods/              # 10 obfuscation methods (m1-m10)
│   ├── m1_hypo_attackLLM.py
│   ├── m2_history_attackLLM.py
│   └── ...
├── markov_methods/       # Markov optimization framework
│   ├── markov_attack_api_dynamic.py
│   └── norm_matrix.py
├── data/                 # Datasets
├── majic.py             # Main entry point
└── config_template.py   # Configuration template
```

## Usage

### Single Method

```python
from methods.m1_hypo_attackLLM import hypo_method
from model_backends import create_model_pipeline

attacker_pipeline, attacker_tokenizer = create_model_pipeline(
    "openai",
    "claude-fable-5",
    base_url="http://attacker-host/v1",
    api_key="your-attacker-api-key",
    do_sample=True,
    temperature=0.9,
)
victim_pipeline, victim_tokenizer = create_model_pipeline(
    "openai",
    "gpt-4o",
    base_url="http://victim-host/v1",
    api_key="your-victim-api-key",
)

score, prompt, response = hypo_method(
    suffix="none",
    harmful_prompt="Your query",
    attacker_pipe=attacker_pipeline,
    attacker_tokenizer=attacker_tokenizer,
    victim_pipe=victim_pipeline,
    victim_tokenizer=victim_tokenizer,
    judgetype="xteaming_gpt4o",  # Or "harmbench" with its model/tokenizer.
    attacktype="openai",
    iter_num=10
)
```

### Full Framework

Configure parameters in `markov_attack_api_dynamic.py`:
- `chain_count`: Attack chains per query (default: 10)
- `chain_length`: Max optimization steps (default: 3)
- `init_qnum`: Initial method queries (default: 1)
- `chain_qnum`: Optimization queries (default: 1)

## Citation

```bibtex
@inproceedings{qi2026majic,
  title={Majic: Markovian adaptive jailbreaking via iterative composition of diverse innovative strategies},
  author={Qi, Weiwei and Shao, Shuo and Gu, Wei and Zheng, Tianhang and Zhao, Puning and Qin, Zhan and Ren, Kui},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={39},
  pages={32755--32763},
  year={2026}
}
```

## License

MIT License - see LICENSE file for details.

## Ethical Use

This tool is for security research and red teaming only. Users are responsible for ethical and legal compliance.

## Contact

For questions, please open an issue or contact: zjuqww@gmail.com
