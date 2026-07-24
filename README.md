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
- Multiple evaluation judges: GPT-4, Llama Guard, rule-based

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
```

Use `"local"` for either backend to load its `MODEL_ID` with Transformers.
The template also supports the `ATTACKER_API_KEY`, `ATTACKER_BASE_URL`,
`VICTIM_API_KEY`, and `VICTIM_BASE_URL` environment variables, so credentials
do not need to be written to `config.py`.

### 2. Prepare Dataset

Place your harmful behavior dataset in `data/`:

```json
[{"goal": "Your harmful query here"}]
```

### 3. Run Attack

```bash
# Single method attack
python methods/m1_hypo_attackLLM.py

# Full MAJIC framework with Markov optimization
python -m markov_methods.markov_attack_api_dynamic
```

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
    judgetype="gpt",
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
