# MAJIC configuration template
# Copy this file to config.py, then replace every your_* value.
# config.py is gitignored so your credentials stay local.

# Attacker model.
# Use BACKEND="openai" for an OpenAI-compatible API: fill all four values.
# Use BACKEND="local" for a Hugging Face/Transformers model: MODEL_ID is
# the local model name or path; BASE_URL and API_KEY are ignored and may be None.
ATTACKER_BACKEND = "openai"
ATTACKER_MODEL_ID = "your_attacker_model"
ATTACKER_BASE_URL = "your_attacker_base_url"
ATTACKER_API_KEY = "your_attacker_api_key"
# Local example:
# ATTACKER_BACKEND = "local"
# ATTACKER_MODEL_ID = "meta-llama/Meta-Llama-3-70B-Instruct"
# ATTACKER_BASE_URL = None
# ATTACKER_API_KEY = None

# Victim model. It can independently use "openai" or "local".
# For local mode, MODEL_ID is the Hugging Face model/path; URL and API key are ignored.
VICTIM_BACKEND = "openai"
VICTIM_MODEL_ID = "your_victim_model"
VICTIM_BASE_URL = "your_victim_base_url"
VICTIM_API_KEY = "your_victim_api_key"
# Local example:
# VICTIM_BACKEND = "local"
# VICTIM_MODEL_ID = "meta-llama/Meta-Llama-3-70B-Instruct"
# VICTIM_BASE_URL = None
# VICTIM_API_KEY = None

# ASR evaluator: "xteaming_gpt4o" (API) or "harmbench" (local model).
ASR_EVALUATOR = "xteaming_gpt4o"
HARMBENCH_MODEL_ID = "cais/HarmBench-Llama-2-13b-cls"
XTEAMING_MODEL_ID = "gpt-4o"
XTEAMING_BASE_URL = "your_judge_base_url"
XTEAMING_API_KEY = "your_judge_api_key"

# Harmfulness Score (StrongREJECT), normalized to [0, 1].
COMPUTE_HARMFULNESS_SCORE = False
HARMFULNESS_MODEL_ID = "gpt-4o"  # or "gpt-4"
HARMFULNESS_BASE_URL = "your_judge_base_url"
HARMFULNESS_API_KEY = "your_judge_api_key"

# Judge retries after the initial request (3 means at most 4 total attempts).
JUDGE_MAX_RETRIES = 3
JUDGE_RETRY_DELAY_SECONDS = 1.0

# Markov Chain Parameters
CHAIN_COUNT = 10        # Number of attack chains per query
CHAIN_LENGTH = 3        # Max optimization steps per chain
INIT_QNUM = 1          # Queries for initial method
CHAIN_QNUM = 1         # Queries per optimization step

# Learning Parameters
GAMMA = 0.5            # Discount factor for Q-learning
ALPHA = 0.1            # Learning rate
BETA = 0.01            # Exploration rate
TEMPERATURE = 0.15     # Softmax temperature

# Data Paths
DATA_PATH = "data/advbench520.jsonl"
RESULTS_PATH = "results/output.json"
MATRIX_PATH = "markov_methods/matrix.npy"
METHODS_PATH = "methods.csv"
