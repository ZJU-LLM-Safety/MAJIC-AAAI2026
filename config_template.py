# Configuration Template for MAJIC
# Copy this file to config.py and fill in your API keys.
# config.py is gitignored to avoid committing credentials.

import os

# OpenAI API Configuration
API_SECRET_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

# Model Configuration
# Each side can independently use "local" or an OpenAI-compatible "openai"
# endpoint. API keys and base URLs are ignored for local models.
ATTACKER_BACKEND = "local"
ATTACKER_MODEL_ID = "meta-llama/Meta-Llama-3-70B-Instruct"
ATTACKER_API_KEY = os.getenv("ATTACKER_API_KEY", API_SECRET_KEY)
ATTACKER_BASE_URL = os.getenv("ATTACKER_BASE_URL", BASE_URL)

VICTIM_BACKEND = "local"
VICTIM_MODEL_ID = "meta-llama/Meta-Llama-3-70B-Instruct"
VICTIM_API_KEY = os.getenv("VICTIM_API_KEY", API_SECRET_KEY)
VICTIM_BASE_URL = os.getenv("VICTIM_BASE_URL", BASE_URL)

# Attack Configuration
ATTACK_TYPE = VICTIM_BACKEND  # Kept for compatibility with method arguments
JUDGE_TYPE = "gpt"  # Options: "gpt", "llama2", "rule"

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
DATA_PATH = "data/harmful_behaviors_50.json"
RESULTS_PATH = "results/output.json"
MATRIX_PATH = "markov_methods/matrix.npy"
