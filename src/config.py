"""Hyperparameters and paths shared by training and generation.

The numbers are a smaller version of the model from Karpathy's lecture so
the run fits on a laptop GPU (or a CPU, more slowly) and still beats the
bigram baseline.
"""

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "input.txt"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

# Same batching for the bigram baseline and the transformer, so the
# train/val losses are measured on the same next-character task.
batch_size = 32
block_size = 128
eval_iters = 100
seed = 1337

# Bigram baseline. A plain lookup table converges with a higher learning rate.
bigram_learning_rate = 1e-2
bigram_max_iters = 2000
bigram_eval_interval = 200

# Character-level GPT.
n_embd = 192
n_head = 6
n_layer = 4
dropout = 0.2
learning_rate = 3e-4
max_iters = 4000
eval_interval = 400

device = "cuda" if torch.cuda.is_available() else "cpu"
