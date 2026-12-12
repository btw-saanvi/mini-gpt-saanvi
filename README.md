# mini-gpt-saanvi

A small character-level GPT written from scratch in PyTorch, following Andrej Karpathy's lecture [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).

The project starts with a bigram baseline, then builds a causal self-attention head, multi-head attention, and a full transformer with residual connections, layer norm, feed-forward layers, positional embeddings, and dropout. Both models are trained on the same next-character prediction task so their losses are comparable.

## Dataset

**Tiny Shakespeare** — the same corpus used in the lecture (about 1.1 MB of Shakespeare plays). It is a character-level language modeling dataset with a vocabulary of 65 unique characters. The file lives at `data/input.txt` (sourced from [karpathy/char-rnn](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)).

The text is split 90% train / 10% validation by cutting the corpus in time order (no shuffle), so validation characters were not seen during training.

## Setup

Requires **Python 3.10+** (developed with 3.13) and PyTorch 2.5+.

```bash
git clone https://github.com/btw-saanvi/mini-gpt-saanvi.git
cd mini-gpt-saanvi

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Training uses CUDA automatically when a GPU is available; otherwise it falls back to CPU.

### Train

From the repository root:

```bash
# Bigram baseline (~20s on GPU)
python src/bigram.py

# Full GPT (~10 min on a laptop GPU; longer on CPU)
python src/gpt.py
```

Checkpoints are written to `checkpoints/` (gitignored). Loss curves and samples are written to `results/`.

### Generate

```bash
python src/generate.py --model bigram --prompt "ROMEO:"
python src/generate.py --model gpt --prompt "ROMEO:" --max-tokens 500
```

### Optional: parallel attention check

```bash
python src/compare_attention.py
```

This checks that the fused multi-head class matches the loop-of-heads version (stretch goal).

## Hyperparameters

Shared batching (same for both models):

| Setting | Value |
| --- | --- |
| Batch size | 32 |
| Block size (context) | 128 |
| Eval iterations | 100 |
| Seed | 1337 |

Bigram:

| Setting | Value |
| --- | --- |
| Learning rate | 1e-2 |
| Max iterations | 2000 |
| Eval interval | 200 |

GPT:

| Setting | Value |
| --- | --- |
| Embedding size (`n_embd`) | 192 |
| Number of heads | 6 |
| Number of layers | 4 |
| Dropout | 0.2 |
| Learning rate | 3e-4 |
| Max iterations | 4000 |
| Eval interval | 400 |
| Optimizer | AdamW |

These are a smaller version of the lecture model so a laptop GPU can finish training in a reasonable time while still clearly beating the bigram baseline.

## Results

Final losses after training (device: NVIDIA GeForce RTX 3050):

| Model | Train loss | Val loss | Parameters |
| --- | --- | --- | --- |
| Bigram | 2.4614 | 2.4869 | 4,225 |
| GPT | 1.3845 | 1.5973 | 1,827,137 |

The GPT cuts validation loss by about **0.89** relative to the bigram. Loss logs are in `results/bigram_loss.txt` and `results/gpt_loss.txt`.

### Output

![output](images/output.png)

### Bigram samples

Prompt `"\n"`:

```
CExthy brid owindakis by ble

HAPen bube d e.
S:
O:3 my d?
LUCous:
Wanthar u qur, vet?
F dXENDoate awice my.
```

Prompt `"ROMEO:"`:

```
ROMEO:
Moonth,
MadPre?

WISo myr f-bube!
KENob&y, wardsal thes ghesthidin cour ay aney Iry ts I&ck y ce.
Jonge ton, bemary.
Yof 'sour mend sora anghy t--pond bethe men.
```

The bigram only looks at the previous character, so the text has local letter patterns but almost no word or dialogue structure.

### GPT samples

Prompt `"\n"`:

```
When, God's Bohemides Aufidius Angelo?

BENVOLIO:
Did somethinkes are not me, let the talks be of my love.

KING RICHARD II:
Hath, I deliver from with hee,t set the toble instrickle,
It the dead blace adver time, which sweet to Romeo,
```

Prompt `"ROMEO:"`:

```
ROMEO:
Ay, go. Marshame, and I pray here I she come not.

GLOUCESTER:
A lord.

KING RICHARD III:
Then, you shall be you are to do.

Second Murderer:
Why, a mistress word; worst for you like me to could a
pity of your throng?
```

The GPT invents speaker labels, blank lines, and Shakespeare-ish phrasing. It is still imperfect (invented names, broken grammar), but it is clearly modeling longer context than the bigram.

Full samples: `results/bigram_samples.txt`, `results/gpt_samples.txt`.

## How self-attention works (in my own words)

Each token produces three vectors from learned linear layers:

- a **query** — what this token is looking for
- a **key** — what this token offers for others to match against
- a **value** — the information that will be passed along if someone attends to it

For every pair of positions, we take the dot product of the query at one position with the key at another. That score says how much the first position should listen to the second. We divide by the square root of the head size so the scores stay in a range where softmax is well behaved, then softmax turns the row of scores into weights that sum to one. The output at each position is a weighted sum of the value vectors.

**Why the causal mask is needed.** Language modeling predicts the *next* character. If a token could look at future characters, it would cheat: the answer would already be visible in the context. The causal mask (`torch.tril`) sets attention weights for future positions to `-inf` before the softmax, so those weights become zero. Position `t` can only attend to positions `0 … t`. That forces the model to learn real next-token prediction instead of copying from the future.

Multi-head attention runs several of these heads in parallel (each with its own projections), concatenates their outputs, and projects back to the embedding size so different heads can specialize in different kinds of patterns.

## Project layout

```
mini-gpt-saanvi/
  README.md
  requirements.txt
  .gitignore
  data/input.txt
  src/
    config.py          # hyperparameters and paths
    data.py            # vocab, encode/decode, get_batch
    bigram.py          # baseline model + training
    gpt.py             # transformer + training
    generate.py        # load checkpoint and sample text
    compare_attention.py  # stretch: parallel vs looped heads
  notebooks/
  results/             # loss tables and generated samples
```

Trained `.pt` checkpoints are gitignored (large binary files). Retrain with the commands above, or keep a local `checkpoints/` folder after running the scripts.

## Stretch goals

- **Parallel multi-head attention.** `ParallelMultiHeadAttention` in `gpt.py` treats heads as an extra batch dimension and computes all heads in one matmul. `compare_attention.py` copies weights from the looped version and checks that outputs match (max abs difference ~1e-6) and times both.

## Credits

- Andrej Karpathy, [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- Tiny Shakespeare via [karpathy/char-rnn](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt)
