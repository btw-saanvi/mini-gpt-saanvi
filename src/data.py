"""Character-level data pipeline for the mini GPT.

Reads a text file, builds a vocabulary of individual characters, and
serves random blocks of tokens whose targets are shifted one step ahead.
"""

import torch

from config import DATA_PATH, batch_size, block_size, device


def load_text(path=DATA_PATH):
    """Read the training corpus as a single string."""
    return path.read_text(encoding="utf-8")


def build_vocab(text):
    """Map every character that appears in the text to an integer id.

    Returns the sorted character list, stoi (char -> id), and itos (id -> char).
    Sorting keeps the ids stable across runs.
    """
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos


def encode(text, stoi):
    """Turn a string into a list of character ids."""
    return [stoi[ch] for ch in text]


def decode(ids, itos):
    """Turn character ids back into a string."""
    return "".join(itos[int(i)] for i in ids)


def train_val_split(ids, train_frac=0.9):
    """Hold out the last slice of the corpus for validation.

    The split is a cut in time order, not a shuffle, so validation text
    is characters the model did not see during training.
    """
    data = torch.tensor(ids, dtype=torch.long)
    cut = int(train_frac * len(data))
    return data[:cut], data[cut:]


def get_batch(split, train_data, val_data, batch_size=batch_size, block_size=block_size, device=device):
    """Sample a batch of (input, target) blocks.

    For a block x of length `block_size`, the target y is the same
    characters shifted one position to the right. Position t in x should
    predict position t in y, which is the next character.
    """
    data = train_data if split == "train" else val_data
    # Leave one extra character so every input position has a target.
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


def prepare_data(path=DATA_PATH):
    """Load the corpus and return everything the training loops need."""
    text = load_text(path)
    chars, stoi, itos = build_vocab(text)
    train_data, val_data = train_val_split(encode(text, stoi))
    return {
        "text": text,
        "chars": chars,
        "stoi": stoi,
        "itos": itos,
        "vocab_size": len(chars),
        "train_data": train_data,
        "val_data": val_data,
    }


if __name__ == "__main__":
    bundle = prepare_data()
    x, y = get_batch("train", bundle["train_data"], bundle["val_data"])
    print(f"characters: {bundle['vocab_size']}")
    print(f"train tokens: {len(bundle['train_data'])}")
    print(f"val tokens: {len(bundle['val_data'])}")
    print(f"batch x: {tuple(x.shape)}  y: {tuple(y.shape)}")
    print("first input row :", decode(x[0].tolist(), bundle["itos"])[:80])
    print("first target row:", decode(y[0].tolist(), bundle["itos"])[:80])
