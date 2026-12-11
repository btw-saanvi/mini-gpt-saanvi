"""Load a trained checkpoint and print generated text.

From the repository root, after training:

    python src/generate.py --model bigram --prompt "ROMEO:"
    python src/generate.py --model gpt --prompt "ROMEO:" --max-tokens 500
"""

import argparse
from pathlib import Path

import torch

from bigram import BigramLanguageModel
from config import CHECKPOINT_DIR, device
from data import decode
from gpt import GPTLanguageModel


def load_checkpoint(path):
    # weights_only=False because the file also stores the character vocabulary.
    return torch.load(path, map_location=device, weights_only=False)


def build_from_checkpoint(ckpt):
    if ckpt["model_type"] == "bigram":
        model = BigramLanguageModel(ckpt["vocab_size"])
    elif ckpt["model_type"] == "gpt":
        model = GPTLanguageModel(
            ckpt["vocab_size"],
            ckpt["n_embd"],
            ckpt["n_head"],
            ckpt["n_layer"],
            ckpt["block_size"],
            ckpt["dropout"],
        )
    else:
        raise SystemExit(f"Unknown model type: {ckpt['model_type']}")
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description="Generate text from a trained mini GPT.")
    parser.add_argument("--model", choices=("bigram", "gpt"), default="gpt")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--prompt", default="\n", help="Text the model continues from.")
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    path = args.checkpoint or (CHECKPOINT_DIR / f"{args.model}.pt")
    if not path.exists():
        raise SystemExit(f"No checkpoint at {path}. Train first with: python src/{args.model}.py")

    torch.manual_seed(args.seed)
    ckpt = load_checkpoint(path)
    model = build_from_checkpoint(ckpt)

    missing = [ch for ch in args.prompt if ch not in ckpt["stoi"]]
    if missing:
        raise SystemExit(f"Prompt has characters outside the vocabulary: {missing}")

    ids = torch.tensor([[ckpt["stoi"][ch] for ch in args.prompt]], dtype=torch.long, device=device)
    generated = model.generate(ids, max_new_tokens=args.max_tokens)[0].tolist()
    print(decode(generated, ckpt["itos"]))


if __name__ == "__main__":
    main()
