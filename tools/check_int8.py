"""How much worse does the model predict text with 8-bit weights?

    python tools/check_int8.py [--text FILE] [--target cuda] [--tokens 4096]

Prints the perplexity: roughly, between how many words the model hesitates. Lower is better.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.llm import LanguageModel

MODEL = ROOT / "models/SmolLM2-135M-Instruct"
PIECE = 512         # tokens per piece of text


def predict(model, tokens):
    """Returns the surprise at every token, and the model's own first choice."""
    surprise, choice = [], []
    for start in range(0, len(tokens), PIECE):
        piece = tokens[start:start + PIECE]
        model.reset()
        for token, correct in zip(piece, piece[1:]):
            scores = model.forward([token]).astype(np.float64)
            scores -= scores.max()
            surprise.append(np.log(np.exp(scores).sum()) - scores[correct])
            choice.append(scores.argmax())
    return np.array(surprise), np.array(choice)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--text", nargs="+", default=sorted((ROOT / "docs").glob("*.md")))
    parser.add_argument("--target", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tokens", type=int, default=4096)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    if hasattr(tokenizer, "compile"):           # tokenizers 1.0 and newer
        tokenizer = tokenizer.compile()
    text = "\n".join(Path(p).read_text() for p in args.text)
    tokens = tokenizer.encode(text).ids[:args.tokens]
    before, first_choice = predict(LanguageModel(MODEL, args.target), tokens)
    after, new_choice = predict(LanguageModel(MODEL, args.target, int8=True), tokens)

    print(f"{len(tokens)} tokens")
    print(f"perplexity with the original weights: {np.exp(before.mean()):.2f}")
    print(f"perplexity with 8-bit weights:        {np.exp(after.mean()):.2f}")
    print(f"same first choice:                    {(first_choice == new_choice).mean():.1%}")


if __name__ == "__main__":
    main()
