"""Ask the compiled language model a question:  python generate.py "What is gravity?" """
import argparse
import time
from pathlib import Path

from tokenizers import Tokenizer

from models.llm import LanguageModel

CHAT = "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--target", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--model", default="models/SmolLM2-135M-Instruct")
    parser.add_argument("--int8", action="store_true", help="weights in 8 bits: faster, but rounded")
    parser.add_argument("--tokens", type=int, default=100)
    args = parser.parse_args()
    folder = Path(args.model)
    if not (folder / "model.safetensors").exists():
        parser.error(f"no model in {folder}. Run: python tools/download_model.py")

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if hasattr(tokenizer, "compile"):           # tokenizers 1.0 and newer
        tokenizer = tokenizer.compile()
    start = time.perf_counter()
    model = LanguageModel(folder, args.target, int8=args.int8)
    print(f"[compiled into {len(model.program.kernels)} kernels in {time.perf_counter() - start:.1f} s]\n")

    answer, shown = [], ""
    start = time.perf_counter()
    prompt = tokenizer.encode(CHAT.format(prompt=args.prompt)).ids
    for token in model.generate(prompt, args.tokens):
        answer.append(token)
        text = tokenizer.decode(answer)
        if not text.endswith("\ufffd"):         # wait for the rest of a split character
            print(text[len(shown):], end="", flush=True)
            shown = text
    seconds = time.perf_counter() - start
    print(f"\n\n[{len(answer)} tokens, {len(answer) / seconds:.0f} per second]")


if __name__ == "__main__":
    main()
