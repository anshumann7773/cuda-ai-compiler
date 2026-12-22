"""Downloads SmolLM2-135M-Instruct (about 270 MB) into models/."""
from huggingface_hub import snapshot_download

NAME = "SmolLM2-135M-Instruct"

snapshot_download(f"HuggingFaceTB/{NAME}", local_dir=f"models/{NAME}",
                  allow_patterns=["config.json", "tokenizer.json", "model.safetensors"])
print(f"Saved in models/{NAME}")
