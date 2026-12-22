"""Generates notebooks/colab.ipynb, so the notebook can be reviewed as plain text."""
import json
from pathlib import Path

REPO = "https://github.com/anshumann7773/cuda-ai-compiler"
FLUID = "https://github.com/anshumann7773/gpu-fluid-sim"
ENGINE = "https://github.com/anshumann7773/cuda-llm-engine"

CELLS = [
    ("markdown", f"""# CUDA AI compiler: run it on a free GPU

1. Menu **Runtime > Change runtime type**, choose **T4 GPU**, save.
2. Menu **Runtime > Run all**.

Everything runs top to bottom without input, and stops with an error if a check fails.
Code and explanations: {REPO}"""),
    ("markdown", "## 1. Get the code and the language model"),
    ("code", f"""%%bash
set -e
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || {{ echo "No GPU: choose a T4 GPU runtime first"; exit 1; }}
cd /content
rm -rf cuda-ai-compiler gpu-fluid-sim cuda-llm-engine
git clone -q --depth 1 {REPO}
git clone -q --depth 1 {FLUID}
git clone -q --depth 1 {ENGINE}
cd cuda-ai-compiler
git log -1 --format='version %h, %cd'
pip install -q -r requirements.txt
python tools/download_model.py"""),
    ("markdown", "## 2. Check everything against PyTorch and NumPy"),
    ("code", """%%bash
set -e
cd /content/cuda-ai-compiler
python -m pytest -q"""),
    ("markdown", "## 3. Compile the language model and ask it a question"),
    ("code", """%%bash
set -e
cd /content/cuda-ai-compiler
python generate.py "What is gravity?" --target cuda"""),
    ("markdown", "## 4. Measure what each optimisation brings, next to PyTorch"),
    ("code", """%%bash
set -e
cd /content/cuda-ai-compiler
python benchmark.py --target cuda --profile --fluid ../gpu-fluid-sim
cat results/benchmark_cuda.json"""),
    ("markdown", "## 5. The same language model with the kernels of cuda-llm-engine"),
    ("code", """%%bash
set -e
cd /content/cuda-llm-engine
ln -sfn /content/cuda-ai-compiler/models models
python tools/export_model.py models/SmolLM2-135M-Instruct
make cuda
python benchmark.py --engine cuda"""),
]


def main():
    cells = []
    for number, (kind, text) in enumerate(CELLS):
        cell = {"cell_type": kind, "id": f"cell-{number}", "metadata": {},
                "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target = Path(__file__).resolve().parent.parent / "notebooks/colab.ipynb"
    target.write_text(json.dumps(notebook, indent=1) + "\n")


if __name__ == "__main__":
    main()
