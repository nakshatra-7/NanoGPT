# Overview
A custom GPT-style language model trained from scratch, implementing the GPT-2 (124M) architecture with Tier-1 and partial Tier-2 enhancements inspired by modern LLM design. This project focuses on improving stability, efficiency, and representational quality while maintaining a minimal and understandable codebase.

The model was trained on a large-scale dataset that cannot be uploaded to this repository due to its size. This repository provides a modular and fully configurable GPT architecture trained from scratch. It follows the GPT-2 decoder-only design while introducing several improvements that align with contemporary LLMs. The project is intended to be a practical and educational implementation demonstrating how modern transformer models are built, trained, and evaluated.

---

# Architecture Summary
The model architecture is derived from the GPT-2 124M configuration, with several enhancements improving stability, training efficiency, and expressive power.

## Core Architectural Improvements
- Rotary Positional Embeddings (RoPE)
- Pre-LayerNorm architecture with RMSNorm
- SwiGLU activation in feed-forward networks
- Mixed-precision training (fp16/bf16)
- Gradient checkpointing for reduced VRAM usage
- Custom tokenizer trained using SentencePiece/BPE

## Advanced Attention and Optimization Features
- Multi-Query Attention (MQA)
- FlashAttention integration when supported by hardware
- Flexible sampling options: top-k, top-p, temperature
- Modular design allowing ablations, profiling, and experimentation

## Fine-Tuning and Adaptation
- Support for LoRA adapters for parameter-efficient fine-tuning
- Modular block structure for injecting custom layers or variants

---

# Repository Structure
```bash
nakshatra-7/
├── .vscode/                 # VS Code project settings
├── __pycache__/             # Python cache files
├── .DS_Store                # macOS metadata file
├── .gitignore               # Git ignore rules
├── fineweb.py               # Dataset preprocessing and formatting pipeline
├── hellaswag.py             # HellaSwag benchmark evaluation script
├── input.txt                # Small sample dataset for testing
├── play.ipynb               # Notebook for inference, sampling, and debugging
├── train_ngpt.py            # Main training script implementing the GPT architecture
└── README.md                # Project documentation
```

---

# Training
Training is performed using the `train_ngpt.py` script. All key hyperparameters — model depth, number of heads, embedding size, learning rate schedule, tokenizer settings, and dataset paths — can be modified directly inside the script.

Example:
```bash
python train_ngpt.py \
    --batch_size 8 \
    --lr 3e-4 \
    --n_layer 12 \
    --n_head 12 \
    --n_embd 768
```
# Evaluation

Evaluation is supported through:

  -play.ipynb for inference, sampling, and debugging

  -hellaswag.py for HellaSwag benchmark evaluation

# Dataset

The primary training dataset (processed using fineweb.py) is large and cannot be uploaded to GitHub.
A small example dataset (input.txt) is included for quick tests.

# Future Work

  -Scaling model depth and width
  -Training on larger and more diverse datasets
  
  -Exporting ONNX/TensorRT inference runtimes
  
  -Quantized inference (INT8, FP8)
  
  -Additional evaluation benchmarksmes
  
  -Quantized inference (INT8, FP8)
  
  -Additional evaluation benchmarks
