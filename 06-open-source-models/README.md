# Open-Source Models (Llama, Mistral)

## What This Does

This project runs open-source LLMs locally using **Ollama** and shows how to swap them into a LangChain application with a one-line change. This demonstrates provider-agnostic thinking — a key skill for AI engineers.

### Why Open-Source Models Matter

- **Cost**: No per-token API costs after setup
- **Privacy**: Data never leaves your machine
- **Customization**: Can fine-tune with LoRA/QLoRA for your specific use case
- **Latency**: No network round-trip (but inference is slower without a GPU)

### Key Models

| Model | Parameters | Strengths |
|-------|-----------|-----------|
| **Llama 3** | 8B, 70B | Meta's flagship, strong general performance |
| **Mistral** | 7B | Fast, efficient, good for its size |
| **Phi-3** | 3.8B | Microsoft, surprisingly capable for its size |
| **Gemma 2** | 9B, 27B | Google, good instruction following |

### Fine-Tuning Concepts

- **LoRA** (Low-Rank Adaptation): Trains small adapter layers instead of all parameters
- **QLoRA**: LoRA + 4-bit quantization — fine-tune a 70B model on a single GPU
- **When to fine-tune**: When prompt engineering isn't enough and you have domain-specific data

## Setup

```bash
# Install Ollama (macOS)
brew install ollama

# Start Ollama server
ollama serve

# Pull a model (in a separate terminal)
ollama pull llama3.2
ollama pull mistral

# From the project root
uv sync
```

## How to Run

```bash
# Chat with a local model
python local_llm.py --model llama3.2

# Compare local model vs OpenAI on the same prompt
python local_llm.py --model llama3.2 --compare-openai

# Try different models
python local_llm.py --model mistral
```

## Interview Talking Points

- When would you use an open-source model vs a commercial API?
- What's the trade-off between model size and quality?
- How does quantization affect model quality?
- Explain LoRA/QLoRA at a high level — when would you fine-tune?
