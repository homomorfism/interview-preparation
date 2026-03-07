# Multiple LLM Providers

## What This Does

This project runs the same prompt through multiple LLM providers (OpenAI, Anthropic, OpenRouter) and compares their outputs, latency, and cost. Understanding provider differences is essential for making informed architecture decisions.

### Provider Comparison

| Provider | Key Models | Strengths |
|----------|-----------|-----------|
| **OpenAI** | GPT-4o, GPT-4o-mini | Best ecosystem, function calling, JSON mode |
| **Anthropic** | Claude Opus 4.6, Claude Sonnet 4.6 | Long context (200K), safety, detailed analysis |
| **OpenRouter** | Any model (Mistral, Llama, Gemini, etc.) | Single API for 100+ models, OpenAI-compatible |

### When to Choose Which

- **OpenAI**: Default choice, best tooling ecosystem, widest adoption
- **Anthropic**: Long documents, nuanced analysis, when you need careful reasoning
- **OpenRouter**: Access many models through one API, great for comparison and fallback

## Setup

```bash
# From the project root
uv sync

export OPENAI_API_KEY="your-key-here"
export ANTHROPIC_API_KEY="your-key-here"
export OPENROUTER_API_KEY="your-key-here"
```

You can run the script with just one or two providers — it gracefully skips any missing API keys.

## How to Run

```bash
# Compare all providers on a prompt
python compare_providers.py --prompt "Explain what a vector database is in 3 sentences."

# Compare with a custom prompt
python compare_providers.py --prompt "Summarize the pros and cons of microservices architecture."
```

## Interview Talking Points

- When would you choose Claude over GPT-4, or vice versa?
- How do you handle provider-agnostic code so you can swap models easily?
- What's the cost/quality trade-off between GPT-4o and GPT-4o-mini?
- How would you handle rate limits and fallback between providers in production?
