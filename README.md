# AI Engineer Interview Preparation

Hands-on projects covering key topics for AI/ML engineer interviews. Each directory contains a README explaining the concept, working code, and instructions to run it.

## Topics

| # | Topic | Priority | Directory |
|---|-------|----------|-----------|
| 1 | RAG (Retrieval-Augmented Generation) | High | `01-rag/` |
| 2 | LangChain & LlamaIndex | High | `02-langchain-llamaindex/` |
| 3 | LLM Evaluation & A/B Testing | High | `03-llm-evaluation/` |
| 4 | OCR & Document Understanding | Medium | `04-ocr-document-understanding/` |
| 5 | Multiple LLM Providers | Medium | `05-multiple-llm-providers/` |
| 6 | Open-Source Models (Llama, Mistral) | Medium | `06-open-source-models/` |
| 7 | CI/CD for ML | Lower | `07-cicd-for-ml/` |
| 8 | Agentic AI | Lower | `08-agentic-ai/` |

## Quick Start

```bash
# Install brew dependencies
brew install tesseract ollama

# Install Python dependencies (all topics)
uv sync

# Set API keys
export OPENAI_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"  # optional
export OPENROUTER_API_KEY="your-key"  # optional

# For open-source models (topic 06)
ollama serve && ollama pull llama3.2
```

Then `cd` into any topic directory and follow its README.
