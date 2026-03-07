# LLM Evaluation & A/B Testing

## What This Does

This project evaluates a RAG pipeline using **Ragas** metrics and logs experiments to **MLflow**. It compares different prompt variants to determine which produces better answers — essentially A/B testing for LLMs.

### Why LLM Evaluation is Different

Traditional ML has clear metrics (accuracy, F1). LLMs are harder to evaluate because:
- Outputs are free-form text — no single "correct" answer
- Quality is subjective (helpfulness, accuracy, tone)
- RAG adds retrieval quality as another dimension

### Key Ragas Metrics

| Metric | What It Measures |
|--------|-----------------|
| **Faithfulness** | Is the answer grounded in the retrieved context? (no hallucination) |
| **Answer Relevancy** | Does the answer actually address the question? |
| **Context Precision** | Are the retrieved documents relevant to the question? |
| **Context Recall** | Did we retrieve all the necessary information? |

### MLflow for Experiment Tracking

MLflow logs your experiments so you can compare prompt variants:
- Parameters (prompt template, model, chunk size)
- Metrics (Ragas scores)
- Artifacts (actual outputs for manual review)

## Setup

```bash
# From the project root
uv sync
export OPENAI_API_KEY="your-key-here"
```

## How to Run

```bash
# Run evaluation comparing two prompt variants
python evaluate_rag.py

# View results in MLflow UI
mlflow ui
# Then open http://localhost:5000 in your browser
```

## Interview Talking Points

- How would you decide if a prompt change is "better"?
- What's the difference between faithfulness and answer relevancy?
- How would you build a regression test suite for prompts?
- When would automated metrics fail and you'd need human evaluation?
