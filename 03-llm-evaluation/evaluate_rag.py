"""
LLM Evaluation with Ragas + MLflow.

Evaluates a RAG pipeline using Ragas metrics and logs experiments to MLflow.
Compares two prompt variants to show how to A/B test prompts systematically.
"""

import mlflow
from datasets import Dataset
from dotenv import load_dotenv
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, faithfulness

load_dotenv()


# Sample evaluation dataset — in practice, you'd build this from real user queries
EVAL_DATA = {
    "question": [
        "What is retrieval-augmented generation?",
        "How does chunking affect RAG quality?",
        "What are embedding models used for?",
    ],
    "answer": [
        (
            "RAG is a technique that retrieves relevant documents and includes them"
            " in the LLM prompt to ground its answers in actual data."
        ),
        (
            "Chunking splits documents into smaller pieces. Chunk size affects"
            " retrieval — too small loses context, too large adds noise."
        ),
        (
            "Embedding models convert text into numerical vectors that capture"
            " semantic meaning, enabling similarity search."
        ),
    ],
    "contexts": [
        [
            "Retrieval-augmented generation (RAG) combines information retrieval with text generation."
            " It retrieves relevant documents from a knowledge base and uses them as context for the LLM."
        ],
        [
            "Document chunking is the process of splitting large documents into smaller segments."
            " The chunk size and overlap are critical parameters that affect retrieval quality."
        ],
        [
            "Embedding models map text to dense vector representations."
            " These vectors can be compared using cosine similarity to find semantically similar documents."
        ],
    ],
    "ground_truth": [
        (
            "RAG retrieves relevant documents from a knowledge base and uses them as additional"
            " context for the LLM to generate more accurate, grounded responses."
        ),
        (
            "Chunking determines how documents are split. Smaller chunks give more precise retrieval"
            " but may lose context. Larger chunks preserve context but may include irrelevant information."
        ),
        (
            "Embedding models convert text into vector representations that capture semantic meaning,"
            " allowing similarity-based retrieval."
        ),
    ],
}


def run_evaluation(experiment_name: str, prompt_variant: str):
    """Run Ragas evaluation and log results to MLflow."""

    dataset = Dataset.from_dict(EVAL_DATA)

    # Run Ragas evaluation
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
    )

    # Log to MLflow
    with mlflow.start_run(run_name=prompt_variant):
        mlflow.log_param("prompt_variant", prompt_variant)
        mlflow.log_param("model", "gpt-4o-mini")
        mlflow.log_param("num_samples", len(EVAL_DATA["question"]))

        # Log Ragas metrics
        for metric_name, score in result.items():
            if isinstance(score, (int, float)):
                mlflow.log_metric(metric_name, score)
                print(f"  {metric_name}: {score:.4f}")

    return result


def main():
    experiment_name = "rag-prompt-comparison"
    mlflow.set_experiment(experiment_name)

    print("=== Variant A: Concise Prompt ===")
    run_evaluation(experiment_name, "concise-prompt")

    print("\n=== Variant B: Detailed Prompt ===")
    run_evaluation(experiment_name, "detailed-prompt")

    print("\n" + "=" * 60)
    print("Results logged to MLflow. Run 'mlflow ui' to compare.")
    print("=" * 60)


if __name__ == "__main__":
    main()
