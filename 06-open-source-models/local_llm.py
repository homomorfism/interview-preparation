"""
Local LLM with Ollama + LangChain.

Demonstrates running open-source models locally and swapping them
into a LangChain application with minimal code changes.
"""

import argparse
import time

from dotenv import load_dotenv
from langchain_community.llms import Ollama

load_dotenv()


TEST_PROMPTS = [
    "Explain what a REST API is in 2 sentences.",
    "Write a Python function to check if a string is a palindrome.",
    "What are the pros and cons of microservices vs monoliths?",
]


def query_local(model: str, prompt: str) -> dict:
    """Query a local Ollama model."""
    llm = Ollama(model=model)
    start = time.time()
    response = llm.invoke(prompt)
    latency = time.time() - start
    return {"output": response, "latency_s": round(latency, 2)}


def query_openai(prompt: str) -> dict:
    """Query OpenAI for comparison."""
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    start = time.time()
    response = llm.invoke(prompt)
    latency = time.time() - start
    return {"output": response.content, "latency_s": round(latency, 2)}


def main():
    parser = argparse.ArgumentParser(description="Run local LLMs with Ollama")
    parser.add_argument("--model", default="llama3.2", help="Ollama model name")
    parser.add_argument("--compare-openai", action="store_true", help="Also run through OpenAI for comparison")
    parser.add_argument("--prompt", help="Custom prompt (otherwise uses test prompts)")
    args = parser.parse_args()

    prompts = [args.prompt] if args.prompt else TEST_PROMPTS

    for prompt in prompts:
        print(f"\n{'=' * 60}")
        print(f"PROMPT: {prompt}")
        print("=" * 60)

        # Local model
        print(f"\n[{args.model} (local)]")
        local_result = query_local(args.model, prompt)
        print(f"  Latency: {local_result['latency_s']}s")
        print(f"  Output:\n{local_result['output'][:500]}")

        # OpenAI comparison
        if args.compare_openai:
            print("\n[gpt-4o-mini (OpenAI)]")
            openai_result = query_openai(prompt)
            print(f"  Latency: {openai_result['latency_s']}s")
            print(f"  Output:\n{openai_result['output'][:500]}")


if __name__ == "__main__":
    main()
