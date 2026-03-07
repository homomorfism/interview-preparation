"""
Multi-Provider LLM Comparison.

Runs the same prompt through OpenAI, Anthropic, and OpenRouter,
then compares outputs, latency, and approximate cost.
"""

import argparse
import os
import time

from dotenv import load_dotenv

load_dotenv()


def query_openai(prompt: str) -> dict:
    """Query OpenAI GPT-4o-mini."""
    from openai import OpenAI

    client = OpenAI()
    start = time.time()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    latency = time.time() - start
    usage = response.usage
    # GPT-4o-mini pricing: $0.15/1M input, $0.60/1M output
    cost = (usage.prompt_tokens * 0.15 + usage.completion_tokens * 0.60) / 1_000_000

    return {
        "provider": "OpenAI (gpt-4o-mini)",
        "output": response.choices[0].message.content,
        "latency_s": round(latency, 2),
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "est_cost_usd": round(cost, 6),
    }


def query_anthropic(prompt: str) -> dict:
    """Query Anthropic Claude Sonnet."""
    import anthropic

    client = anthropic.Anthropic()
    start = time.time()
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    latency = time.time() - start
    # Claude Sonnet pricing: $3/1M input, $15/1M output
    cost = (response.usage.input_tokens * 3 + response.usage.output_tokens * 15) / 1_000_000

    return {
        "provider": "Anthropic (claude-sonnet)",
        "output": response.content[0].text,
        "latency_s": round(latency, 2),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "est_cost_usd": round(cost, 6),
    }


def query_openrouter(prompt: str) -> dict:
    """Query OpenRouter — access any model via OpenAI-compatible API."""
    from openai import OpenAI

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.environ["OPENROUTER_API_KEY"],
    )
    model = "mistralai/mistral-7b-instruct"
    start = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    latency = time.time() - start
    usage = response.usage
    # Mistral 7B on OpenRouter: ~$0.07/1M input, $0.07/1M output
    cost = (usage.prompt_tokens * 0.07 + usage.completion_tokens * 0.07) / 1_000_000

    return {
        "provider": f"OpenRouter ({model})",
        "output": response.choices[0].message.content,
        "latency_s": round(latency, 2),
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "est_cost_usd": round(cost, 6),
    }


PROVIDERS = [
    ("OPENAI_API_KEY", "OpenAI", query_openai),
    ("ANTHROPIC_API_KEY", "Anthropic", query_anthropic),
    ("OPENROUTER_API_KEY", "OpenRouter", query_openrouter),
]


def main():
    parser = argparse.ArgumentParser(description="Compare LLM providers")
    parser.add_argument("--prompt", required=True, help="Prompt to send to all providers")
    args = parser.parse_args()

    print(f"Prompt: {args.prompt}\n")
    print("=" * 70)

    results = []
    for env_var, name, query_fn in PROVIDERS:
        if not os.environ.get(env_var):
            print(f"\n[{name}] Skipped — {env_var} not set")
            continue

        print(f"\n[{name}] Querying...")
        try:
            result = query_fn(args.prompt)
            results.append(result)
            print(f"  Latency: {result['latency_s']}s")
            print(f"  Tokens:  {result['input_tokens']} in / {result['output_tokens']} out")
            print(f"  Cost:    ${result['est_cost_usd']}")
            print(f"  Output:  {result['output'][:300]}...")
        except Exception as e:
            print(f"  Error: {e}")

    if len(results) > 1:
        print("\n" + "=" * 70)
        print("COMPARISON SUMMARY")
        print("=" * 70)
        fastest = min(results, key=lambda r: r["latency_s"])
        cheapest = min(results, key=lambda r: r["est_cost_usd"])
        print(f"  Fastest:  {fastest['provider']} ({fastest['latency_s']}s)")
        print(f"  Cheapest: {cheapest['provider']} (${cheapest['est_cost_usd']})")


if __name__ == "__main__":
    main()
