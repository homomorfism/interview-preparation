"""
Simple ReAct Agent from scratch using OpenAI function calling.

Demonstrates:
- Tool definitions for the LLM
- The agent loop (think -> act -> observe -> repeat)
- How function calling works under the hood
"""

import argparse
import json
import math

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

# --- Tool Definitions ---

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a mathematical expression. Supports basic arithmetic, sqrt, pow, etc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression to evaluate, e.g. '2 + 2', 'sqrt(144)', '15 * 0.01 * 67000000'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_fact",
            "description": "Look up a factual piece of information. Use for questions about real-world data.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The factual question to look up",
                    }
                },
                "required": ["query"],
            },
        },
    },
]

# --- Tool Implementations ---

FACT_DB = {
    "population of france": "The population of France is approximately 68 million (2024).",
    "population of germany": "The population of Germany is approximately 84 million (2024).",
    "capital of japan": "The capital of Japan is Tokyo.",
    "speed of light": "The speed of light is approximately 299,792,458 meters per second.",
}


def calculator(expression: str) -> str:
    """Safely evaluate a math expression."""
    allowed_names = {"sqrt": math.sqrt, "pow": pow, "abs": abs, "round": round, "pi": math.pi}
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


def lookup_fact(query: str) -> str:
    """Look up a fact from our simple database."""
    query_lower = query.lower()
    for key, value in FACT_DB.items():
        if key in query_lower:
            return value
    return f"No information found for: {query}. Available topics: {', '.join(FACT_DB.keys())}"


TOOL_FUNCTIONS = {
    "calculator": lambda args: calculator(args["expression"]),
    "lookup_fact": lambda args: lookup_fact(args["query"]),
}

# --- Agent Loop ---

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools. Use the tools when needed to answer questions"
    " accurately. Think step by step about what information you need and which tools to use."
)

MAX_ITERATIONS = 5


def run_agent(query: str) -> str:
    """Run the ReAct agent loop."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": query},
    ]

    for i in range(MAX_ITERATIONS):
        print(f"\n--- Iteration {i + 1} ---")

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0,
        )

        message = response.choices[0].message

        # If the model wants to call tools
        if message.tool_calls:
            messages.append(message)

            for tool_call in message.tool_calls:
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)

                print(f"  Tool: {fn_name}({fn_args})")
                result = TOOL_FUNCTIONS[fn_name](fn_args)
                print(f"  Result: {result}")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )
        else:
            # Model is done — return the final answer
            print("  Final answer generated.")
            return message.content

    return "Agent reached maximum iterations without a final answer."


def main():
    parser = argparse.ArgumentParser(description="ReAct Agent with tool calling")
    parser.add_argument("--query", required=True, help="Question to answer")
    args = parser.parse_args()

    print(f"Query: {args.query}")
    answer = run_agent(args.query)
    print(f"\n{'=' * 60}")
    print(f"ANSWER: {answer}")


if __name__ == "__main__":
    main()
