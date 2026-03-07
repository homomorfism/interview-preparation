# Agentic AI

## What This Does

This project builds a simple **ReAct-style agent** that can use tools (web search, calculator, file reader) to answer complex questions. Instead of just generating text, the agent can reason about what tools to use and take actions step by step.

### What Makes an Agent

A regular LLM call: `question -> answer`
An agent: `question -> think -> use tool -> observe result -> think -> use tool -> ... -> answer`

### Key Concepts

- **ReAct Pattern**: Reasoning + Acting — the LLM alternates between thinking and using tools
- **Tool Calling**: LLMs can output structured function calls instead of plain text
- **Agent Loop**: The orchestrator that runs think -> act -> observe cycles until done
- **Planning**: More advanced agents plan multiple steps before executing

### Types of Agents

| Type | Description | Complexity |
|------|-------------|-----------|
| **ReAct** | Think and act step by step | Simple |
| **Plan-and-Execute** | Plan all steps first, then execute | Medium |
| **Multi-Agent** | Multiple specialized agents collaborate | Complex |

## Setup

```bash
# From the project root
uv sync
export OPENAI_API_KEY="your-key-here"
```

## How to Run

```bash
# Run the agent with a question that requires tool use
python react_agent.py --query "What is 15% of the population of France?"

# Try a question that needs multiple tool calls
python react_agent.py --query "What is the square root of 144 plus the square root of 169?"
```

## Interview Talking Points

- What's the difference between a chain and an agent?
- How do you prevent an agent from getting stuck in an infinite loop?
- When would you use an agent vs a simple chain?
- How do you handle tool errors in an agent loop?
