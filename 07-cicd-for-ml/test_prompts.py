"""
Prompt Regression Tests.

These tests ensure that prompt changes don't break expected behavior.
Run with: pytest test_prompts.py -v
"""

import json
import os

import pytest
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()
MODEL = "gpt-4o-mini"


def call_llm(system_prompt: str, user_input: str) -> str:
    """Helper to call the LLM with a system prompt and user input."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        temperature=0,
    )
    return response.choices[0].message.content


# --- Prompt Loading ---


def load_prompt(name: str) -> str:
    """Load a versioned prompt from the prompts/ directory."""
    path = os.path.join(os.path.dirname(__file__), "prompts", f"{name}.txt")
    with open(path) as f:
        return f.read()


# --- Golden Test Cases ---

SUMMARIZE_TESTS = [
    {
        "input": """
        Python 3.12 was released in October 2023. It includes significant performance
        improvements, with some benchmarks showing 5% faster execution. The release also
        introduces a new type parameter syntax for generic classes and functions. Additionally,
        improved error messages make debugging easier for developers of all skill levels.
        """,
        "must_contain": ["python", "performance"],
        "format_check": lambda output: output.count("- ") >= 3 or output.count("* ") >= 3,
    },
    {
        "input": """
        Remote work has become increasingly common since 2020. Studies show that 60% of
        workers prefer hybrid arrangements. Companies report mixed results on productivity,
        with some seeing improvements and others noting collaboration challenges.
        """,
        "must_contain": ["remote", "work"],
        "format_check": lambda output: output.count("- ") >= 3 or output.count("* ") >= 3,
    },
]


# --- Tests ---


class TestSummarizePrompt:
    """Regression tests for the summarize prompt."""

    @pytest.fixture(scope="class")
    def prompt(self):
        return load_prompt("summarize_v1")

    @pytest.mark.parametrize("test_case", SUMMARIZE_TESTS, ids=["python-release", "remote-work"])
    def test_contains_key_info(self, prompt, test_case):
        """Output should contain key information from the input."""
        output = call_llm(prompt, test_case["input"])
        output_lower = output.lower()
        for keyword in test_case["must_contain"]:
            assert keyword.lower() in output_lower, f"Expected '{keyword}' in output: {output}"

    @pytest.mark.parametrize("test_case", SUMMARIZE_TESTS, ids=["python-release", "remote-work"])
    def test_bullet_format(self, prompt, test_case):
        """Output should be formatted as bullet points."""
        output = call_llm(prompt, test_case["input"])
        assert test_case["format_check"](output), f"Expected bullet points in output: {output}"

    def test_output_length(self, prompt):
        """Output should be concise (under 500 chars for a summary)."""
        output = call_llm(prompt, SUMMARIZE_TESTS[0]["input"])
        assert len(output) < 500, f"Output too long ({len(output)} chars): {output[:200]}..."


class TestJSONExtraction:
    """Test that the LLM can reliably produce valid JSON."""

    EXTRACT_PROMPT = 'Extract the person\'s name and age from the text. Return JSON: {"name": str, "age": int}'

    def test_valid_json(self):
        output = call_llm(self.EXTRACT_PROMPT, "John Smith is 35 years old and lives in NYC.")
        data = json.loads(output)
        assert "name" in data
        assert "age" in data

    def test_correct_extraction(self):
        output = call_llm(self.EXTRACT_PROMPT, "Maria Garcia, age 28, works as an engineer.")
        data = json.loads(output)
        assert data["name"] == "Maria Garcia"
        assert data["age"] == 28
