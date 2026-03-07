# CI/CD for ML

## What This Does

This project demonstrates CI/CD practices specific to ML/LLM applications: prompt versioning, regression testing for prompts, and automated quality checks. It includes a GitHub Actions workflow and a local test suite.

### What's Different About ML CI/CD

Traditional CI/CD tests code logic. ML CI/CD also needs to:
- **Version prompts** — Track prompt changes like code changes
- **Regression test prompts** — Ensure a prompt update doesn't break existing behavior
- **Monitor quality metrics** — Automated checks that outputs meet quality thresholds
- **Version models** — Track which model version is deployed

### Key Practices

1. **Prompt Versioning**: Store prompts in version-controlled files, not inline strings
2. **Golden Test Sets**: Curated question/expected-answer pairs that must pass on every change
3. **Assertion-Based Testing**: Check LLM outputs for required content, format, and constraints
4. **Cost Guards**: CI checks that prevent accidentally using expensive models

## Setup

```bash
# From the project root
uv sync
export OPENAI_API_KEY="your-key-here"
```

## How to Run

```bash
# Run the prompt regression tests locally
pytest test_prompts.py -v

# Run with cost estimation
pytest test_prompts.py -v --tb=short
```

The `github_actions.yml` file is a reference — copy it to `.github/workflows/` to enable CI.

## Interview Talking Points

- How would you prevent a bad prompt from reaching production?
- What's your strategy for versioning prompts?
- How do you balance test coverage with API costs in CI?
- How would you set up monitoring for LLM output quality in production?
