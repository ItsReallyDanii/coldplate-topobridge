# AGENTS.md

Instructions for automated agents and contributors working in `coldplate-topobridge`.

## Repository Guardrails

- Preserve deterministic output hashes and existing runtime behavior.
- Preserve the `AMBIGUOUS` pilot framing and claim boundaries documented in `CLAUDE.md` and `CLAIM_TIERS.md`.
- Do not disable lint rules, add broad `# noqa` suppressions, or skip pre-commit hooks to make checks pass.
- Lint and formatting checks are scoped to `src/` and `tests/` (experimental scripts in `experiments/` and `scripts/` are out of scope).

## Local Environment Setup

Install the package with development dependencies (including `pytest`, `ruff`, and `pre-commit`):

```bash
pip install -e ".[dev]"
```

Install the local pre-commit hooks:

```bash
pre-commit install
```

## Verification Commands

Run these commands locally before committing or opening a pull request:

```bash
# Lint src/ and tests/
ruff check src tests

# Check formatting across src/ and tests/
ruff format --check src tests

# Run all configured pre-commit hooks
pre-commit run --all-files

# Run the test suite
pytest
```
