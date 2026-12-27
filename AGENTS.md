# AGENTS.md

Instructions for developers and coding agents working in `coldplate-topobridge`.

## Local Setup and CI Verification

Run the following commands from the repository root before pushing changes. These match the checks enforced by `.github/workflows/ci.yml` on pull requests and pushes to `main` (Python 3.11+):

```bash
# Install the package and dev dependencies in editable mode
pip install -e ".[dev]"

# Run the full test suite with coverage output
pytest --cov=topobridge

# Validate repo_librarian/catalog.jsonl against repo_librarian/catalog.schema.json
python repo_librarian/check_in.py validate
```

All commands must exit with status `0`. Do not skip or weaken existing tests in `tests/` or catalog validation checks in `repo_librarian/check_in.py`.

## Project Guardrails and Workflows

- See `CLAUDE.md` and `.agent/GUARDRAILS.md` for claim-tier and scope guardrails.
- See `.agent/WORKFLOWS.md` for bridge CLI usage and artifact validation workflows.
