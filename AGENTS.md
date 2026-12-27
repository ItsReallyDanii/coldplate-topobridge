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

# Verify local alignment between .github/rulesets/main.json and .github/workflows/ci.yml
./scripts/sync_main_ruleset.sh --check-local
```

All commands must exit with status `0`. Do not skip or weaken existing tests in `tests/` or catalog validation checks in `repo_librarian/check_in.py`.

## Merge Gate and Branch Ruleset

- Merges to `main` are gated by the strict GitHub branch ruleset defined in `.github/rulesets/main.json`: pull requests are required, force pushes and branch deletion are blocked, and the required CI status check `Test and Validate Catalog` must report `success` before merging.
- Strict up-to-date branch enforcement (`strict_required_status_checks_policy: true`) is enabled: if `main` advances while a pull request is open, update the PR branch against `main` and wait for `Test and Validate Catalog` to pass on the updated head before merging (or enable GitHub auto-merge so GitHub lands the PR automatically once checks pass).
- Repository admins can apply the declarative ruleset, enable GitHub auto-merge, and audit live `rules/branches/main` drift using an authenticated `gh` CLI session:

```bash
./scripts/sync_main_ruleset.sh --apply
./scripts/sync_main_ruleset.sh --check
```

## Project Guardrails and Workflows

- See `CLAUDE.md` and `.agent/GUARDRAILS.md` for claim-tier and scope guardrails.
- See `.agent/WORKFLOWS.md` for bridge CLI usage and artifact validation workflows.
