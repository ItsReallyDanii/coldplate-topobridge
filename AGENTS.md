# AGENTS.md

Instructions for developers, automated agents, and contributors working in `coldplate-topobridge`.

## Repository Guardrails

- Preserve deterministic output hashes and existing runtime behavior.
- Preserve the `AMBIGUOUS` pilot framing and claim boundaries documented in `CLAUDE.md`, `CLAIM_TIERS.md`, and `.agent/GUARDRAILS.md`.
- Do not disable lint rules, add broad `# noqa` suppressions, or skip pre-commit hooks to make checks pass.
- Lint and formatting checks are scoped to `src/` and `tests/` (experimental scripts in `experiments/` and `scripts/` are out of scope).
- See `.agent/WORKFLOWS.md` for bridge CLI usage and artifact validation workflows.

## Local Setup and CI Verification

Install the package with development dependencies (including `pytest`, `ruff`, and `pre-commit`):

```bash
pip install -e ".[dev]"
```

Install the local pre-commit hooks:

```bash
pre-commit install
```

Run the following verification commands from the repository root before committing or pushing changes. The Ruff lint, Ruff format, test, and catalog checks match `.github/workflows/ci.yml` on pull requests and pushes to `main` (Python 3.11+):

```bash
# Lint src/ and tests/
ruff check src tests

# Check formatting across src/ and tests/
ruff format --check src tests

# Run all configured pre-commit hooks
pre-commit run --all-files

# Run the full test suite with coverage output
pytest --cov=topobridge

# Validate repo_librarian/catalog.jsonl against repo_librarian/catalog.schema.json
python repo_librarian/check_in.py validate

# Verify local alignment between .github/rulesets/main.json and .github/workflows/ci.yml
./scripts/sync_main_ruleset.sh --check-local

# Build wheel/sdist and verify the built wheel in a clean venv outside the repository
python -m pip install build
rm -rf dist && python -m build
./scripts/smoke_test_wheel.sh
```

All commands must exit with status `0`. Do not skip or weaken existing tests in `tests/` or catalog validation checks in `repo_librarian/check_in.py`.

## Merge Gate and Branch Ruleset

- Merges to `main` are gated by the strict GitHub branch ruleset defined in `.github/rulesets/main.json`: pull requests are required, force pushes and branch deletion are blocked, and the required CI status check `Test and Validate Catalog` (which runs Ruff lint and format checks, the test suite with coverage, and catalog validation) must report `success` before merging.
- Strict up-to-date branch enforcement (`strict_required_status_checks_policy: true`) is enabled: if `main` advances while a pull request is open, update the PR branch against `main` and wait for `Test and Validate Catalog` to pass on the updated head before merging (or enable GitHub auto-merge so GitHub lands the PR automatically once checks pass).
- Repository admins can apply the declarative ruleset, enable GitHub auto-merge, and audit live `rules/branches/main` drift (including `allow_auto_merge`) using an admin-scoped `gh` CLI session (bare `--check` requires an admin-scoped token because GitHub omits `allow_auto_merge` from `GET /repos/{owner}/{repo}` for read-only tokens):

```bash
./scripts/sync_main_ruleset.sh --apply
./scripts/sync_main_ruleset.sh --check
```

- Read-only tokens (such as `.github/workflows/ruleset-drift-audit.yml` with `permissions: contents: read`) can audit live `rules/branches/main` drift while warning when `allow_auto_merge` is omitted by passing `--allow-unverified-auto-merge` (an explicit `allow_auto_merge: false` still fails):

```bash
./scripts/sync_main_ruleset.sh --check --allow-unverified-auto-merge
```

- `Ruleset Drift Audit` (`.github/workflows/ruleset-drift-audit.yml`) runs the read-only `audit-main-ruleset` job (`permissions: contents: read`, `GH_TOKEN: ${{ github.token }}`) automatically on `pull_request` targeting `main` (`--check-local`) and on `push` to `main` (`--check --allow-unverified-auto-merge`) when `.github/rulesets/main.json`, `.github/workflows/ci.yml`, `.github/workflows/ruleset-drift-audit.yml`, or `scripts/sync_main_ruleset.sh` changes, as well as on its daily `schedule` and default manual `workflow_dispatch` (`apply_ruleset=false`) triggers. When live drift is detected, `audit-main-ruleset` also checks whether the `ruleset-admin` environment is configured or still requires one-time admin bootstrap and prints tailored remediation steps.
- Maintainers can also apply `.github/rulesets/main.json` and enable `allow_auto_merge=true` without local admin CLI setup via the gated `workflow_dispatch` apply path (`apply_ruleset=true`). One-time admin bootstrap requires creating the `ruleset-admin` GitHub environment with required reviewer approval and a `main`-only deployment branch policy, and storing `RULESET_ADMIN_TOKEN` (a least-privilege GitHub App installation token or fine-grained PAT scoped strictly to repository Administration read/write on this repository) as an environment secret. Before mutating live settings, the `apply-main-ruleset` job runs a preflight check that verifies `RULESET_ADMIN_TOKEN` presence and repository Administration access (`GET /repos/{owner}/{repo}` metadata and `GET /repos/{owner}/{repo}/rulesets`), failing fast with exact bootstrap steps if the environment, secret, or permission is missing, and then runs `./scripts/sync_main_ruleset.sh --apply --repo "${GITHUB_REPOSITORY}"` to apply `.github/rulesets/main.json` and verify `allow_auto_merge=true`:

```bash
gh workflow run ruleset-drift-audit.yml --ref main -f apply_ruleset=true
```
