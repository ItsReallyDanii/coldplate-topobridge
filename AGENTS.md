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
SMOKE_DIR="$(mktemp -d)"
python -m venv "${SMOKE_DIR}/venv"
"${SMOKE_DIR}/venv/bin/pip" install dist/topobridge-*.whl
(cd "${SMOKE_DIR}" && "${SMOKE_DIR}/venv/bin/topobridge" --help >/dev/null && "${SMOKE_DIR}/venv/bin/python" -c "from topobridge.io.schema_validate import validate_field_frame; validate_field_frame({'schema_version':'1.0.0','bridge_schema_id':'bridge_field_frame','input_file':'smoke.npz','input_sha256':'a'*64,'provenance':{'schema_version':'1.0.0','source_repo':'smoke','source_stage':'stage1','source_artifact':'smoke.npz','preprocessing':[],'grid_nx':4,'grid_ny':4,'field_frozen_at':'2026-03-10T17:00:00Z'},'field_shape':[4,4],'field_dtype':'float64','has_scalar':False,'solid_mask_fraction':0.0,'low_signal_fraction':0.0,'low_signal_threshold':0.01,'magnitude_stats':{'mean':1.0,'std':0.0,'min':1.0,'max':1.0}})")
rm -rf "${SMOKE_DIR}"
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

- `Ruleset Drift Audit` (`.github/workflows/ruleset-drift-audit.yml`) runs the read-only `audit-main-ruleset` job (`permissions: contents: read`, `GH_TOKEN: ${{ github.token }}`) automatically on `pull_request` targeting `main` (`--check-local`) and on `push` to `main` (`--check --allow-unverified-auto-merge`) when `.github/rulesets/main.json`, `.github/workflows/ci.yml`, `.github/workflows/ruleset-drift-audit.yml`, or `scripts/sync_main_ruleset.sh` changes, as well as on its daily `schedule` and default manual `workflow_dispatch` (`apply_ruleset=false`) triggers.
- Maintainers can also apply `.github/rulesets/main.json` and enable `allow_auto_merge=true` without local admin CLI setup via the gated `workflow_dispatch` apply path (`apply_ruleset=true`). This runs the separate `apply-main-ruleset` job, which is guarded by the approval-protected `ruleset-admin` GitHub environment (recommended: required reviewer approval and deployment branch policy limited to `main`) and uses the `RULESET_ADMIN_TOKEN` environment secret (a least-privilege GitHub App installation token or fine-grained PAT scoped strictly to repository Administration read/write on the target repositories) to run `./scripts/sync_main_ruleset.sh --apply --repo "${GITHUB_REPOSITORY}"` and verify `allow_auto_merge=true`:

```bash
gh workflow run ruleset-drift-audit.yml --ref main -f apply_ruleset=true
```
