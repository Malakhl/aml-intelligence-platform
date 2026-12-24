# G9 — Git Snapshot & Change Tracking Report

**Project:** AML Detection Platform
**Phase:** G9 (Git documentation and preservation phase; no code changes)
**Verdict:** PASS

---

## 1. Snapshot date and time

- Initial state capture (preflight baseline): `2026-12-24T01:21:17+00:00` (system clock).
- Baseline recorded: `2026-12-24T01:24` (local system time).
- Filesystem snapshot (robocopy): started `2026-12-24T01:27`, finished `2026-12-24T01:28:30` (local system time).
- Snapshot folder name timestamp: `20261224T012117Z`.

## 2. Repository root

`C:/Users/user/Desktop/aml-detection-platform`

## 3. Current branch

`main` (up to date with `origin/main`). Branch was not changed.

## 4. HEAD commit hash

`0733b48e52ee89e64b730d590b7104fdfef35baa`

Commit: `Initial commit: AML Dual-Ontology Graph XAI platform, docs, and screenshots`
Author/date: `malak houali`, `2026-12-11T18:44:10+00:00`.

There is only one commit in the repository history. History was not modified.

## 5. Git working-tree status

- Repository tracker: `git status --porcelain=v1` gives **61 lines**.
  - 34 lines: modified tracked files (` M`), all unstaged.
  - 26 lines: untracked files.
  - 1 line: `?? data/` (this directory is shown as one entry because `.gitignore` no longer ignores `data/` as a whole, while its content is still ignored except the `.gitkeep` files).
- File-level dirty entries: **65** (34 modified + 31 untracked paths).
- Staged changes: **none** (`git diff --cached` is empty; staged patch size 0 bytes).
- Deleted files: **none**. Renamed files: **none**.
- Stashes: none. Submodules: none. Special index flags (assume-unchanged / skip-worktree): none.
- Tracked files in index: **194**.
- Index file `.git/index` SHA-256: `1e9b21eaa9bcbff5bd329dcda23f88b34821c000a05d7fb810fcc353f0822f07`.
- Unstaged diff: 34 files changed, 2159 insertions(+), 176 deletions(-); patch size 148,061 bytes.
- Ignored entries reported by `git status --ignored`: 35. Important ones: `.env`, `.venv/`, `frontend/node_modules/`, `frontend/dist/`, `.pytest_cache/`, `.freebuff/`, `__pycache__/` directories, and data content under `data/db/`, `data/raw/`, `data/processed/`, `data/fixtures/`, `data/artifacts/`.
- Relevant Git config: `core.autocrlf=true`, `core.filemode=false` (working copies use LF; Git warns "LF will be replaced by CRLF" for modified tracked files). No configuration was changed.
- `.env` (ignored, not a dirty entry): size 2618 bytes, mtime `1797947967`, SHA-256 prefix `d8a2861add099026`. Not modified. Contents are not included in this report.

**Note on the "61 dirty entries":** the count matches `git status --short` lines (61). In file-level terms there are 65 dirty paths because five zero-byte `data/**/.gitkeep` files are collapsed into the single `?? data/` line.

## 6. Number of modified tracked files

**34** (all unstaged; 0 staged).

## 7. Number of staged files

**0**.

## 8. Number of untracked files

**31 untracked paths**: 26 regular project files plus 5 `data/**/.gitkeep` placeholders. In `git status --short` these appear as 26 file lines plus one `?? data/` directory line (27 lines).

## 9. Number of deleted files

**0** deleted, **0** renamed.

## 10. Complete change inventory

Classification legend:
- **Tracked/Staged:** all modified entries are tracked and unstaged. All untracked entries are untracked and unstaged.
- **Sensitive config:** "template" = example/config code with no secret values; "no" = not configuration/secret related.
- **Important work:** "yes" = project source, test, configuration, or generated contract work that must be preserved; "placeholder" = empty directory marker.

### 10.1 Modified tracked files (34, unstaged)

| # | Path | Status | Category | Sensitive config | Important work | Lines (+/-) |
|---|---|---|---|---|---|---|
| 1 | `.env.example` | M | Configuration template (Groq/Gemini/ReAct/fallback variable names, empty key placeholders) | template, no keys | yes | +23 / -1 |
| 2 | `.gitignore` | M | Configuration (Git ignore rules; removed trailing `data/` rule) | no | yes | +0 / -3 |
| 3 | `backend/src/agents/aml_tools.py` | M | Production code (backend) | no | yes | +463 / -40 |
| 4 | `backend/src/agents/graph.py` | M | Production code (backend) | no | yes | +116 / -10 |
| 5 | `backend/src/agents/nodes/_common.py` | M | Production code (backend) | no | yes | +16 / -2 |
| 6 | `backend/src/agents/nodes/explainability_agent.py` | M | Production code (backend) | no | yes | +18 / -18 |
| 7 | `backend/src/agents/nodes/supervisor_narrator_agent.py` | M | Production code (backend) | no | yes | +10 / -1 |
| 8 | `backend/src/agents/providers/base.py` | M | Production code (backend) | no | yes | +406 / -2 |
| 9 | `backend/src/agents/providers/factory.py` | M | Production code (backend) | no | yes | +54 / -0 |
| 10 | `backend/src/agents/state.py` | M | Production code (backend) | no | yes | +2 / -0 |
| 11 | `backend/src/agents/verifier.py` | M | Production code (backend) | no | yes | +33 / -0 |
| 12 | `backend/src/api/main.py` | M | Production code (backend) | no | yes | +98 / -0 |
| 13 | `backend/src/api/schemas.py` | M | Production code (backend) | no | yes | +3 / -0 |
| 14 | `backend/src/core/config.py` | M | Configuration code (env/provider settings; no secret values) | template | yes | +33 / -2 |
| 15 | `backend/src/core/exceptions.py` | M | Production code (backend) | no | yes | +51 / -0 |
| 16 | `backend/src/domain/contracts.py` | M | Production code (backend) | no | yes | +1 / -0 |
| 17 | `backend/src/domain/enums.py` | M | Production code (backend) | no | yes | +1 / -0 |
| 18 | `backend/src/graph/networkx_builder.py` | M | Production code (backend) | no | yes | +32 / -22 |
| 19 | `backend/src/ml/scoring.py` | M | Production code (backend) | no | yes | +194 / -29 |
| 20 | `backend/src/ml/trainer.py` | M | Production code (backend) | no | yes | +189 / -15 |
| 21 | `backend/src/storage/repositories.py` | M | Production code (backend) | no | yes | +50 / -7 |
| 22 | `backend/src/storage/sqlite_db.py` | M | Production code (backend) | no | yes | +36 / -0 |
| 23 | `backend/src/xai/feature_translator.py` | M | Production code (backend) | no | yes | +32 / -0 |
| 24 | `backend/src/xai/shap_engine.py` | M | Production code (backend) | no | yes | +58 / -4 |
| 25 | `frontend/src/types/aml.ts` | M | Production code (frontend types) | no | yes | +49 / -0 |
| 26 | `tests/integration/test_api_endpoints.py` | M | Tests | no | yes | +4 / -0 |
| 27 | `tests/unit/test_elliptic_adapter.py` | M | Tests | no | yes | +5 / -5 |
| 28 | `tests/unit/test_elliptic_features.py` | M | Tests | no | yes | +1 / -1 |
| 29 | `tests/unit/test_llm_provider_config.py` | M | Tests | no | yes | +166 / -0 |
| 30 | `tests/unit/test_neo4j_schema_and_loader.py` | M | Tests | no | yes | +3 / -3 |
| 31 | `tests/unit/test_pattern_detector.py` | M | Tests | no | yes | +1 / -1 |
| 32 | `tests/unit/test_paysim_adapter.py` | M | Tests | no | yes | +8 / -7 |
| 33 | `tests/unit/test_paysim_features.py` | M | Tests | no | yes | +1 / -1 |
| 34 | `tests/unit/test_temporal_leakage.py` | M | Tests | no | yes | +2 / -2 |

### 10.2 Untracked files (31 paths, unstaged)

| # | Path | Status | Category | Sensitive config | Important work | Size (bytes) |
|---|---|---|---|---|---|---|
| 35 | `api_schema.json` | ?? | Generated artifact (OpenAPI schema snapshot) | no | yes (generated contract; preserved) | 66,230 |
| 36 | `backend/src/agents/pattern_react_agent.py` | ?? | Production code (backend) | no | yes | 23,428 |
| 37 | `backend/src/agents/providers/failover.py` | ?? | Production code (backend) | no | yes | 16,928 |
| 38 | `backend/src/agents/providers/gemini_adapter.py` | ?? | Production code (backend) | no | yes | 17,503 |
| 39 | `backend/src/agents/providers/groq_adapter.py` | ?? | Production code (backend) | no | yes | 17,638 |
| 40 | `backend/src/agents/react_runtime.py` | ?? | Production code (backend) | no | yes | 19,242 |
| 41 | `backend/src/agents/sar_react_agent.py` | ?? | Production code (backend) | no | yes | 33,795 |
| 42 | `backend/src/ml/model_cache.py` | ?? | Production code (backend) | no | yes | 2,700 |
| 43 | `backend/src/ml/provenance.py` | ?? | Production code (backend) | no | yes | 7,562 |
| 44 | `backend/src/ml/split_resolution.py` | ?? | Production code (backend) | no | yes | 4,481 |
| 45 | `data/db/.gitkeep` | ?? (via `?? data/`) | Dataset/data directory placeholder | no | placeholder | 0 |
| 46 | `data/fixtures/.gitkeep` | ?? (via `?? data/`) | Dataset/data directory placeholder | no | placeholder | 0 |
| 47 | `data/raw/.gitkeep` | ?? (via `?? data/`) | Dataset/data directory placeholder | no | placeholder | 0 |
| 48 | `data/raw/elliptic/.gitkeep` | ?? (via `?? data/`) | Dataset/data directory placeholder | no | placeholder | 0 |
| 49 | `data/raw/paysim/.gitkeep` | ?? (via `?? data/`) | Dataset/data directory placeholder | no | placeholder | 0 |
| 50 | `tests/integration/test_api_react_mode_exposure.py` | ?? | Tests | no | yes | 625 |
| 51 | `tests/integration/test_deterministic_fallback_g7.py` | ?? | Tests | no | yes | 16,085 |
| 52 | `tests/integration/test_pattern_agent_fallback.py` | ?? | Tests | no | yes | 12,175 |
| 53 | `tests/integration/test_react_persistence_integration.py` | ?? | Tests | no | yes | 36,486 |
| 54 | `tests/unit/test_failover_unsigned_history.py` | ?? | Tests | no | yes | 18,498 |
| 55 | `tests/unit/test_gemini_aml_react_flow.py` | ?? | Tests | no | yes | 29,392 |
| 56 | `tests/unit/test_gemini_aml_tool_schemas.py` | ?? | Tests | no | yes | 7,502 |
| 57 | `tests/unit/test_gemini_thought_signature.py` | ?? | Tests | no | yes | 21,722 |
| 58 | `tests/unit/test_llm_failover.py` | ?? | Tests | no | yes | 28,078 |
| 59 | `tests/unit/test_llm_tool_calling.py` | ?? | Tests | no | yes | 26,530 |
| 60 | `tests/unit/test_pattern_react_agent.py` | ?? | Tests | no | yes | 28,853 |
| 61 | `tests/unit/test_phase_c1_9_provenance_cache.py` | ?? | Tests | no | yes | 17,843 |
| 62 | `tests/unit/test_risk_evaluation_hardening.py` | ?? | Tests | no | yes | 21,291 |
| 63 | `tests/unit/test_sar_react_agent.py` | ?? | Tests | no | yes | 62,973 |
| 64 | `tests/unit/test_sar_react_hardening.py` | ?? | Tests | no | yes | 28,023 |
| 65 | `tests/unit/test_temporal_consistency_and_migration.py` | ?? | Tests | no | yes | 9,790 |

### 10.3 Counts by category

| Category | Modified (tracked) | Untracked | Total |
|---|---|---|---|
| Production code (backend) | 21 | 9 | 30 |
| Production code (frontend) | 1 | 0 | 1 |
| Configuration (`.env.example`, `.gitignore`, `backend/src/core/config.py`) | 3 | 0 | 3 |
| Tests | 9 | 16 | 25 |
| Generated artifact (`api_schema.json`) | 0 | 1 | 1 |
| Dataset placeholders (`data/**/.gitkeep`) | 0 | 5 | 5 |
| Documentation | 0 | 0 | 0 |
| Logs / temporary files | 0 | 0 | 0 |
| **Total** | **34** | **31** | **65** |

### 10.4 Sensitivity and secret check

- `.env` is ignored by `.gitignore`, untouched, and not part of the dirty set. Its values are not printed in this report.
- `.env.example` diff contains only variable names, comments, and empty values (`GROQ_API_KEY=`, `GEMINI_API_KEY=`); no keys were added.
- A pattern scan of all 65 dirty files for common key formats (`gsk_`, `AIza`, `sk-`, `ghp_`) returned no matching files.
- No secrets were written into this report, Git metadata, or the snapshot metadata.

### 10.5 Ignored files present in the repository (not dirty)

35 ignored entries are reported by Git. Key entries: `.env`, `.venv/`, `.pytest_cache/`, `.freebuff/`, `backend/**/__pycache__/`, `tests/**/__pycache__/`, `frontend/node_modules/`, `frontend/dist/`, `data/artifacts/`, `data/db/aml_ops.db`, `data/db/mlflow.db`, `data/fixtures/elliptic/`, `data/fixtures/paysim/`, `data/processed/`, `data/raw/elliptic/*.csv`, `data/raw/paysim/PS_20174392719_1491204439457_log.csv`. These files were preserved in the snapshot except the documented exclusions in Section 13.

## 11. Snapshot method

1. **Read-only baseline capture (before any snapshot write):**
   - Captured `git status --short`, `git status`, `git status --ignored`, `git branch --show-current`, `git rev-parse HEAD`, `git log -1 --format=fuller`, `git diff`, `git diff --cached`, `git diff --name-status`, `git diff --numstat`, `git ls-files --others --exclude-standard`, `git ls-files -s`, `.git/index` SHA-256, and `.env` hash/size/mtime.
   - SHA-256 manifest of all 65 dirty files (34 modified + 31 untracked).
   - Baseline files: `/tmp/g9_baseline/` (system temp: `C:\Users\user\AppData\Local\Temp\g9_baseline`), copied into the backup as `_g9_metadata/`.
2. **Filesystem snapshot:**
   - Windows `robocopy` copy (not move, not mirror, no purge):
     `robocopy <repo> <backup> /E /COPY:DAT /DCOPY:DAT /R:1 /W:1 /MT:8 /NFL /NDL /NP /XD <exclusions> /LOG:<log>`
   - Copied 716 files (7.309 GB): 456 non-`.git` project/working-tree files plus 260 `.git` metadata files. 0 failed, 0 mismatched. Robocopy exit code 1 (success: files copied).
   - First robocopy attempt failed with exit 16 because Git Bash converted `/E` to a path (`E:/`); the destination folder was not created and no files were copied. The command was rerun with `MSYS2_ARG_CONV_EXCL='*'` and succeeded.
   - No destructive Git commands were run: no `git reset`, `git clean`, `git checkout`, `git restore`, `git stash`, `git add`, `git commit`, `git branch` change, or `git push`.
3. **Post-copy verification:**
   - Full SHA-256 comparison of every backed-up file against the source tree.
   - Git state comparison: HEAD, branch, `status --porcelain`, unstaged patch, staged patch, index file hash, and `git ls-files -s` in the backup repository.
   - Snapshot metadata (baseline outputs, patches, manifests, verification script, robocopy log) stored in `<backup>/_g9_metadata/`. This folder is not part of the project tree.
4. **G9 report:** created at a new path, `docs/audits/G9_GIT_SNAPSHOT_REPORT.md`. `docs/audits/` did not exist before G9; no existing file was overwritten.

## 12. Backup location

- **Backup path:** `C:\Users\user\Desktop\aml-detection-platform-g9-snapshot-20261224T012117Z`
- **Location type:** separate directory outside the repository (sibling on Desktop). It did not exist before G9; no existing backup was overwritten.
- **Size:** 7.4 GB on disk (robocopy payload 7.309 GB: 716 files; plus `_g9_metadata/` files).
- **Free space before copy:** 124 GB available on `C:`. Destination pre-check passed.
- **Contents:**
  - Complete working tree, including all 34 tracked modifications and all 31 untracked paths (source, tests, configs, docs, `api_schema.json`, `data/**/.gitkeep`).
  - `.git/` (full Git metadata, 260 files, including the unchanged index and history).
  - `.gitignore` (modified working version), `.env.example` (modified working version), `.env` (exact local copy; hash recorded; handle the backup as sensitive).
  - `data/` (local datasets, fixtures, processed data, artifacts, `data/db/aml_ops.db` 3,922,513,920 bytes, `data/db/mlflow.db` 679,936 bytes).
  - Remaining project directories: `backend/`, `frontend/src/` and frontend config files, `tests/`, `docs/`, `config/`, `docker/`, `notebooks/`, `scripts/`, `mlruns/`, root docs and project files.
  - `_g9_metadata/` (G9 audit metadata, not project source; it appears in the backup repository's own `git status` as `?? _g9_metadata/` and does not exist in the project repository).
- **Restore note (not executed):** the backup is a full copy. If restoration is ever needed, copy the backup tree back to the project location (or inspect files from the backup without overwriting anything). No restore, move, or deletion was performed in G9.

## 13. Exclusions and reasons

Excluded from the filesystem snapshot by `robocopy /XD`:

| Excluded path | Reason |
|---|---|
| `.venv/` | Python virtual environment; large, machine-local, regenerable from project dependencies. No dirty entries. |
| `frontend/node_modules/` | npm dependency tree; large, regenerable via package lock. No dirty entries. |
| `frontend/dist/` | Frontend build output; regenerable. Ignored by Git. |
| `.pytest_cache/` | Pytest cache; regenerable. Ignored by Git. |
| `.freebuff/` | Local tool cache; not project data. Ignored by Git. |
| `__pycache__/` (all) | Python bytecode caches; regenerable. Ignored by Git. |

No source code, tests, documentation, configuration, `.git` metadata, `.env`, or project data/artifacts were excluded. All exclusions are local environments or caches, and none contained tracked or untracked dirty entries. `mlruns/` was not excluded and was copied.

## 14. Integrity verification results

All checks were executed after the snapshot copy and before the final report check.

| Check | Evidence | Result |
|---|---|---|
| All 65 dirty entries preserved in backup | SHA-256 of each dirty file in source and backup equals baseline manifest (`dirty_manifest.sha256`) | PASS: 65/65 ok, 0 bad |
| Full filesystem snapshot content | SHA-256 of all 456 non-`.git` backed-up files compared with current source files | PASS: 456 checked, 0 mismatches, 0 missing, 0 extra |
| Snapshot coverage of expected source tree | Source tree enumerated with the same exclusions vs backup manifest | PASS: 456 expected = 456 in backup |
| Git metadata copied byte-for-byte | SHA-256 of all 260 `.git/` files in source vs backup | PASS: 260 checked, 0 mismatches |
| Backup repository state | `git status --porcelain` in backup vs baseline | IDENTICAL (61 lines) immediately after copy; after `_g9_metadata/` was added, final backup status = 61 lines + `?? _g9_metadata/` (audit metadata only, not project content) |
| Unstaged modifications in backup | `git diff` in backup vs baseline patch (148,061 bytes) | IDENTICAL (byte comparison) |
| Staged changes in backup | `git diff --cached` in backup vs baseline (both empty) | IDENTICAL |
| Backup HEAD and branch | `rev-parse HEAD`, `branch --show-current` | HEAD `0733b48e...`, branch `main` — identical |
| Git index | `.git/index` SHA-256 and `git ls-files -s` list | IDENTICAL (`1e9b21...2f07`; 194 index entries) |
| `.env` untouched and copied exactly | SHA-256 prefix, size, mtime in source vs backup | `d8a2861add099026`, 2618 bytes, mtime `1797947967` — identical |
| Large data files copied exactly | SHA-256 source vs backup | `data/db/aml_ops.db`: `72245397614090ae203f6a1bc1afa5c7ddf33d9db05330e9bb0467bbe2a8b8ab`; `data/db/mlflow.db`: `d344a36920ade64073aa23b9dd28326c4abb91455255611098081f1a3a2ea87d` — identical |
| `api_schema.json` copied exactly | SHA-256 source vs backup | `98d567af1935a24d6988248ec43acaa3069d7ba1b32a9fb60bcec1f1714eef03` — identical |
| Pre-existing modifications not lost | Final repo `git diff` and dirty manifest compared with baseline | PASS (see final check below) |
| Untracked files did not disappear | Final repo untracked list vs baseline | PASS (only new path is the G9 report) |
| Staged changes not altered | `git diff --cached` remains empty; index hash and index list unchanged | PASS |
| No production files modified by G9 | No tracked/untracked production or test file changed; dirty manifest recheck | PASS |
| `.env` untouched in repository | Hash prefix `d8a2861add099026`, size 2618, mtime `1797947967` | PASS |
| Provider configuration untouched | `backend/src/core/config.py`, `.env.example`, `.env`, provider files contain no G9 edits | PASS |
| Branch and HEAD unchanged | `main`; `0733b48e52ee89e64b730d590b7104fdfef35baa` | PASS |
| No existing commits modified | Single commit; `git log -1` unchanged; no commit/amend/rebase executed | PASS |
| Snapshot verifiable against original | Baseline manifests and verification script stored in backup `_g9_metadata/`; G9 verification script reruns the comparison | PASS |
| G9-only repository change | Final `git status --short` = baseline 61 lines + 1 new line `?? docs/audits/` (this report) | PASS |

### Final repository change from G9

The only new repository entry created by G9 is:

- `docs/audits/G9_GIT_SNAPSHOT_REPORT.md` (new directory `docs/audits/`, shown as `?? docs/audits/`).

The snapshot folder `C:\Users\user\Desktop\aml-detection-platform-g9-snapshot-20261224T012117Z` is outside the repository and does not affect Git status.

## 15. Unresolved risks

1. **Changes are still uncommitted.** G9 preserved and backed up the 61 porcelain lines (65 dirty paths), but it did not commit them. Any later edit or destructive command can still change the working tree; the backup is the safety net. The 34 modified and 31 untracked paths remain unstaged and untracked by design.
2. **Backup is on the same physical disk (C:).** The backup protects against accidental working-tree changes or deletion, not against disk failure or machine loss. An off-machine copy would be needed for that; it was not created in G9.
3. **Large SQLite databases copied as live files.** `data/db/aml_ops.db` (3.9 GB) and `data/db/mlflow.db` were copied with `robocopy`. Their SHA-256 values match the source before and after the copy, so no change occurred during the snapshot. However, the databases were not opened for a SQLite integrity check (no database access was done in G9), so internal SQLite consistency was not independently verified.
4. **Excluded directories are not recoverable from this snapshot.** `.venv/`, `frontend/node_modules/`, `frontend/dist/`, `.pytest_cache/`, `.freebuff/`, and `__pycache__/` were excluded as regenerable environments/caches. They can be rebuilt from project files if a restore is needed.
5. **Line-ending configuration.** `core.autocrlf=true` is set and Git warns about LF-to-CRLF conversion for all 34 modified tracked files. The snapshot preserves the current bytes exactly. This is a pre-existing condition and was not changed; future staging/commits may normalize line endings.
6. **`data/` now appears untracked.** Because the pre-existing `.gitignore` modification removed the trailing `data/` rule, `data/` shows as `?? data/`, even though its contents are covered by other ignore rules except the five `.gitkeep` files. Do not run `git add .` or `git add -A`; the 61 existing entries must not be committed as part of G9.
7. **Snapshot folder is sensitive.** It contains a copy of `.env` and local databases/datasets. Restrict access to the backup folder and do not share or commit it.
8. **Known open project items (unchanged by G9, not fixed here):** the ReAct API test `tests/integration/test_api_react_mode_exposure.py` remains blocked because of SQLite isolation concerns (G8 F-G8-1), and live Gemini/Groq schema acceptance remains unverified (G8). No G10 work was started.

---

*End of G9 report. No source, test, `.env`, provider configuration, Git history, branch, or commit was modified. G10 was not started.*
