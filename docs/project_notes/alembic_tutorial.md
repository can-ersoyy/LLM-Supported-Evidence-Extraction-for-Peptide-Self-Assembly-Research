# Alembic with SQLModel Reference Guide

This document is a quick, practical cheat sheet for database migrations using **Alembic** and **SQLModel** in this project.

All commands run inside the `idp-dev` Distrobox container from the project root, prefixed with `uv run` (e.g. `distrobox enter idp-dev -- uv run alembic current`).

---

## 1. How Alembic Is Set Up Here

Alembic is already initialized; there is nothing to install or `alembic init`.

- **Config**: `alembic.ini` (`script_location = alembic`). Its `sqlalchemy.url` is a placeholder; the real URL is set in `env.py`.
- **Database**: `data/peptide-extractor.db` (SQLite). The URL comes from `peptide_extractor.db.database.DATABASE_URL`, which defaults to that file and can be overridden with the `DATABASE_URL` environment variable (e.g. to migrate a copy).
- **`alembic/env.py`**:
  ```python
  from sqlmodel import SQLModel

  # 1. Every table model is imported so it is registered in SQLModel.metadata
  from peptide_extractor.db.paper_metadata import PaperMetadata
  from peptide_extractor.db.paper_content import PaperContent
  from peptide_extractor.db.paper_relevance import PaperRelevance
  from peptide_extractor.db.peptide_entry import PeptideEntry
  from peptide_extractor.db.extraction_evaluation import ExtractionEvaluation
  from peptide_extractor.db.golden_disagreement_audit import GoldenDisagreementAudit
  from peptide_extractor.db.raw_provider_record import RawProviderRecord
  from peptide_extractor.db.extraction_run import ExtractionRun
  from peptide_extractor.db.database import DATABASE_URL

  # 2. Autogenerate compares the models against this metadata
  target_metadata = SQLModel.metadata

  # 3. The connection URL is set dynamically
  config.set_main_option("sqlalchemy.url", DATABASE_URL)
  ```
- **SQLite batch mode**: `run_migrations_online()` passes `render_as_batch=True`, because SQLite cannot `ALTER` columns or constraints in place. Alembic then recreates the table (copy → drop → rename) for such changes.
- **Revisions**: `alembic/versions/`.

---

## 2. Daily Workflow Cheat Sheet

Whenever you add, modify, or delete columns in a SQLModel class under `src/peptide_extractor/db/`:

### Step 0: Start from the current shared database
The database is shared through Azure Blob Storage. Pull the latest copy first so you migrate what everyone else uses:
```bash
uv run python data/sync_db.py pull          # add --force to overwrite an existing local file
uv run alembic current                      # should print the latest revision (head)
```

### Step 1: Update Your SQLModel Class
Example: add a new column in `paper_metadata.py`:
```python
journal: Optional[str] = Field(default=None)
```
For a **new table**, also import its model in `alembic/env.py` (see §1).

### Step 2: Auto-generate Migration Script
```bash
uv run alembic revision --autogenerate -m "add journal to paper_metadata"
```
* Alembic detects the difference between your Python models and the database.
* It generates a new migration script in `alembic/versions/<revision_id>_add_journal_to_paper_metadata.py`.

### Step 3: Review the Generated Migration File
Always open the generated file in `alembic/versions/` and check the `upgrade()` and `downgrade()` functions. Watch for:
* **Enum changes**: autogenerate does not detect new values added to a Python `Enum`; write those changes by hand (see `6e5d15ae6c8f_extend_audit_and_extraction_method_enums.py`).
* **Non-nullable new columns**: existing rows need a `server_default`, or the upgrade fails.
* **Renames**: autogenerate sees a rename as drop + add, which loses data; replace it with `batch_op.alter_column(..., new_column_name=...)`.

### Step 4: Apply the Migration to the Database
```bash
uv run alembic upgrade head
```

### Step 5: Test, commit, and share
```bash
uv run pytest                                # tests use their own databases, not data/peptide-extractor.db
uv run python data/sync_db.py push           # upload the migrated DB for everyone else
```
Commit the model change and the migration script together.

---

## 3. Essential Command Reference

| Action | Command |
| :--- | :--- |
| **Apply all pending migrations** | `uv run alembic upgrade head` |
| **Upgrade by 1 revision** | `uv run alembic upgrade +1` |
| **Rollback last migration** | `uv run alembic downgrade -1` |
| **Rollback to a specific revision** | `uv run alembic downgrade <revision_id>` |
| **Rollback everything (base state)** | `uv run alembic downgrade base` |
| **Check current database revision** | `uv run alembic current` |
| **View migration history** | `uv run alembic history --verbose` |
| **Create manual (empty) revision** | `uv run alembic revision -m "custom_sql"` |

---

## 4. Troubleshooting & FAQ

### Q: `Target database is not up to date`
Run:
```bash
uv run alembic upgrade head
```

### Q: Alembic does not detect my new model/table
Make sure the new model is imported in `alembic/env.py`; otherwise Python never registers it in `SQLModel.metadata`.

### Q: How do I get a clean or fresh database?
- **To get the shared, populated database back** (most common): `uv run python data/sync_db.py pull --force`.
- **To build an empty schema** (e.g. for experiments with a throwaway DB), point `DATABASE_URL` at a new file and run all migrations:
  ```bash
  DATABASE_URL=sqlite:////tmp/empty.db uv run alembic upgrade head
  ```

> [!WARNING]
> Do not delete `data/peptide-extractor.db` to "reset" it: it holds the golden dataset, all screening results, extraction runs, and audits. Rebuilding it from migrations gives an empty schema only.
