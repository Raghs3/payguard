"""Point a copy of mlflow.db at the artifact folder's new location.

MLflow stores absolute artifact paths, so a database copied to another machine
still points at the old one. Run this on the copy, never on the original:

    python3 rewrite_mlflow_paths.py mlflow-store/mlflow.db file:/mlflow/mlruns
"""
from __future__ import annotations

import re
import sqlite3
import sys

# Every column MLflow 3 uses for an artifact location.
COLUMNS = [
    ("experiments", "artifact_location"),
    ("runs", "artifact_uri"),
    ("logged_models", "artifact_location"),
    ("model_versions", "storage_location"),
]
OLD_ROOT = re.compile(r"^file:.*?/mlruns(?=/|$)")


def rewrite(db_path, new_root):
    """Replace everything up to and including `mlruns`. Returns the rows changed."""
    changed = 0
    connection = sqlite3.connect(db_path)
    try:
        with connection:
            for table, column in COLUMNS:
                rows = connection.execute(f"SELECT rowid, {column} FROM {table}").fetchall()
                for rowid, value in rows:
                    if not value:
                        continue
                    updated = OLD_ROOT.sub(lambda _: new_root, value)
                    if updated != value:
                        connection.execute(
                            f"UPDATE {table} SET {column} = ? WHERE rowid = ?", (updated, rowid)
                        )
                        changed += 1
    finally:
        connection.close()
    return changed


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(f"rewrote {rewrite(sys.argv[1], sys.argv[2])} artifact paths")
