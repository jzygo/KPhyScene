# The physics venv's SQLite/ICU must select its C++ runtime before NumPy does.
# Match scene_physics' existing process-entry contract.
import sqlite3  # noqa: F401

from .cli import main

raise SystemExit(main())
