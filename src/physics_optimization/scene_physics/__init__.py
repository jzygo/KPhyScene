"""Support-aware physical layout optimization and paired Isaac Sim evaluation."""

# Initialize system SQLite before NumPy can load conda's incompatible C++ ABI.
import sqlite3 as _sqlite3  # noqa: F401
