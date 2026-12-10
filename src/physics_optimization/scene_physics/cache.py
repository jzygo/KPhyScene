"""One restartable cache; keys include the actual source path and input state."""

import sqlite3  # Load before NumPy/conda's C++ runtime.
import hashlib
import pickle
from pathlib import Path
import zlib


class Cache:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=120)
        # Changing journal mode needs an exclusive lock, even with a busy
        # timeout. The controller initializes it before starting workers;
        # readers/workers must not try to change it again.
        if self.db.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS results (scene TEXT,kind TEXT,name TEXT,data BLOB,PRIMARY KEY(scene,kind,name))"
        )

    def get(self, scene, kind, name=""):
        row = self.db.execute(
            "SELECT data FROM results WHERE scene=? AND kind=? AND name=?",
            (scene, kind, name),
        ).fetchone()
        return pickle.loads(zlib.decompress(row[0])) if row else None

    def put(self, scene, kind, value, name=""):
        blob = zlib.compress(pickle.dumps(value, protocol=5), 3)
        self.db.execute(
            "INSERT OR REPLACE INTO results VALUES(?,?,?,?)", (scene, kind, name, blob)
        )
        self.db.commit()

    def close(self):
        self.db.close()


def scene_key(directory, config):
    directory = Path(directory).resolve()
    digest = hashlib.sha256(str(directory).encode())
    digest.update(config.encode())
    files = [
        directory / n
        for n in [
            "summary.json",
            "alignment.json",
            "render_manifest.json",
            "matching.json",
            "output_filter.json",
        ]
    ]
    files += list((directory / "objects").glob("*/*.glb"))
    files += list((directory / "selected_masks").glob("*.npy"))
    files += list((directory / "selected_rgb").glob("*.png"))
    for path in sorted(files):
        if path.is_file():
            stat = path.stat()
            digest.update(
                f"{path.relative_to(directory)}:{stat.st_size}:{stat.st_mtime_ns}".encode()
            )
    return digest.hexdigest()
