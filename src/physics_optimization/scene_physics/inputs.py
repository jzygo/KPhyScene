"""Resolve dataset directories, individual scenes and newline-delimited lists."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re


@dataclass(frozen=True)
class SceneInput:
    directory: Path
    group: str
    group_root: Path

    @property
    def scene_id(self):
        return self.directory.name


def is_scene(path):
    return (path / "summary.json").is_file() and (
        path / "render_manifest.json"
    ).is_file()


def discover(paths=(), lists=(), limit=0):
    """List-relative paths, stable deduplication, and collision-free group names."""
    discovered = {}
    active_lists = set()

    def visit(path):
        path = Path(path).expanduser().resolve()
        if path.is_file():
            if path in active_lists:
                raise ValueError(f"Recursive scene list: {path}")
            active_lists.add(path)
            for number, line in enumerate(path.read_text().splitlines(), 1):
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                nested = Path(value).expanduser()
                try:
                    visit(nested if nested.is_absolute() else path.parent / nested)
                except (ValueError, FileNotFoundError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
            active_lists.remove(path)
        elif path.is_dir():
            scenes = (
                [path]
                if is_scene(path)
                else sorted(p for p in path.iterdir() if p.is_dir() and is_scene(p))
            )
            if not scenes:
                raise ValueError(
                    f"No pipeline scenes (summary.json + render_manifest.json): {path}"
                )
            for scene in scenes:
                discovered[scene] = scene.parent
        else:
            raise FileNotFoundError(path)

    for value in [*paths, *lists]:
        visit(value)
    if not discovered:
        raise ValueError(
            "Provide at least one scene/dataset directory or --scene-list file"
        )
    roots = sorted(set(discovered.values()))
    names = {}
    bases = {root: re.sub(r"[^\w.-]+", "_", root.name) or "scenes" for root in roots}
    for root in roots:
        base = bases[root]
        duplicates = [p for p in roots if bases[p] == base]
        names[root] = base + (
            "_" + hashlib.sha256(str(root).encode()).hexdigest()[:8]
            if len(duplicates) > 1
            else ""
        )
    selected = []
    for root in roots:
        scenes = sorted(p for p, parent in discovered.items() if parent == root)
        for path in scenes[: limit or None]:
            selected.append(SceneInput(path, names[root], root))
    return selected
