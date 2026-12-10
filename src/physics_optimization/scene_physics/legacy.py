"""Import the frozen winning experiment, only for the exact original dataset."""

import sqlite3
import pickle
from pathlib import Path
import zlib
import numpy as np
from .geometry import read_json
from .scene import baseline

ARCHIVE = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "legacy"
    / "outputs"
    / "compare128"
    / "cache.sqlite3"
)
ORIGINAL = Path("/data/jizy/phys_world_outputs/infer_output/pipeline_ours_gen_da3_v2")


def reuse(directory, checkpoint):
    directory = Path(directory).resolve()
    if directory.parent != ORIGINAL.resolve() or not ARCHIVE.is_file():
        return None
    if (
        Path(checkpoint).resolve()
        != Path(
            "/data/jizy/phys_world_outputs/ft_d3_mini_v1/checkpoint_00000800.pt"
        ).resolve()
    ):
        return None
    # Never import stale geometry after the input dataset has been rewritten.
    if any(
        p.stat().st_mtime_ns > ARCHIVE.stat().st_mtime_ns
        for p in (directory / "objects").glob("*/*.glb")
    ):
        return None
    db = sqlite3.connect(f"file:{ARCHIVE}?mode=ro", uri=True)

    def get(kind, sid="", name=""):
        row = db.execute(
            "SELECT data FROM cache WHERE kind=? AND sid=? AND name=?",
            (kind, sid, name),
        ).fetchone()
        return pickle.loads(zlib.decompress(row[0])) if row else None

    try:
        chosen = (get("iteration_meta", name="chosen") or {}).get(directory.name)
        if chosen is None:
            return None
        sid = directory.name
        job = get("iteration_job", sid, "locked_baseline")
        forest = get("iteration_forest", sid, "full")
        summary = read_json(directory / "summary.json")
        frames = read_json(directory / "render_manifest.json")["frames"]
        data = dict(
            directory=str(directory),
            scene_id=sid,
            subset=summary["subset"],
            records=[
                dict(r, auxiliary=i >= job["evaluated_count"])
                for i, r in enumerate(job["records"])
            ],
            evaluated_count=job["evaluated_count"],
            meshes=get("iteration_mesh", sid, "source"),
            architecture=get("architecture", sid),
            length=job["length"],
            frames=frames,
            manifest=dict(frames=frames),
            alignment=read_json(directory / "alignment.json")[
                "predicted_world_to_gt_world"
            ],
            wall_ids=job["policy"]["wall_ids"],
            wall_labels_available=True,
        )
        policy = dict(
            job["policy"],
            policy="Shared recovery/exclusion/kinematic installation policy; only physical optimization differs",
        )
        bj = baseline(data, policy)
        final = get("iteration_job", sid, chosen)
        aj = dict(
            poses=final.get("poses", bj["poses"]),
            matrices=final["matrices"],
            policy=policy,
        )
        return dict(
            data=data,
            forest=forest,
            baseline=bj,
            optimized=aj,
            baseline_physics=get("iteration_physics", sid, "locked_baseline"),
            optimized_physics=get("iteration_physics", sid, chosen),
            baseline_trajectory=get("iteration_trajectory", sid, "locked_baseline"),
            optimized_trajectory=get("iteration_trajectory", sid, chosen),
            hulls=get("iteration_hulls", sid, "baseline"),
            score=get("iteration_score", sid, "final"),
            selection=dict(
                recipe="expanded cooked-convex placement + up to 3 bounded settling rounds + physics acceptance",
                chosen=chosen,
                reused=True,
            ),
        )
    finally:
        db.close()
