"""Controller-side Isaac process boundary; NumPy-neutral trajectory bytes."""

import json
from pathlib import Path
import subprocess
import time
import numpy as np
from pipeline.rendering.runtime import isaac_environment
from .geometry import write_json


def environment():
    env = isaac_environment()
    root = Path(__file__).resolve().parents[1]
    env.update(
        PYTHONPATH=f"{root}:{root.parent}",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
    )
    return env


class Simulator:
    def __init__(self, work, gpu, isaac_python):
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.log = (self.work / "isaac.log").open("w")
        self.process = subprocess.Popen(
            [
                isaac_python,
                str(Path(__file__).with_name("isaac_worker.py")),
                "server",
                "--gpu",
                str(gpu),
            ],
            env=environment(),
            stdin=subprocess.PIPE,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.serial = 0
        self._geometry_data = None
        self._geometry_written = set()
        self._hulls_data = None
        self._hulls_written = set()

    def simulate(self, data, job, hulls=None, export=False, *, settings=None):
        folder = self.work / "simulation"
        folder.mkdir(exist_ok=True)
        # Geometry is immutable across placement/settling candidates. A new
        # scene object invalidates the cache; a new controller always rewrites
        # it, so stale files from an interrupted run are never trusted.
        if self._geometry_data is not data:
            self._geometry_data = data
            self._geometry_written.clear()
        if self._hulls_data is not hulls:
            self._hulls_data = hulls
            self._hulls_written.clear()
        arch = folder / "architecture.npz"
        if "architecture" not in self._geometry_written or not arch.is_file():
            np.savez_compressed(arch, **data.get("collision_architecture", data["architecture"]))
            self._geometry_written.add("architecture")
        objects = []
        lookup = {h["index"]: h["hulls"] for h in hulls or []}
        for i, (mesh, record, pose) in enumerate(
            zip(data["meshes"], data["records"], job["poses"])
        ):
            if i in job["policy"]["removed"]:
                continue
            path = folder / f"mesh_{i}.npz"
            if i not in self._geometry_written or not path.is_file():
                np.savez_compressed(path, **mesh)
                self._geometry_written.add(i)
            obj = dict(
                index=i,
                mask_id=record["mask_id"],
                mesh=str(path.resolve()),
                evaluate=i < data["evaluated_count"],
                anchored=i in job["policy"]["mounts"],
                anchor_kind="d3_installation" if i in job["policy"]["mounts"] else None,
                initial_position=pose["position"],
                initial_quaternion_wxyz=pose["quaternion_wxyz"],
                scale_xyz=pose["scale_xyz"],
            )
            if i in lookup:
                hp = folder / f"hulls_{i}.json"
                if i not in self._hulls_written or not hp.is_file():
                    write_json(hp, lookup[i])
                    self._hulls_written.add(i)
                obj["collision_hulls"] = str(hp.resolve())
            objects.append(obj)
        manifest = folder / "manifest.json"
        write_json(
            manifest,
            dict(
                scene_id=data["scene_id"],
                length=data["length"],
                architecture=str(arch.resolve()),
                objects=objects,
                simulation_settings=dict(dict(
                    compact=True,
                    record_trajectory=True,
                    export_hulls=export,
                    mount_mode="kinematic",
                    max_convex_hulls=32,
                    voxel_resolution=100000,
                    hull_vertex_limit=64,
                    convex_shrink_wrap=True,
                    convex_error_percentage=10.0,
                    convex_min_thickness=0.0001,
                    rest_seconds=5,
                    perturb_seconds=2,
                ), **(settings or {})),
            ),
        )
        self.serial += 1
        response = self.work / f"response_{self.serial}.json"
        self.process.stdin.write(
            json.dumps(
                dict(manifest=str(manifest.resolve()), response=str(response.resolve()))
            )
            + "\n"
        )
        self.process.stdin.flush()
        deadline = time.monotonic() + 1800
        while not response.exists():
            if self.process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(
                    f"Isaac worker failed/timed out; see {self.work / 'isaac.log'}"
                )
            time.sleep(0.1)
        status = json.loads(response.read_text())
        response.unlink()
        if not status["ok"]:
            raise RuntimeError(status["error"])
        physics = json.loads((folder / "stability.json").read_text())
        for o in physics["objects"]:
            o.pop("mesh", None)
            o.pop("collision_hulls", None)
        physics["evaluated_objects"] = [
            o for o in physics["objects"] if o.get("evaluate", True)
        ]
        physics["all_simulated_stable_fraction"] = float(
            np.mean([o["stable"] for o in physics["objects"]])
        )
        cooked = (
            json.loads((folder / "convex_hulls.json").read_text()) if export else None
        )
        return physics, (folder / "trajectory.npz").read_bytes(), cooked

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=15)
        self.log.close()


def render(request, gpu, isaac_python, work):
    log = Path(work) / "render.log"
    with log.open("w") as handle:
        result = subprocess.run(
            [
                isaac_python,
                str(Path(__file__).with_name("isaac_worker.py")),
                "render",
                "--request",
                str(request),
                "--gpu",
                str(gpu),
            ],
            env=environment(),
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    if result.returncode:
        raise RuntimeError(f"Render failed: {log}\n{log.read_text()[-2500:]}")
