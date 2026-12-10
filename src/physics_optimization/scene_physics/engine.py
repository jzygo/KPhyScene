"""Run with Isaac Sim python.sh. Uses installed PhysX APIs, CPU TGS, real mesh colliders."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1]),
    str(Path(__file__).resolve().parents[2]),
]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def input_signature(path):
    manifest = read_json(path)
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                k: v
                for k, v in manifest.items()
                if k not in {"objects", "architecture", "static_context"}
            },
            sort_keys=True,
        ).encode()
    )
    files = [manifest["architecture"], *[o["mesh"] for o in manifest["objects"]]]
    if manifest.get("static_context"):
        files.append(manifest["static_context"])
    files.extend(
        o["collision_hulls"] for o in manifest["objects"] if o.get("collision_hulls")
    )
    for filename in files:
        with Path(filename).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    digest.update(
        json.dumps(
            [{k: v for k, v in o.items() if k != "mesh"} for o in manifest["objects"]],
            sort_keys=True,
        ).encode()
    )
    return digest.hexdigest()


def run_job(path, *, dt=1 / 120, duration=5.0, perturb_duration=2.0, unit_scale=1.0):
    import carb
    import omni.physx
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils

    path = Path(path)
    manifest = read_json(path)
    signature = input_signature(path)
    settings = manifest.get("simulation_settings", {})
    dt = float(settings.get("dt", dt))
    duration = float(settings.get("rest_seconds", duration))
    perturb_duration = float(settings.get("perturb_seconds", perturb_duration))
    unit_scale = float(settings.get("unit_scale", unit_scale))
    static_friction = float(settings.get("static_friction", 0.6))
    dynamic_friction = float(settings.get("dynamic_friction", 0.5))
    compact = bool(settings.get("compact", False))
    record_trajectory = bool(settings.get("record_trajectory", not compact))
    max_hulls = int(settings.get("max_convex_hulls", 32))
    voxel_resolution = int(settings.get("voxel_resolution", 100000))
    hull_vertex_limit = int(settings.get("hull_vertex_limit", 64))
    shrink_wrap = bool(settings.get("convex_shrink_wrap", True))
    decomposition_error = float(settings.get("convex_error_percentage", 10.0))
    min_thickness = float(settings.get("convex_min_thickness", 0.0001))
    dest = path.parent
    started = time.perf_counter()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    scene = UsdPhysics.Scene.Define(stage, "/physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    physics = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physics.CreateEnableGPUDynamicsAttr(False)
    physics.CreateBroadphaseTypeAttr("MBP")
    physics.CreateSolverTypeAttr("TGS")
    physics.CreateEnableCCDAttr(True)
    physics.CreateTimeStepsPerSecondAttr(round(1 / dt))
    physics.CreateEnableEnhancedDeterminismAttr(True)
    material = UsdShade.Material.Define(stage, "/material")
    mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    mat.CreateStaticFrictionAttr(static_friction)
    mat.CreateDynamicFrictionAttr(dynamic_friction)
    mat.CreateRestitutionAttr(0.0)
    length = manifest["length"] * unit_scale
    contact_offset = max(
        float(settings.get("contact_offset_over_length", 0.0002)) * length, 1.0e-5
    )

    def mesh_prim(
        mesh_path, data, center=None, dynamic=False, approximation="convexDecomposition"
    ):
        mesh = UsdGeom.Mesh.Define(stage, mesh_path)
        vertices = np.asarray(data["vertices"]) * unit_scale
        if center is not None:
            vertices -= center
        mesh.CreatePointsAttr(vertices.astype(np.float32).tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(data["faces"]))
        mesh.CreateFaceVertexIndicesAttr(np.asarray(data["faces"]).ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        collision = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
        collision.CreateContactOffsetAttr(contact_offset)
        collision.CreateRestOffsetAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
            material, materialPurpose="physics"
        )
        if dynamic:
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
                approximation
            )
            if approximation == "convexDecomposition":
                decomposition = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(
                    mesh.GetPrim()
                )
                decomposition.CreateMaxConvexHullsAttr(max_hulls)
                decomposition.CreateHullVertexLimitAttr(hull_vertex_limit)
                decomposition.CreateVoxelResolutionAttr(voxel_resolution)
                # Voxel hulls otherwise extend beyond the graphics mesh by
                # roughly a voxel, visibly lifting props above thin shelves.
                decomposition.CreateShrinkWrapAttr(shrink_wrap)
                decomposition.CreateErrorPercentageAttr(decomposition_error)
                decomposition.CreateMinThicknessAttr(min_thickness)
            elif approximation == "convexHull":
                convex = PhysxSchema.PhysxConvexHullCollisionAPI.Apply(mesh.GetPrim())
                convex.CreateHullVertexLimitAttr(hull_vertex_limit)
                convex.CreateMinThicknessAttr(min_thickness)
        else:
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(
                "none"
            )
        return mesh

    architecture = np.load(manifest["architecture"])
    mesh_prim("/architecture", architecture)
    if manifest.get("static_context"):
        mesh_prim("/diagnostic_context", np.load(manifest["static_context"]))
    bodies, centers = [], []
    for obj in manifest["objects"]:
        data = np.load(obj["mesh"])
        source_vertices = np.asarray(data["vertices"])
        source_center = (source_vertices.min(0) + source_vertices.max(0)) / 2
        scale = np.asarray(obj.get("scale_xyz", [1.0, 1.0, 1.0]))
        vertices = (
            (source_vertices - source_center) * scale + source_center
        ) * unit_scale
        center = np.asarray(obj.get("initial_position", source_center)) * unit_scale
        local_data = dict(
            vertices=(source_vertices - source_center) * scale + source_center,
            faces=data["faces"],
        )
        root_path = f"/body_{obj['index']:04d}"
        root = UsdGeom.Xform.Define(stage, root_path)
        root.AddTranslateOp().Set(Gf.Vec3d(*center))
        initial_quat = obj.get("initial_quaternion_wxyz", [1.0, 0.0, 0.0, 0.0])
        if "initial_quaternion_wxyz" in obj:
            root.AddOrientOp().Set(
                Gf.Quatf(float(initial_quat[0]), Gf.Vec3f(*initial_quat[1:]))
            )
        body = UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        if obj["anchored"] and settings.get("mount_mode") == "kinematic":
            body.CreateKinematicEnabledAttr(True)
        body.CreateVelocityAttr(Gf.Vec3f(0))
        body.CreateAngularVelocityAttr(Gf.Vec3f(0))
        rb = PhysxSchema.PhysxRigidBodyAPI.Apply(root.GetPrim())
        rb.CreateSolverPositionIterationCountAttr(32)
        rb.CreateSolverVelocityIterationCountAttr(8)
        rb.CreateEnableCCDAttr(
            not (obj["anchored"] and settings.get("mount_mode") == "kinematic")
        )
        rb.CreateMaxDepenetrationVelocityAttr(float(2 * np.sqrt(9.81 * length)))
        mass = max(float(np.prod(vertices.max(0) - vertices.min(0))) * 300.0, 0.01)
        UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(mass)
        if obj.get("collision_hulls"):
            hulls = read_json(obj["collision_hulls"])
            for hidx, h in enumerate(hulls):
                faces = []
                indices = h["indices"]
                for p in h["polygons"]:
                    ids = indices[p["start"] : p["start"] + p["count"]]
                    faces.extend(
                        [[ids[0], ids[k], ids[k + 1]] for k in range(1, len(ids) - 1)]
                    )
                mesh_prim(
                    root_path + f"/hull_{hidx}",
                    dict(vertices=np.asarray(h["vertices"]) * scale, faces=faces),
                    dynamic=True,
                    approximation="convexHull",
                )
        else:
            mesh_prim(
                root_path + "/collider",
                local_data,
                source_center * unit_scale,
                dynamic=True,
            )
        PhysxSchema.PhysxContactReportAPI.Apply(root.GetPrim()).CreateThresholdAttr(0.0)
        if obj["anchored"] and settings.get("mount_mode") != "kinematic":
            joint = UsdPhysics.FixedJoint.Define(stage, f"/mount_{obj['index']:04d}")
            joint.CreateBody1Rel().SetTargets([Sdf.Path(root_path)])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*center))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0))
            joint.CreateLocalRot0Attr(
                Gf.Quatf(float(initial_quat[0]), Gf.Vec3f(*initial_quat[1:]))
            )
            joint.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0)))
        bodies.append(root.GetPrim())
        centers.append(center)
    if not compact:
        stage.GetRootLayer().Export(str(dest / "initial.usda"))
    contact_steps = []
    current_contact = []

    def on_contact(headers, contacts):
        for c in contacts:
            if math.isfinite(c.separation):
                current_contact.append(max(0.0, -float(c.separation)))

    iface = omni.physx.get_physx_simulation_interface()
    px = omni.physx.get_physx_interface()
    px.set_thread_count(4)
    subscription = iface.subscribe_contact_report_events(on_contact)
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)

    def export_convexes():
        from pxr import PhysicsSchemaTools
        from omni.kit.app import get_app

        cooked = []
        for obj in manifest["objects"]:
            result = {}

            def receive(status, convexes):
                result["status"] = str(status)
                result["hulls"] = [
                    dict(
                        vertices=[list(v) for v in h.vertices],
                        indices=list(h.indices),
                        polygons=[
                            dict(
                                plane=list(p.plane),
                                count=p.num_vertices,
                                start=p.index_base,
                            )
                            for p in h.polygons
                        ],
                    )
                    for h in convexes
                ]

            for attempt in range(100):
                omni.physx.get_physx_cooking_interface().request_convex_collision_representation(
                    stage_id=stage_id.ToLongInt(),
                    collision_prim_id=PhysicsSchemaTools.sdfPathToInt(
                        f"/body_{obj['index']:04d}/collider"
                    ),
                    run_asynchronously=False,
                    on_result=receive,
                )
                if result.get("hulls"):
                    break
                get_app().update()
            if not result.get("hulls"):
                raise RuntimeError(f"No cooked convexes for {obj['index']}: {result}")
            cooked.append(dict(index=obj["index"], **result))
        write_json(dest / "convex_hulls.json", cooked)

    if not iface.attach_stage(stage_id.ToLongInt()):
        raise RuntimeError("PhysX refused to attach stage")
    trajectories, rotations, velocities, times = [], [], [], []

    def capture(t):
        xforms = UsdGeom.XformCache()
        positions, quats, speed = [], [], []
        for prim in bodies:
            matrix = xforms.GetLocalToWorldTransform(prim)
            positions.append(list(matrix.ExtractTranslation()))
            quat = matrix.ExtractRotationQuat()
            quats.append([quat.GetReal(), *quat.GetImaginary()])
            speed.append(list(UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr().Get()))
        trajectories.append(positions)
        rotations.append(quats)
        velocities.append(speed)
        times.append(t)

    try:
        capture(0.0)
        steps = round(duration / dt)
        pulse_steps = round(perturb_duration / dt)
        for step in range(steps + pulse_steps):
            if step == steps:
                # Identical deterministic small horizontal kick, scaled dimensionlessly.
                for obj, prim in zip(manifest["objects"], bodies):
                    if not obj["anchored"]:
                        direction = 1.0 if obj["index"] % 2 else -1.0
                        UsdPhysics.RigidBodyAPI(prim).GetVelocityAttr().Set(
                            Gf.Vec3f(direction * 0.02 * np.sqrt(9.81 * length), 0, 0)
                        )
            current_contact.clear()
            iface.simulate(dt, step * dt)
            iface.fetch_results()
            px.update_transformations(False, True, True)
            if step == 0 and settings.get("export_hulls"):
                export_convexes()
            contact_steps.append(
                dict(
                    step=step,
                    max_depth=max(current_contact, default=0.0),
                    mean_depth=float(np.mean(current_contact))
                    if current_contact
                    else 0.0,
                    contact_count=len(current_contact),
                )
            )
            if (step + 1) % 6 == 0 or step + 1 in {steps, steps + pulse_steps}:
                capture((step + 1) * dt)
        if not compact:
            stage.GetRootLayer().Export(str(dest / "final.usda"))
    finally:
        iface.detach_stage()
        subscription = None
        cache.Erase(stage_id)
    positions, quats, speeds, times = map(
        np.asarray, (trajectories, rotations, velocities, times)
    )
    if not np.isfinite(positions).all() or not np.isfinite(quats).all():
        raise RuntimeError("Nonfinite simulated trajectory")
    if record_trajectory:
        np.savez_compressed(
            dest / "trajectory.npz",
            times=times,
            positions=positions,
            quaternions_wxyz=quats,
            velocities=speeds,
            initial_centers=centers,
        )
    rest_mask = times <= duration + 1.0e-8
    rest = positions[rest_mask]
    drift = np.linalg.norm(rest - rest[0], axis=2)
    dot = np.abs(np.sum(quats[rest_mask] * quats[0], axis=2))
    angles = np.rad2deg(2 * np.arccos(np.clip(dot, 0, 1)))
    tail_mask = (times >= duration - 1.0) & rest_mask
    tail_positions, tail_quats = positions[tail_mask], quats[tail_mask]
    tail_drift = np.linalg.norm(tail_positions - tail_positions[0], axis=2)
    tail_angles = np.rad2deg(
        2 * np.arccos(np.clip(np.abs(np.sum(tail_quats * tail_quats[0], axis=2)), 0, 1))
    )
    pulse = positions[~rest_mask]
    pulse_drift = np.linalg.norm(pulse - rest[-1], axis=2)
    objects = []
    for i, obj in enumerate(manifest["objects"]):
        max_drift = float(drift[:, i].max())
        max_angle = float(angles[:, i].max())
        objects.append(
            dict(
                **obj,
                max_drift=max_drift,
                max_drift_over_length=max_drift / length,
                final_drift=float(drift[-1, i]),
                max_rotation_deg=max_angle,
                final_speed=float(np.linalg.norm(speeds[rest_mask][-1, i])),
                stable=bool(max_drift < 0.02 * length and max_angle < 5.0),
                settled_last_second=bool(
                    tail_drift[:, i].max() < 0.02 * length
                    and tail_angles[:, i].max() < 5.0
                ),
                fallen=bool(np.min(rest[:, i, 2] - rest[0, i, 2]) < -0.10 * length),
                perturb_max_drift_over_length=float(pulse_drift[:, i].max() / length),
            )
        )
    dynamic = [o for o in objects if not o["anchored"] and o.get("evaluate", True)]

    def mean(key):
        return float(np.mean([o[key] for o in dynamic])) if dynamic else None

    initial_contacts = contact_steps[: round(0.25 / dt)]
    final_contacts = contact_steps[round((duration - 1) / dt) : round(duration / dt)]
    report = dict(
        status="complete",
        scene_id=manifest["scene_id"],
        engine="Isaac Sim 6.0.1-rc.7 / PhysX CPU TGS",
        input_signature=signature,
        protocol=dict(
            dt=dt,
            rest_seconds=duration,
            perturb_seconds=perturb_duration,
            gravity=9.81,
            meters_per_source_unit=unit_scale,
            physical_scale_available=False,
            friction_static=static_friction,
            friction_dynamic=dynamic_friction,
            restitution=0.0,
            density=300.0,
            collider=f"input triangle mesh + surface-fitted PhysX convex decomposition <={max_hulls} hulls, {hull_vertex_limit} vertices/hull, voxel resolution {voxel_resolution}",
            convex_shrink_wrap=shrink_wrap,
            convex_error_percentage=decomposition_error,
            convex_min_thickness=min_thickness,
            contact_offset=contact_offset,
            rest_offset=0.0,
            mounts=(
                (
                    "D3 wall/ceiling immovable kinematic mounts; excluded from dynamic stability rate"
                    if settings.get("mount_mode") == "kinematic"
                    else "same original forest wall/ceiling fixed joints before and after; excluded from dynamic stability rate"
                )
                if any(o["anchored"] for o in manifest["objects"])
                else "none; all foreground bodies dynamic"
            ),
            stable="maximum rest displacement <0.02*scene_length and maximum rotation <5 degrees",
            fallen="vertical drop >0.10*scene_length",
            pulse="after rest: horizontal velocity 0.02*sqrt(g*scene_length), deterministic alternating X direction",
        ),
        dynamic_count=len(dynamic),
        anchored_count=sum(o["anchored"] for o in objects),
        object_count=len(objects),
        auxiliary_count=sum(not o.get("evaluate", True) for o in objects),
        metrics=dict(
            stable_fraction=mean("stable"),
            fallen_fraction=mean("fallen"),
            settled_last_second_fraction=mean("settled_last_second"),
            mean_max_drift_over_length=mean("max_drift_over_length"),
            mean_max_rotation_deg=mean("max_rotation_deg"),
            mean_final_speed=mean("final_speed"),
            perturb_mean_max_drift_over_length=mean("perturb_max_drift_over_length"),
            initial_max_penetration_over_length=max(
                c["max_depth"] for c in initial_contacts
            )
            / length,
            final_mean_contact_depth_over_length=float(
                np.mean([c["mean_depth"] for c in final_contacts])
            )
            / length,
            total_contact_samples=sum(c["contact_count"] for c in contact_steps),
        ),
        objects=objects,
        elapsed_seconds=time.perf_counter() - started,
    )
    if signature != input_signature(path):
        raise RuntimeError(
            "Simulation inputs changed during the rollout; result discarded"
        )
    if not compact:
        write_json(dest / "contact_steps.json", contact_steps)
    write_json(dest / "stability.json", report)
    print(
        f"PHYSX {path}: stable {report['metrics']['stable_fraction']}, drift {report['metrics']['mean_max_drift_over_length']}, {time.perf_counter() - started:.1f}s",
        flush=True,
    )
