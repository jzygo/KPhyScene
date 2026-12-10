"""USD asset layers and Isaac Sim physics for the complete predicted scene."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt


def _stage(path, root):
    stage = Usd.Stage.CreateNew(str(path))
    prim = UsdGeom.Xform.Define(stage, root).GetPrim()
    stage.SetDefaultPrim(prim)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    return stage


def _vec(values):
    return Gf.Vec3f(*map(float, values))


def _linear_rgb(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _material(stage, color, per_face):
    path = Sdf.Path("/Object/Surface")
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path.AppendChild("PreviewSurface"))
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(_vec(_linear_rgb(np.array(color[:3]))))
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    if per_face:
        for name, reader_id, input_type in (
            ("diffuseColor", "UsdPrimvarReader_float3", Sdf.ValueTypeNames.Float3),
            ("metallic", "UsdPrimvarReader_float", Sdf.ValueTypeNames.Float),
            ("roughness", "UsdPrimvarReader_float", Sdf.ValueTypeNames.Float),
            ("opacity", "UsdPrimvarReader_float", Sdf.ValueTypeNames.Float),
        ):
            reader = UsdShade.Shader.Define(stage, path.AppendChild(name))
            reader.CreateIdAttr(reader_id)
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set(name)
            shader_input = surface.GetInput(name) or surface.CreateInput(name, input_type)
            shader_input.ConnectToSource(reader.CreateOutput("result", input_type))
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return material


def _mesh(stage, path, vertices, faces, material, color, attrs, rigid):
    used, remapped = np.unique(faces, return_inverse=True)
    points = vertices[used].astype(np.float32)
    tris = remapped.reshape(-1, 3).astype(np.int32)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tris.ravel()))
    mesh.CreateExtentAttr([_vec(points.min(axis=0)), _vec(points.max(axis=0))])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)

    corners = points[tris]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = np.zeros_like(points)
    for column in tris.T:
        np.add.at(normals, column, cross)
    length = np.linalg.norm(normals, axis=1)
    normals[length == 0] = (0, 0, 1)
    normals /= np.where(length == 0, 1, length)[:, None]
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

    if attrs is None:
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([_vec(_linear_rgb(np.array(color[:3])))])
    else:
        primvars = UsdGeom.PrimvarsAPI(mesh)
        for column, name in enumerate(("metallic", "roughness", "opacity"), start=3):
            primvars.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.uniform).Set(
                Vt.FloatArray.FromNumpy(np.ascontiguousarray(attrs[:, column])))
        colors = Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(attrs[:, :3]))
        primvars.CreatePrimvar("diffuseColor", Sdf.ValueTypeNames.Float3Array, UsdGeom.Tokens.uniform).Set(colors)
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set(colors)

    prim = mesh.GetPrim()
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull" if rigid else "none")


def _body(stage, path, mass=None):
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    if mass is not None:
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)


def _axis_joint(stage, path, mode, parent, child, origin, axis, limits):
    schema = UsdPhysics.RevoluteJoint if mode == "revolute" else UsdPhysics.PrismaticJoint
    joint = schema.Define(stage, path)
    joint.CreateBody0Rel().SetTargets([parent])
    joint.CreateBody1Rel().SetTargets([child])
    q = Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*axis)).GetQuat()
    orientation = Gf.Quatf(float(q.GetReal()), _vec(q.GetImaginary()))
    # The generated surface is the observed pose. If zero lies beyond the
    # model limits, encode that pose at the closest admissible coordinate.
    initial = float(np.clip(0.0, *limits))
    anchor0, orientation0 = origin, orientation
    if mode == "revolute":
        half = initial * -0.5
        orientation0 = orientation * Gf.Quatf(float(np.cos(half)), Gf.Vec3f(float(np.sin(half)), 0, 0))
        limits = np.rad2deg(limits)
    else:
        anchor0 = np.asarray(origin) - initial * np.asarray(axis)
    joint.CreateLocalPos0Attr(_vec(anchor0))
    joint.CreateLocalPos1Attr(_vec(origin))
    joint.CreateLocalRot0Attr(orientation0)
    joint.CreateLocalRot1Attr(orientation)
    joint.CreateAxisAttr("X")
    joint.CreateLowerLimitAttr(float(limits[0]))
    joint.CreateUpperLimitAttr(float(limits[1]))
    joint.CreateCollisionEnabledAttr(False)


def write_object(path, vertices, faces, owners, joints, color, attrs=None):
    stage = _stage(path, "/Object")
    base = "/Object/Base"
    articulated = bool(joints)
    if attrs is not None:
        attrs[:, :3] = _linear_rgb(attrs[:, :3])
        attrs[attrs[:, 5] >= 0.98, 5] = 1.0
    material = _material(stage, color, attrs is not None)
    if articulated:
        _body(stage, base, mass=1.0)
        anchor = UsdPhysics.FixedJoint.Define(stage, "/Object/Anchor")
        anchor.CreateBody1Rel().SetTargets([base])
        anchor.CreateLocalPos0Attr(Gf.Vec3f(0))
        UsdPhysics.ArticulationRootAPI.Apply(anchor.GetPrim())
    else:
        UsdGeom.Xform.Define(stage, base)
    static = owners == 0
    if static.any():
        _mesh(stage, f"{base}/Surface", vertices, faces[static], material, color,
              attrs[static] if attrs is not None else None, articulated)

    for joint in joints:
        label = joint["link"]
        body = f"/Object/Link_{label:04d}"
        joint_path = f"/Object/Joint_{label:04d}"
        _body(stage, body)
        moving = owners == label
        _mesh(stage, f"{body}/Surface", vertices, faces[moving], material, color,
              attrs[moving] if attrs is not None else None, rigid=True)
        origin, axis, limits = joint["origin"], joint["axis"], joint["range"]
        if joint["type"] == "cylindrical":
            intermediate = f"/Object/Translation_{label:04d}"
            _body(stage, intermediate, mass=0.1)
            _axis_joint(stage, joint_path + "_slide", "prismatic", base, intermediate, origin,
                        joint["translation_axis"], joint["translation_range"])
            _axis_joint(stage, joint_path + "_rotate", "revolute", intermediate, body, origin, axis, limits)
        else:
            _axis_joint(stage, joint_path, joint["type"], base, body, origin, axis, limits)
    stage.GetRootLayer().Save()


def _camera(stage, path, matrix, k, resolution, clipping):
    camera = UsdGeom.Camera.Define(stage, path)
    camera.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(matrix).T.ravel().tolist()))
    width, height = resolution
    focal = 36.0 * k[0, 0] / width
    camera.CreateFocalLengthAttr(float(focal))
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(float(focal * height / k[1, 1]))
    camera.CreateHorizontalApertureOffsetAttr(float(focal * (width / 2 - k[0, 2]) / k[0, 0]))
    camera.CreateVerticalApertureOffsetAttr(float(focal * (k[1, 2] - height / 2) / k[1, 1]))
    camera.CreateClippingRangeAttr(Gf.Vec2f(*clipping))
    return camera


def write_scene(path, captures, transforms, architecture=()):
    stage = _stage(path, "/World")
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    UsdGeom.Scope.Define(stage, "/World/Objects")
    for transform in transforms:
        prim_path = f"/World/Objects/{path_name(transform['asset'])}"
        obj = UsdGeom.Xform.Define(stage, prim_path)
        obj.GetPrim().GetReferences().AddReference("./" + transform["asset"])
        pos = transform["world_from_usd_asset"][:3, 3]
        obj.AddTranslateOp().Set(Gf.Vec3d(*pos))
        anchor = UsdPhysics.FixedJoint.Get(stage, prim_path + "/Anchor")
        if anchor:
            anchor.GetLocalPos0Attr().Set(_vec(pos))
    if architecture:
        UsdGeom.Scope.Define(stage, "/World/Architecture")
        color = (0.58, 0.59, 0.60, 1.0)
        material = _material(stage, color, False)
        for index, surface in enumerate(architecture):
            _mesh(stage, f"/World/Architecture/Surface_{index:04d}", np.asarray(surface["vertices"]),
                  np.asarray(surface["faces"]), material, color, None, rigid=False)

    low = np.min([t["world_bounds"][0] for t in transforms], axis=0)
    high = np.max([t["world_bounds"][1] for t in transforms], axis=0)
    centre = Gf.Vec3d(*((low + high) / 2))
    radius = max(float(np.linalg.norm(high - low)), 0.5)
    eye = centre + Gf.Vec3d(0.95, -1.20, 0.85) * radius
    overview = Gf.Matrix4d().SetLookAt(eye, centre, Gf.Vec3d(0, 0, 1)).GetInverse()
    camera = UsdGeom.Camera.Define(stage, "/World/Overview")
    camera.AddTransformOp().Set(overview)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, max(100, radius * 8)))
    camera.CreateFocalLengthAttr(38.0)
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(36.0)

    UsdGeom.Scope.Define(stage, "/World/InputCameras")
    for index, capture in enumerate(captures):
        for view, frame in enumerate(capture.frames):
            camera = frame["camera"]
            matrix = np.asarray(camera["camera_to_world"]) @ np.diag((1, -1, -1, 1))
            _camera(stage, f"/World/InputCameras/Capture_{index:03d}_View_{view:02d}", matrix,
                    np.asarray(camera["intrinsic"]), camera["resolution"], (0.01, max(100, radius * 8)))
    dome = UsdLux.DomeLight.Define(stage, "/World/Fill")
    dome.CreateIntensityAttr(340.0)
    light = UsdLux.DistantLight.Define(stage, "/World/Key")
    light.CreateIntensityAttr(1700.0)
    light.CreateAngleAttr(4.0)
    UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(32, -27, -18))
    stage.GetRootLayer().Save()


def path_name(asset):
    return Tf.MakeValidIdentifier(Path(asset).stem)


def validate_scene(path, transforms, predictions):
    stage = Usd.Stage.Open(str(path))
    if not stage or stage.GetDefaultPrim().GetPath() != Sdf.Path("/World"):
        raise RuntimeError(f"USD scene could not be composed: {path}")
    for transform, result in zip(transforms, predictions, strict=True):
        root = stage.GetPrimAtPath(f"/World/Objects/{path_name(transform['asset'])}")
        meshes = [UsdGeom.Mesh(p) for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)]
        face_count = sum(len(mesh.GetFaceVertexCountsAttr().Get()) for mesh in meshes)
        if not face_count or face_count != sum(result["link_face_counts"]):
            raise RuntimeError(f"Incomplete USD geometry for {transform['object_id']}")
        joints = [UsdPhysics.Joint(p) for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)]
        expected = sum(2 if joint["type"] == "cylindrical" else 1 for joint in result["joints"])
        if len(joints) != expected + bool(expected):
            raise RuntimeError(f"Incomplete USD joints for {transform['object_id']}")
        for joint in joints:
            targets = joint.GetBody0Rel().GetTargets() + joint.GetBody1Rel().GetTargets()
            if not targets or any(not stage.GetPrimAtPath(target).HasAPI(UsdPhysics.RigidBodyAPI) for target in targets):
                raise RuntimeError(f"Unresolved USD joint targets: {joint.GetPath()}")
