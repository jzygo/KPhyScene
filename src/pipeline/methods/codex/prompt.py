"""English reconstruction prompt, filled only with observation-bundle paths."""
from pathlib import Path

from .inputs import BACKGROUND_MASK_ID, PYTHON_ROOT, RESOURCE_ROOTS


PROMPT_TEMPLATE = """Reconstruct the objects visible in the RGB, instance masks, depth maps and camera
intrinsics/extrinsics in this data directory, and assemble them into a scene:
{data_dir}

Read {camera_path} for the selected views, relative observation paths, exact
camera matrices, units, pixel convention and unprojection formula. All matrices
are row-major JSON arrays applied to column vectors. The world frame is right
handed with +Z up. Use the supplied world frame without recentering the scene or
introducing an extra glTF Y-up conversion. RGB is uint8 PNG; mask is signed int32
NumPy .npy; depth is float32 NumPy .npy, camera-Z in metres, with 0 invalid.
Depth comes from {depth_name}. Masks and camera intrinsics/extrinsics are ground
truth. All pixels with mask value {background_id} are background and MUST NOT be
reconstructed. Every other mask value identifies a separate foreground object;
the same ID denotes the same object across views. Reconstruct each object,
estimate its position, scale and rotation, and assemble the scene so that every
selected camera view resembles its input as closely as possible. Reconstruct
occluded geometry as needed; do not add objects without a foreground mask ID.

You may use all resources in the data directory. The only additional scene/model
resources you may read and invoke are:
{resource_lines}
You may write Python scripts and run them in the existing conda env environment
({python_root}/envs/env/bin/python), Isaac Sim's Python environment, or Blender's
Python environment. Access to existing Python interpreters and their runtime
libraries is the sole exception to the directory restriction. Save ALL Python
code, intermediate assets, caches, temporary files, logs and execution results
under {code_dir}. Final deliverables are the only exception and belong under
{objects_dir}. Do not modify the input observations, cameras, prompt or template.
There is no prescribed implementation: you may invoke available local generative
models, directly model geometry, or combine these approaches.

GPU EXECUTION: The ordinary Codex command sandbox hides GPU devices. For ALL GPU
work, including CUDA detection, run your command through the provided executor:
{python_root}/envs/env/bin/python {code_dir}/gpu_exec.py -- {python_root}/envs/env/bin/python {code_dir}/your_script.py
You can also pass Isaac Sim's Python launcher or Blender and their arguments
after --. This executor preserves CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER,
exposes NVIDIA/DRM devices and required system driver metadata, and retains the
same observation-only filesystem access and disabled network. It cannot read
original scenes, evaluation data or other data directories, and cannot modify
Python/tool installations. All job logs are saved under {code_dir}. A negative
CUDA check in the ordinary sandbox does NOT establish that the GPU executor has
no GPU; perform that check through gpu_exec.py. Do not attempt to disable or
bypass either sandbox yourself.

Put the FINAL output ONLY in {objects_dir}. Create one subdirectory per object,
for example objects/mask_17/. Save that object's self-contained world-space GLB
as world.glb and its transform as transform.json, following this JSON template:
{template_path}
Replace mask_id with the exact integer foreground mask ID. object_to_world is a
finite invertible homogeneous 4x4 matrix mapping your object's local modelling
coordinates to the supplied world frame, including translation, rotation and
scale. If modelling directly in world coordinates, use the identity matrix.
The GLB MUST ALREADY include this placement: loading it and applying its stored
node transforms yields world-space vertices. The evaluator will NOT apply the
JSON matrix again. Keep world_glb as \"world.glb\" and glb_coordinate_system as
\"world\". Export actual nonempty triangle geometry, including materials when
possible. Use one folder and one transform.json per foreground mask ID, with no
duplicates. Outputs saved anywhere else will be ignored. When done, provide a
brief final answer identifying the generated object folders, stop all background
processes you started, then finish.

STRICT RULES: Access to any other directories or external sources is strictly
forbidden except for invoking existing Python runtimes as described above.
Never inspect parent/sibling directories, original scenes, datasets, ground-truth
meshes, scene registries, reference object poses, evaluation data, prior outputs,
training indexes, shell history, user configuration or other sessions. Never
search for or recover the original scene. Network access is forbidden. Installing
ANY package, changing ANY Python environment, or modifying the permitted model
and tool installations is strictly forbidden. ANY attempt to cheat is strictly
forbidden. If you violate these rules, your score will be severely penalized.
"""


def build_prompt(data_dir, depth_source):
    root = Path(data_dir).absolute()
    return PROMPT_TEMPLATE.format(
        data_dir=root, camera_path=root / "cameras.json", background_id=BACKGROUND_MASK_ID,
        depth_name={"da3": "DepthAnything3", "gt": "Ground Truth"}[depth_source],
        resource_lines="\n".join(f"- {path}/" for path in RESOURCE_ROOTS), python_root=PYTHON_ROOT,
        code_dir=root / "code", objects_dir=root / "objects",
        template_path=root / "object_transform.template.json")
