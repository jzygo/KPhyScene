<div align="center">

# KPhyScene: Kinematics-Aware Physical 3D Scene Generation and Assembly from Images

[![Paper](https://img.shields.io/badge/Paper-Release%20Soon-b31b1b.svg)](#release-status)
[![Project Page](https://img.shields.io/badge/Project%20Page-KPhyScene-blue.svg)](https://jzygo.github.io/KPhyScene-website/)
[![Models](https://img.shields.io/badge/Models-Release%20Soon-orange.svg)](#pretrained-checkpoints)
[![UniArticulation-136K](https://img.shields.io/badge/Dataset-UniArticulation--136K-green.svg?logo=huggingface)](https://huggingface.co/datasets/jzygo/UniArticulation-136K)
[![ArticulateRoom-20K](https://img.shields.io/badge/Dataset-ArticulateRoom--20K-green.svg?logo=huggingface)](https://huggingface.co/datasets/jzygo/ArticulateRoom-20K)

*Official implementation of **KPhyScene**, a unified framework for generating physically stable, assembled 3D scenes with joint-level kinematic annotations from single-view or multi-view indoor images.*

</div>

---

## Overview

Flexible reconstruction and generation of high-fidelity 3D scenes that support fine-grained interaction are becoming increasingly important for embodied intelligence. Existing methods for assembled scene generation mostly treat each object as a single rigid body. Limited geometric quality in their generated meshes degrades downstream part segmentation and kinematic inference, while dataset biases lead existing articulation models to predict spurious joints for rigid objects. We present KPhyScene, a framework that generates assembled 3D scenes with joint-level kinematic annotations from indoor scene images and camera parameters. Its core idea is to improve generated geometry for downstream articulation inference, redesign part segmentation, and integrate topology and geometric priors into joint decoding. First, KPhyScene decouples global translation from local rotation and scale, and incorporates multi-view visual and 3D geometric conditions to improve layout accuracy and object geometry. Optimization under physical constraints further improves simulation stability. Second, we introduce a topology-driven part segmentation paradigm based on a geodesic graph neural network, and inject topological information into articulation generation to improve movable-part segmentation and kinematic parameter prediction. Third, we introduce a large-scale dataset comprising 136,232 distinct objects with complete kinematic annotations and approximately 20,000 interactive scenes. Experiments demonstrate that KPhyScene outperforms existing open-source baselines across scene generation, part segmentation, and articulation inference. Our publicly available code and datasets provide an effective and open baseline for interactive 3D scene generation.

![KPhyScene pipeline with global object localization, object generation, part segmentation and kinematic decoding, and scene placement optimization](assets/readme/pipeline.png)

---

## Release Status

- [x] Official codebase for localization, 3-stage object generation, GePa + kinematic decoding, physics optimization, evaluation pipeline, and end-to-end inference
- [ ] **Paper (arXiv / PDF)** — *Release Soon*
- [x] **[Project Page](https://jzygo.github.io/KPhyScene-website/)**
- [ ] **Pretrained Model Checkpoints** — *Release Soon*
- [x] **[UniArticulation-136K](https://huggingface.co/datasets/jzygo/UniArticulation-136K)** — object dataset
- [x] **[ArticulateRoom-20K](https://huggingface.co/datasets/jzygo/ArticulateRoom-20K)** — scene dataset

---

## Repository Structure

```text
.
├── pyproject.toml
├── README.md
├── assets/readme/pipeline.png
└── src/
    ├── depth_to_translation/          # Stage 1 (Localization): Scene Transformer for global complete-object center prediction
    ├── multi_view_trellisv2_common/   # Shared coordinate adapters, DA3/GT depth providers, view selection, dataset I/O
    ├── multi_view_trellisv2_stage1/   # Object Generation Stage 1: Geometry-conditioned coarse structure flow (64^3 / 16^3)
    ├── multi_view_trellisv2_stage2/   # Object Generation Stage 2: Multi-view sparse shape SLat flow (512^3 / 32^3)
    ├── multi_view_trellisv2_stage3/   # Object Generation Stage 3: Multi-view 6-channel PBR material SLat flow
    ├── joint_decoder/                 # GePa surface-graph encoder (part_segmentation_v3) & topology-injected kinematic decoder (pat_graph)
    ├── physics_optimization/          # Support-relation inference, SLSQP constrained placement, and Isaac Sim/PhysX settling
    ├── pipeline/                      # Unified multi-method scene reconstruction, scene alignment, and metric evaluation
    └── infer/                         # End-to-end interactive scene inference CLI (USD, GLB, joints, physics, visualizations)
```

---

## Installation

### 1. Core Python Environment

KPhyScene requires **Linux**, **Python >= 3.10**, and a **CUDA-capable GPU**.

```bash
git clone https://github.com/jzygo/KPhyScene.git
cd KPhyScene

conda create -n kphyscene python=3.10 -y
conda activate kphyscene

# Install PyTorch matching your CUDA toolkit (example: CUDA 12.4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install core package in editable mode
pip install -e .
```

### 2. Component Dependencies

Depending on which stages you run, install the corresponding dependencies:

- **Object Generation Stages 1–3 (`multi_view_trellisv2_stage1/2/3`)**:
  Requires the upstream **TRELLIS.2** runtime and its sparse 3D extensions (`o_voxel`, `spconv`, `flash_attn`), **DepthAnything3**, **DINOv3** (`transformers`), and **VecSetX** (plus optional `torch_cluster` for batched CUDA FPS).
- **Part Segmentation & Kinematic Decoding (`src/joint_decoder`)**:
  ```bash
  pip install -r src/joint_decoder/requirements.txt
  ```
  > **Note**: Both `part_segmentation_v3/native.cpp` (GePa) and `pat_graph/native.cpp` (decoder surface graph) compile lightweight C++/OpenMP extensions automatically via `pybind11` on first use (requires a C++ compiler with OpenMP support).
- **Support-Constrained Physics Optimization (`src/physics_optimization`)**:
  Uses an isolated virtual environment (`.venv`) to avoid version conflicts with the shared training environment:
  ```bash
  python -m venv src/physics_optimization/.venv
  src/physics_optimization/.venv/bin/pip install -r src/physics_optimization/requirements.txt
  ```
- **External Simulation & Rendering Tools**:
  - **NVIDIA Isaac Sim / PhysX**: Required for physical placement simulation, 120 Hz settling/perturbation verification, and `scene.usdc` export (`--physics` / `src/physics_optimization`).
  - **Blender** *(optional)*: Used for Cycles visualization renders in `src/infer` and on-demand RGB re-rendering in `multi_view_trellisv2_stage3` when `data.use_pre_rendered_rgb: false`.

---

## Pretrained Checkpoints

> **Status: Release Soon.** Download links and automated setup instructions for all KPhyScene checkpoints will be posted here upon release.

### KPhyScene Checkpoints *(Release Soon)*

| Component | Package | Description | Status |
| :--- | :--- | :--- | :---: |
| **Global Object Localization (DTT)** | `src/depth_to_translation` | 12-layer scene Transformer for complete-object center prediction | Release Soon |
| **Object Generation — Stage 1** | `src/multi_view_trellisv2_stage1` | Geometry-conditioned coarse structure flow (`64³` / `16³` latent) | Release Soon |
| **Object Generation — Stage 2** | `src/multi_view_trellisv2_stage2` | Multi-view detailed sparse geometry SLat flow (`512³` / `32³`) | Release Soon |
| **Object Generation — Stage 3** | `src/multi_view_trellisv2_stage3` | Multi-view 6-channel PBR material SLat flow | Release Soon |
| **GePa Part Encoder (`v3`)** | `src/joint_decoder` | Geodesic surface-graph part encoder (4,096 anchors, 18 blocks) | Release Soon |
| **Kinematic Decoder** | `src/joint_decoder` | Topology-injected point–part kinematic decoder (`PAT-B + pat_graph`) | Release Soon |
| **Support Relation Model** | `src/physics_optimization` | Fine-tuned `d3-mini` LoRA decision model for inter-object support forests | Release Soon |

### Upstream Foundation Backbones

Training and inference also build on the following pretrained third-party models (configure their local paths in the YAML configs and `src/infer/config.py`):

- **DepthAnything3**: `DA3NESTED-GIANT-LARGE-1.1`
- **DINOv3**: Frozen visual feature encoder
- **VecSetX**: Frozen point-cloud encoder (`checkpoint-110.pth`)
- **TRELLIS.2**: `TRELLISv2-4B` (`ss_flow_img_dit_1_3B_64_bf16`, `slat_flow_img2shape_dit_1_3B_512_bf16`, `slat_flow_imgshape2tex_dit_1_3B_512_bf16`, `shape_enc/dec_next_dc_f16c32_fp16`, `tex_enc/dec_next_dc_f16c32_fp16`) and `TRELLIS-image-large` (`ss_enc/dec_conv3d_16l8_fp16`)

> **Configuration Note**: Default checkpoint, dataset, Python, Blender, and Isaac Sim paths in the YAML configs (`src/*/config*.yaml`) and `src/infer/config.py` are placeholders from our training environment. Update these paths to match your local setup (or override them via CLI arguments) before running.

---

## Quick Start: End-to-End Scene Inference

The `src/infer` package provides a single CLI for running the full KPhyScene pipeline—object localization, geometry & optional PBR material generation, joint-level articulation decoding (`--joints`), support-constrained physical optimization (`--physics`), and Isaac Sim USD export.

### 1. Reconstruct a Custom RGB-D or RGB Scene

Prepare a JSON manifest (`input.json`) describing 1–16 views of a scene:

```json
{
  "scene_id": "example_room",
  "frames": [
    {
      "rgb": "rgb/0000.png",
      "instance_id": "mask/0000.png",
      "depth": "depth/0000.png",
      "camera": {
        "intrinsic": [[440, 0, 256], [0, 440, 256], [0, 0, 1]],
        "camera_to_world": [
          [1, 0, 0, 0],
          [0, 0, 1, 0],
          [0, -1, 0, 1.5],
          [0, 0, 0, 1]
        ]
      }
    }
  ],
  "architecture": [
    {"category": "floor", "center": [0, 0, -0.05], "size": [5, 4, 0.1]}
  ]
}
```

**Input Conventions**:
- **Views**: 1–16 frames per capture group.
- **Instance Masks**: Single-channel nonnegative integer raster (`0` = background; foreground IDs consistent across views).
- **Cameras**: OpenCV axes (`+X` right, `+Y` down, `+Z` forward), `camera_to_world` 4×4 matrix in a right-handed **Z-up metric** world coordinate system, with pixel centers at `(x + 0.5, y + 0.5)`.
- **Depth**: Camera-Z depth matching RGB resolution (integer PNGs read in millimeters; float images/`.npy` read in meters; override via `depth_scale`). Omit `depth` or pass `--without-depth` to predict depth with camera-conditioned DepthAnything3.
- **Architecture** *(optional)*: World-frame static boxes (e.g., floor/walls) used as the static collision environment during physics optimization.

Run end-to-end inference:

```bash
# RGB-D input with articulation decoding, physics optimization, and PBR materials
PYTHONPATH=src python -m infer scene \
  --input /path/to/input.json \
  --output /path/to/output_scene \
  --joints --physics --materials --gpu 0

# RGB-only input (predict depth via DepthAnything3)
PYTHONPATH=src python -m infer scene \
  --input /path/to/input.json \
  --output /path/to/output_rgb_scene \
  --without-depth --joints --physics --gpu 0

# Validate input manifest without loading models
PYTHONPATH=src python -m infer scene \
  --input /path/to/input.json \
  --output /path/to/output_scene \
  --dry-run
```

You can override checkpoints and configs with `--pipeline-config`, `--joint-checkpoint`, and `--joint-config`, and control rendering cost with `--render-views`, `--render-size`, `--motion-frames`, and `--render-samples`.

**Outputs**:
- `scene.usdc` and `objects/`: Simulation-ready Isaac Sim USD scene and per-object assets (keep their relative directory layout intact).
- `transforms.json`: Input, reconstructed, and physically optimized object transforms.
- `joints.json` *(with `--joints`)*: Rigid-part assignments, kinematic hierarchy, joint types, axes, pivots, and ranges in object-local USD coordinates (meters / radians).
- `physics.json` & `physics_object_states.json` *(with `--physics`)*: Inferred support relations, optimized placements, and settling metrics.
- Visualizations: Input comparison renders (`view_*_gt_render.png`, `overview_render.png`), articulated motion animations (`*_motion_*.gif`), and 5-second before/after settling comparisons (`*_rest.gif`).

### 2. Batch Inference on Benchmark Test Sets

```bash
PYTHONPATH=src python -m infer run \
  --subset art process \
  --dataset-root /path/to/dataset_root \
  --output /path/to/output_dir \
  --gpus 0,1,2,3 \
  --joints --physics
```

Use `--scene <scene_id>` (repeatable) or `--limit N` to run a subset, `--views {1,2,4,8,16}` to fix the view budget, `--no-mat` to skip Stage 3 materials, and `--dry-run` to inspect selected tasks.

---

## Component-Level Training & Usage

All training scripts accept `--config` and support multi-GPU distributed training. Before launching, update data and checkpoint paths in the corresponding YAML file.

### 1. Global Object Localization (`depth_to_translation`)

Trains the 12-layer scene Transformer (frozen VecSetX + DINOv3) to predict normalized complete-object center offsets:

```bash
# Multi-GPU DDP training (auto-spawns DDP across specified GPUs)
PYTHONPATH=src python -m depth_to_translation.train \
  --config src/depth_to_translation/config.yaml \
  --gpus 0,1,2,3

# Single-view configuration
PYTHONPATH=src python -m depth_to_translation.train \
  --config src/depth_to_translation/config_single_view.yaml \
  --gpus 0,1,2,3

# Evaluate a trained localization checkpoint
PYTHONPATH=src python -m depth_to_translation.evaluate \
  /path/to/dtt_checkpoint.pt --config src/depth_to_translation/config.yaml
```

### 2. Geometry-Conditioned Object Generation (`multi_view_trellisv2_stage1/2/3`)

Fine-tunes the three TRELLIS.2 stages sequentially within the shared DTT-centered local cube `[-0.5, 0.5]^3`:

```bash
# Stage 1: Coarse structure flow matching (64^3 occupancy / 16^3 latent)
PYTHONPATH=src python -m multi_view_trellisv2_stage1.train \
  --config src/multi_view_trellisv2_stage1/config.yaml \
  --gpus 0,1,2,3

# Stage 2: Detailed sparse geometry SLat flow (512^3 / 32^3)
PYTHONPATH=src python -m multi_view_trellisv2_stage2.train \
  --config src/multi_view_trellisv2_stage2/config.yaml \
  --gpus 0,1,2,3

# Stage 3: Multi-view PBR material SLat flow (base color, metallic, roughness, alpha)
PYTHONPATH=src python -m multi_view_trellisv2_stage3.train \
  --config src/multi_view_trellisv2_stage3/config.yaml \
  --gpus 0,1,2,3
```

- Pass `--dry-run` to validate resolved paths and configs without loading weights.
- Single-view (`config_single_view.yaml`) and ArticulateRoom-only (`config_art.yaml` in Stage 2) configs are included alongside the default multi-view configs.
- Stage 3 supports optional dedicated preparation (`--prepare-gpus`) and Cycles rendering (`--render-gpus`) GPU pools when `data.use_pre_rendered_rgb: false`.

### 3. Part Segmentation & Kinematic Decoding (`joint_decoder`)

Trains the topology-injected kinematic decoder on top of the frozen GePa surface-graph encoder (`encoder_type: v3`) with optional residual surface-graph layers (`pat_graph.enabled: true` in `src/joint_decoder/configs/train-unified-B.yaml`):

```bash
# Distributed training via Accelerate
cd src/joint_decoder
accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 \
  train.py --config configs/train-unified-B.yaml
```

Standalone mesh articulation inference (supports animated GLB, URDF, and MJCF export):

```bash
PYTHONPATH=src python -m joint_decoder.infer \
  --ckpt_path /path/to/joint_decoder/model.pt \
  --model_config /path/to/joint_decoder/config.yaml \
  --input_mesh /path/to/object.glb \
  --output_dir /path/to/art_output \
  --num_points 102400 \
  --export_urdf --export_mjcf
```

Standalone articulation evaluation:

```bash
PYTHONPATH=src python -m joint_decoder.evaluate \
  --gt_dir /path/to/gt_npz_dir \
  --result_dir /path/to/pred_dir \
  --output_dir /path/to/eval_output
```

### 4. Support-Constrained Physical Optimization (`physics_optimization`)

Runs support-relation inference, SLSQP convex-hull contact/placement optimization, and 120 Hz Isaac Sim / PhysX settling verification (5 s settling + 2 s perturbation) on reconstructed scenes:

```bash
PYTHONPATH=src/physics_optimization:src \
src/physics_optimization/.venv/bin/python -m scene_physics \
  /path/to/reconstructed_scenes_dir \
  --output /path/to/physics_outputs \
  --checkpoint /path/to/relation_model_checkpoint.pt \
  --isaac-python /path/to/isaac_sim/python.sh \
  --gpus 0 1 2 3
```

### 5. Unified Scene Benchmark & Multi-Method Evaluation (`pipeline`)

Runs KPhyScene (`ours`) or baseline adapters (`fire3d`, `scenegen`, `midi`, `three_d_fixer`, `holoscene`) under a unified scene alignment and metric protocol:

```bash
# Run scene reconstruction and evaluation from a PipelineConfig YAML
PYTHONPATH=src python -m pipeline \
  --config /path/to/pipeline_config.yaml \
  --depth-source da3 \
  --gpus 0,1,2,3 \
  --num-scenes 50

# Compare multiple methods and generate a Markdown metrics report
PYTHONPATH=src python -m pipeline.evaluation.compare \
  /path/to/run_method_a /path/to/run_method_b \
  --labels MethodA MethodB \
  --scope intersection \
  --workers 8 \
  --output /path/to/comparison_report.md
```

---

## Datasets

Both datasets are available on Hugging Face. Sign in and accept the access conditions on each dataset page to download its files.

| Dataset | Scale | Contents | Access |
| :--- | :--- | :--- | :---: |
| **UniArticulation-136K** | **136,232 objects**, **281 categories**, **230,932 movable joints** (1.7 joints/object) | Articulated and static rigid 3D objects with complete surface-part partitions, kinematic trees, joint types/axes/pivots/ranges. Comprises **17.62%** newly synthesized (24,000 parameterized assets across 30 categories), **25.22%** curated, and **57.16%** newly annotated & motion-verified objects. | [Hugging Face](https://huggingface.co/datasets/jzygo/UniArticulation-136K) |
| **ArticulateRoom-20K** | **~20,000 interactive indoor scenes** | Procedurally assembled rooms built from UniArticulation-136K with disjoint train/test object assets, aligned multi-view RGB, instance masks, metric depth, camera parameters, object kinematics, and direct support/containment relations. | [Hugging Face](https://huggingface.co/datasets/jzygo/ArticulateRoom-20K) |

---

## Main Results

### Assembled Scene Generation

Evaluated with 1–16 input views, DepthAnything3 depth, and scene-level translation/scale alignment (CD, Center Err., and Size MAE in meters; CD² in m²):

| Dataset | Method | CD ↓ | CD² ↓ | NC ↑ | Box mIoU ↑ | Center Err. ↓ | Size MAE ↓ | Rel. Size Err. ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **InternScenes** | SceneGen | 0.4423 | 0.7271 | 0.5210 | 0.1940 | 0.8844 | 0.8322 | 0.5301 |
| | FIRE3D | 0.3081 | 0.7709 | 0.6047 | 0.3797 | 0.5592 | 0.5545 | 0.4107 |
| | **KPhyScene (Ours)** | **0.0413** | **0.0129** | **0.7667** | **0.6651** | **0.0848** | **0.0833** | **0.0652** |
| **ArticulateRoom-20K** | SceneGen | 0.3872 | 0.5075 | 0.5328 | 0.1855 | 0.9410 | 0.7534 | 0.3817 |
| | FIRE3D | 0.1534 | 0.1444 | 0.6497 | 0.4222 | 0.3693 | 0.3472 | 0.2133 |
| | **KPhyScene (Ours)** | **0.0474** | **0.0443** | **0.7542** | **0.6316** | **0.1270** | **0.1564** | **0.1014** |

### Part Segmentation (GePa Encoder)

Object-averaged (Obj.), part-averaged (Part), and small-part (≤1% surface area) mIoU (%):

| Dataset | Method | Obj. mIoU ↑ | Part mIoU ↑ | Small-Part mIoU ↑ |
| :--- | :--- | :---: | :---: | :---: |
| **HY3D** | PartField / PartLLM | 39.69 / 49.36 | 33.53 / 33.88 | 8.92 / 18.25 |
| | **GePa (Ours)** | **71.62** | **67.00** | **49.23** |
| **CoMPaT200 Fine** | PartField / PartLLM | 40.30 / 51.69 | 37.92 / 43.05 | 8.66 / **20.54** |
| | **GePa (Ours)** | **52.17** | **50.72** | 17.30 |
| **PartNeXt** | PartField / PartLLM | 45.03 / 49.97 | 39.72 / 34.01 | 8.85 / 12.17 |
| | **GePa (Ours)** | **57.65** | **55.14** | **31.08** |
| **PartNet-Mobility** | PartField / PartLLM | 42.21 / **53.30** | 27.54 / 34.68 | 4.08 / 4.82 |
| | **GePa (Ours)** | 50.43 | **37.26** | **14.24** |

### Articulation Inference & Physics-Constrained Assembly

- **UniArticulation-136K**: KPhyScene achieves **66.39%** Seg-F1, **63.44%** M-F1, **48.48%** MAO-F1 (+7.03 pp over Particulate fine-tuned under the same training scheme), **30.293°** revolute range MAE, **3.77%** prismatic range MAE, and **0.300** Part GIoU.
- **Complete Pipeline (100 ArticulateRoom-20K scenes)**: On KPhyScene-generated meshes, our kinematic decoder achieves **62.40%** Seg-F1, **61.39%** M-F1, and **58.21%** MAO-F1.
- **Physical Simulation Stability (5 s Isaac Sim / PhysX settling)**: Support-constrained optimization improves object stability from **18.15%** to **82.90%** (+64.75 pp) and reduces the fall rate from **26.15%** to **15.25%** (-10.90 pp).

---

## Acknowledgements

This repository builds upon and adapts components from several open-source projects, including [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), [DINOv3](https://github.com/facebookresearch/dinov3), [VecSetX](https://github.com/1zb/VecSetX), [Particulate](https://github.com/RuiningLi/particulate), [PartField](https://github.com/nv-tlabs/PartField), [InternScenes](https://github.com/InternRobotics/InternScenes), and NVIDIA Isaac Sim. We thank the authors for making their work publicly available.

---

## Citation

> **Paper & BibTeX: Release Soon.**

```bibtex
@article{kphyscene,
  title   = {KPhyScene: Kinematics-Aware Physical 3D Scene Generation and Assembly from Images},
  author  = {Release Soon},
  journal = {Release Soon},
  year    = {2026}
}
```
