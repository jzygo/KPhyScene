"""Contracts for scene inputs, test-set routing and optional postprocessing."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from infer.config import Config
from infer.io import read_json, write_json
from infer.runner import postprocess_stages, required_paths
from infer.scene_assets import _placed_joints, static_geometry
from infer.validation import validate_scene


def test_exact_test_ids_use_the_same_catalog_as_batch(monkeypatch, tmp_path):
    from multi_view_trellisv2_common.scene_index import SceneIndex
    from pipeline.datasets.catalog import _select_tasks

    held_out = ["art__bathroom_20001", "gen__bathroom__100"]
    train = "gen__bathroom__1"
    manifest = tmp_path / train / "scene_result.json"
    manifest.parent.mkdir()
    manifest.write_text("{}")
    cfg = Config(dataset_root=str(tmp_path)).pipeline_config(["art", "process"])

    def index(root, *, subsets, art_split, process_split, process_gen_only):
        assert root == tmp_path
        assert subsets == {"art", "process"}
        assert art_split == process_split == "test"
        assert process_gen_only
        return SimpleNamespace(scenes=[SimpleNamespace(scene_id=name) for name in held_out])

    monkeypatch.setattr(SceneIndex, "build", index)
    batch = _select_tasks(cfg, num_scenes=None, scene_ids=None, test_only=True)
    exact = _select_tasks(cfg, num_scenes=None, scene_ids=[held_out[1]], test_only=True)
    assert [task.scene_id for task in batch] == held_out
    assert [task.scene_id for task in exact] == held_out[1:]
    with pytest.raises(KeyError, match=train):
        _select_tasks(cfg, num_scenes=None, scene_ids=[train], test_only=True)


@pytest.mark.parametrize("command", ["scene", "run"])
def test_cli_passes_same_switches_for_both_entries(command, monkeypatch, tmp_path):
    from infer import cli, scene_runner
    from pipeline.datasets import catalog

    observed = []

    def capture(options):
        observed.append((options.infer_joints, options.optimize_physics))
        return 0

    if command == "scene":
        monkeypatch.setattr(scene_runner, "run_scene", lambda args, options: capture(options))
        argv = [command, "--input", str(tmp_path / "scene.json"), "--output", str(tmp_path / "out")]
    else:
        monkeypatch.setattr(catalog, "_select_tasks", lambda config, **kwargs: [])
        monkeypatch.setattr(cli, "run", lambda options, *args, **kwargs: capture(options))
        argv = [command, "--output", str(tmp_path / "out")]
    assert cli.main(argv) == 0
    assert cli.main([*argv, "--joints", "--no-physics"]) == 0
    assert cli.main([*argv, "--no-joints", "--physics"]) == 0
    assert cli.main([*argv, "--joints", "--physics"]) == 0
    assert observed == [(False, False), (True, False), (False, True), (True, True)]


@pytest.mark.parametrize("joints,physics", [(False, False), (True, False), (False, True), (True, True)])
def test_render_and_validation_follow_enabled_stages(joints, physics, monkeypatch, tmp_path):
    from scene_physics import cameras, scene

    from infer import physics as physical
    from infer.visualization import prepare

    config = Config(infer_joints=joints, optimize_physics=physics, no_mat=True, motion_frames=4)
    scene_stages = postprocess_stages(config, reference=False)
    test_stages = postprocess_stages(config, reference=True)
    assert ("joints" in scene_stages) == joints
    assert ("ground-truth" in test_stages) == joints
    assert ("physics" in scene_stages) == physics
    assert (config.joints["ours_4200"] in required_paths(config, scene_stages)) == joints
    assert (config.isaac_python in required_paths(config, scene_stages)) == physics

    work = tmp_path / "artifacts"
    rgb = tmp_path / "input.png"
    Image.new("RGB", (32, 32)).save(rgb)
    write_json(work / "reconstruction/summary.json", {
        "scene_id": "example", "objects": [{"mask_id": 1, "world_glb": "unused.glb"}],
        "selected_rgb": [{"view_index": 3, "selected_rgb": str(rgb)}], "view_indices": [3],
    })
    write_json(work / "reconstruction/source_scene.json", {
        "scene_id": "example", "subset": "art", "objects": [{"mask_id": 1}],
    })
    views = [{"name": name, "width": 32, "height": 32} for name in ("view_0003", "overview")]
    monkeypatch.setattr(physical, "prepare_geometry", lambda *args: {})
    monkeypatch.setattr(scene, "baseline", lambda *args: {})
    monkeypatch.setattr(cameras, "views", lambda *args: views)
    delta = np.eye(4)
    if physics:
        delta[2, 3] = 0.1
        write_json(work / "physics/result.json", {
            "status": "complete", "views": views,
            "objects": [{"mask_id": 1, "delta_world": delta, "excluded": False}],
        })
        frames = [Image.new("RGB", (16, 16), (index * 4, 0, 30)) for index in range(50)]
        for view in views:
            frames[0].save(tmp_path / f"{view['name']}_rest.gif", save_all=True,
                           append_images=frames[1:], duration=100, loop=0)
    if joints:
        write_json(work / "joints/ours_4200/index.json",
                   {"objects": {"1": "rig.npz"}, "surfaces": {"1": "surface.npz"}})

    def render(command, **kwargs):
        request = read_json(command[-1])
        assert request["physics_optimized"] == physics
        variant = request["prediction_variant"]
        assert variant == ("ours_4200" if joints else "reconstruction")
        predicted = request["variants"][variant][0]
        assert np.array_equal(predicted["delta_world"], delta)
        assert ("rig" in predicted) == joints
        for view in views:
            folder = Path(request["frames"]) / view["name"] / variant
            folder.mkdir(parents=True)
            for index in range(request["motion_frames"]):
                Image.new("RGB", (32, 32), (50 * index, 0, 20)).save(folder / f"{index:04d}.png")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(prepare.subprocess, "run", render)
    prepare.run(config, tmp_path, 7)
    files = validate_scene(config, tmp_path)["files"]
    assert ("overview_motion_ours_4200.gif" in files) == joints
    assert ("overview_rest.gif" in files) == physics
    assert {"overview_render.png", "view_0003_gt_render.png"} <= set(files)


def test_floor_and_joint_coordinates_follow_placement():
    records = [{"world_bounds": [[-1, -2, 0.4], [2, 2, 3]]}]
    floor, = static_geometry([], records, add_floor=True)
    assert floor["source"] == "reconstruction_bounds"
    assert np.allclose(np.asarray(floor["vertices"])[:, 2], 0.4)
    floor, = static_geometry(
        [{"category": "floor", "center": np.array([0, 0, -0.1]), "size": np.array([5, 4, 0.2])}],
        records, add_floor=True,
    )
    assert floor["source"] == "manifest"
    assert np.allclose(np.asarray(floor["vertices"])[:, 2], 0)
    joint, = _placed_joints(
        [{"type": "cylindrical", "axis": [0, 0, 1], "origin": [1, 2, 3],
          "range": [-1, 0.5], "translation_axis": [1, 0, 0], "translation_range": [-0.1, 0.2]}],
        np.array([1, 1, 1]), np.array([[0, -1, 0], [2, 0, 0], [0, 0, 1]]),
    )
    assert np.allclose(joint["origin"], [-1, 0, 2])
    assert np.allclose(joint["axis"], [0, 0, 1])
    assert np.allclose(joint["translation_axis"], [0, 1, 0])
    assert np.allclose(joint["translation_range"], [-0.2, 0.4])
    assert joint["range"] == [-1, 0.5]
