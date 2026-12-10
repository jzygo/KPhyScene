"""Stock HoloScene sampling over explicitly normalized prepared RGB-D views."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from datasets.ns_dataset import NSDataset
from utils.general import get_camera_perspective_projection_matrix


class HoloSceneDataset(NSDataset):
    def __init__(self, data_root_dir, data_dir, img_res, fix_length=100, test_split=False):
        self.instance_dir = str(Path(data_root_dir) / data_dir)
        root = Path(self.instance_dir)
        info = json.loads((root / "transforms.json").read_text())
        matching = json.loads((root / "matching.json").read_text())
        self.img_res = tuple(map(int, img_res))
        self.n_images = len(info["frames"])
        self.total_pixels = int(np.prod(self.img_res))
        self.scene_center = np.asarray(info["scene_center"], dtype=np.float64)
        self.scene_scale = float(info["scene_scale"])
        self.scene_normalize_scale = 1.0
        self.scene_mesh_path = str(root / "mesh.ply")
        self.graph_node_dict = None
        self.test_split, self.fix_length = False, int(fix_length)
        self.sampling_idx, self.sampling_flag, self.sampling_size = None, False, 1024
        self.sampling_class_id = -1
        self.intrinsics_all, self.pose_all, self.mvps = [], [], []
        self.rgb_images, self.depth_images, self.normal_images = [], [], []
        self.semantic_images, self.semantic_images_classes, self.mask_images = [], [], []
        count = len(matching["matches"])
        self.label_mapping = list(range(count + 1))
        self.class_id_occurences = {label: [] for label in self.label_mapping}
        for index, frame in enumerate(info["frames"]):
            k = np.asarray(frame["intrinsics"], dtype=np.float64)
            intrinsic = np.eye(4)
            intrinsic[:3, :3] = k
            self.intrinsics_all.append(torch.from_numpy(intrinsic).float())
            pose = np.asarray(frame["transform_matrix"], dtype=np.float64).copy()
            pose[:3, 1:3] *= -1
            pose[:3, 3] = (pose[:3, 3] - self.scene_center) / self.scene_scale
            self.pose_all.append(torch.from_numpy(pose).float())
            projection = get_camera_perspective_projection_matrix(k[0, 0], k[1, 1], k[0, 2], k[1, 2],
                                                                 *self.img_res, 0.001, 100)
            self.mvps.append(torch.from_numpy(projection @ np.linalg.inv(pose)).float())
            rgb = np.asarray(Image.open(root / frame["file_path"]).convert("RGB"), dtype=np.float32) / 255
            depth = np.load(root / frame["depth_path"], allow_pickle=False)
            normal = np.asarray(Image.open(root / frame["normal_path"]).convert("RGB"), dtype=np.float32) / 255
            raw = np.asarray(Image.open(root / frame["instance_mask_path"]), dtype=np.uint8)
            valid = np.isfinite(depth) & (depth > 0)
            labels = np.where(raw == 255, 0, raw.astype(np.int64) + 1)
            self.rgb_images.append(torch.from_numpy(rgb.reshape(-1, 3)).float())
            self.depth_images.append(torch.from_numpy(np.where(valid, depth / self.scene_scale, 0).reshape(-1, 1)).float())
            self.normal_images.append(torch.from_numpy((normal * 2 - 1).reshape(-1, 3)).float())
            self.semantic_images.append(torch.from_numpy(labels.reshape(-1, 1)).float())
            self.semantic_images_classes.append(torch.from_numpy(np.unique(labels)).int())
            self.mask_images.append(torch.from_numpy(valid.reshape(-1, 1)).float())
            for label in self.label_mapping:
                if np.count_nonzero(valid & (labels == label)) >= 8:
                    self.class_id_occurences[label].append(index)

    def __getitem__(self, index):
        index, sample, truth = super().__getitem__(index)
        if self.sampling_flag:
            valid = (truth["depth"][:, 0] > 0) & (truth["mask"][:, 0] > 0)
            if not valid.any():
                raise ValueError("HoloScene sampled pixels contain no valid prepared depth")
            sample["uv"] = sample["uv"][valid]
            sample["sampling_idx"] = sample["sampling_idx"][valid]
            self.sampling_idx = sample["sampling_idx"]
            for key in ["rgb", "depth", "mask", "normal", "segs"]:
                truth[key] = truth[key][valid]
        return index, sample, truth
