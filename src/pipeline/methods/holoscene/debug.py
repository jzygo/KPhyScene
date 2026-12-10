"""Temporary HoloScene diagnostics, installed only by the pipeline native runner.

All files live under native/debug and follow the workspace's success-only cleanup.
Remove the DebugRecorder import and its three calls in native.py, then delete this
module to remove the instrumentation. Official HoloScene sources stay unchanged.

events.jsonl records calls before entering native code. Each numbered directory
contains replay inputs and outputs; visibility additionally records cameras,
front/back face counts, raw scores and normalized weights before view selection.
"""
from contextlib import contextmanager
from functools import wraps
import inspect
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


def _array(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


class DebugRecorder:
    def __init__(self, root, job):
        self.root = Path(root)
        self.root.mkdir(parents=True)
        self.current = self.root
        self.capture_rasters = False
        self.ordinal = 0
        self.json(self.root / 'process.json', dict(
            job=job, python=sys.version, executable=sys.executable,
            torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
            environment={key: os.environ[key] for key in (
                'CUDA_VISIBLE_DEVICES', 'CUDA_HOME', 'LD_LIBRARY_PATH', 'PYTHONPATH',
                'TORCH_CUDA_ARCH_LIST', '__EGL_VENDOR_LIBRARY_FILENAMES',
            ) if key in os.environ},
        ))
        self.event('debug_started')

    def json(self, path, value):
        path.write_text(json.dumps(value, indent=2) + '\n')

    def arrays(self, path, **values):
        np.savez_compressed(path, **{key: _array(value) for key, value in values.items()})

    def event(self, event, **values):
        with (self.root / 'events.jsonl').open('a') as handle:
            handle.write(json.dumps(dict(time=time.time(), event=event, **values)) + '\n')

    def begin(self, name, **metadata):
        self.ordinal += 1
        directory = self.current / f'{self.ordinal:06d}_{name}'
        directory.mkdir()
        self.json(directory / 'call.json', metadata)
        self.event('begin', operation=name, directory=str(directory.relative_to(self.root)))
        return directory

    def end(self, directory):
        self.event('end', directory=str(directory.relative_to(self.root)))

    @contextmanager
    def scope(self, directory, raster=False):
        previous = self.current, self.capture_rasters
        self.current, self.capture_rasters = directory, raster
        try:
            yield
        finally:
            self.current, self.capture_rasters = previous

    def _runner(self, function, stage):
        @wraps(function)
        def run(runner, *args, **kwargs):
            directory = self.begin(stage, plots_dir=str(runner.plots_dir))
            dataset = runner.train_dataset
            self.arrays(directory / 'dataset.npz',
                        poses=torch.stack(dataset.pose_all),
                        intrinsics=torch.stack(dataset.intrinsics_all),
                        mvps=torch.stack(dataset.mvps),
                        labels=torch.stack(dataset.semantic_images),
                        depths=torch.stack(dataset.depth_images))
            with self.scope(directory):
                result = function(runner, *args, **kwargs)
            self.end(directory)
            return result
        return run

    def _mesh(self, function, name):
        @wraps(function)
        def run(vertices, faces, *args, **kwargs):
            directory = self.begin(name, parameters=list(args), **kwargs)
            self.arrays(directory / 'input_mesh.npz', vertices=vertices, faces=faces)
            result = function(vertices, faces, *args, **kwargs)
            self.arrays(directory / 'output_mesh.npz', vertices=result[0], faces=result[1])
            self.end(directory)
            return result
        return run

    def _trimesh(self, function, name):
        @wraps(function)
        def run(mesh, *args, **kwargs):
            directory = self.begin(name, parameters=list(args), **kwargs)
            self.arrays(directory / 'input_mesh.npz', vertices=mesh.vertices, faces=mesh.faces)
            result = function(mesh, *args, **kwargs)
            self.arrays(directory / 'output_mesh.npz', vertices=result.vertices, faces=result.faces)
            self.end(directory)
            return result
        return run

    def _mask_filter(self, function):
        @wraps(function)
        def run(runner, vertices, faces, obj_i):
            directory = self.begin('mask_filter', object_id=int(obj_i))
            self.arrays(directory / 'input_mesh.npz', vertices=vertices, faces=faces)
            with self.scope(directory, raster=True):
                result = function(runner, vertices, faces, obj_i)
            self.arrays(directory / 'output_mesh.npz', vertices=result[0], faces=result[1],
                        vertex_mapping=result[2], face_mapping=result[3])
            self.end(directory)
            return result
        return run

    def _rasterize(self, function):
        @wraps(function)
        def run(mesh_dict, projection, glctx, resolution, *args, **kwargs):
            if not self.capture_rasters:
                return function(mesh_dict, projection, glctx, resolution, *args, **kwargs)
            directory = self.begin('rasterize', resolution=list(resolution))
            self.arrays(directory / 'projection.npz', projection=projection)
            result = function(mesh_dict, projection, glctx, resolution, *args, **kwargs)
            self.arrays(directory / 'raster.npz', valid=result[0], triangle_id=result[1])
            self.end(directory)
            return result
        return run

    def _normals(self, function):
        @wraps(function)
        def run(valid, triangle_id, face_normals, pose):
            if not self.capture_rasters:
                return function(valid, triangle_id, face_normals, pose)
            directory = self.begin('camera_normals')
            self.arrays(directory / 'input.npz', pose=pose, face_normals=face_normals)
            result = function(valid, triangle_id, face_normals, pose)
            self.arrays(directory / 'normals.npz', normals=result)
            self.end(directory)
            return result
        return run

    def _sdf(self, function, level):
        @wraps(function)
        def run(points):
            caller = sys._getframe(1).f_locals
            directory = self.begin('sdf', object_id=int(caller['idx']),
                                   batch=int(caller['i']), resolution=int(caller['current_resolution']),
                                   level=float(level), point_count=len(points))
            self.arrays(directory / 'points_sample.npz', points=points[:1024])
            result = function(points)
            values = _array(result)
            self.json(directory / 'range.json', dict(
                minimum=values.min(axis=0).tolist(), maximum=values.max(axis=0).tolist(),
                finite_count=np.isfinite(values).sum(axis=0).tolist(),
                below_level=(values < level).sum(axis=0).tolist(),
                above_level=(values > level).sum(axis=0).tolist(),
            ))
            self.arrays(directory / 'values_sample.npz', values=values[:1024])
            self.end(directory)
            return result
        return run

    def _surface(self, function):
        signature = inspect.signature(function)

        @wraps(function)
        def run(*args, **kwargs):
            arguments = signature.bind(*args, **kwargs)
            arguments.apply_defaults()
            values = arguments.arguments
            directory = self.begin('surface_extraction', epoch=int(values['epoch']),
                                   iteration=int(values['iter']), resolution=int(values['resolution']),
                                   object_count=int(values['num']), level=float(values['level']),
                                   grid_boundary=values['grid_boundary'], bboxes=values['obj_bbox_dict'])
            values['sdf'] = self._sdf(values['sdf'], values['level'])
            with self.scope(directory):
                result = function(**values)
            self.end(directory)
            return result
        return run

    def _marching_cubes(self, function):
        signature = inspect.signature(function)

        @wraps(function)
        def run(*args, **kwargs):
            values = signature.bind(*args, **kwargs).arguments
            directory = self.begin('marching_cubes',
                                   level=float(values['level']), spacing=list(values['spacing']))
            np.save(directory / 'volume.npy', values['volume'])
            result = function(*args, **kwargs)
            self.arrays(directory / 'mesh.npz', vertices=result[0], faces=result[1],
                        normals=result[2], values=result[3])
            self.end(directory)
            return result
        return run

    def _visibility(self, function):
        lines, start = inspect.getsourcelines(function)
        normalization_line = start + next(index for index, line in enumerate(lines)
                                         if line.strip() == 'view_weights = view_weights / view_weights.sum()')

        @wraps(function)
        def run(runner, meshes, subset_idxs):
            directory = self.begin(function.__name__, subset_ids=list(map(int, subset_idxs)))
            for index, mesh in meshes.items():
                self.arrays(directory / f'mesh_{index:03d}.npz', vertices=mesh.vertices, faces=mesh.faces)

            def trace(frame, event, arg):
                if frame.f_code is function.__code__:
                    if event == 'line' and frame.f_lineno == normalization_line:
                        data = frame.f_locals
                        shape = (data['num_azimuth_bins'], data['num_altitude_bins'])
                        front = np.array([len(faces) for faces in data['faces_seen_by_partition']]).reshape(shape)
                        back = np.array([len(faces) for faces in data['back_faces_seen_by_partition']]).reshape(shape)
                        self.arrays(directory / 'visibility.npz',
                                    front_counts=front, back_counts=back, raw_weights=data['view_weights'],
                                    selected_angles=data['angle_view_select'],
                                    poses=data['poses'], mvps=torch.stack(data['mvps']),
                                    azimuth=data['thetas'], altitude=data['phis'],
                                    front_faces=np.packbits(_array(data['visible_faces']), axis=1),
                                    back_faces=np.packbits(_array(data['visible_back_faces']), axis=1),
                                    faces_per_mesh=data['faces_cnts'], face_normals=data['face_normals'])
                        self.json(directory / 'visibility.json', dict(
                            raw_weight_sum=float(data['view_weights'].sum()),
                            camera_count=data['num_cameras'], subset_face_count=data['visible_faces'].shape[1],
                            scale=float(data['obj_i_scale']), center=_array(data['obj_i_center']).tolist(),
                        ))
                        self.event('visibility_saved', directory=str(directory.relative_to(self.root)),
                                   raw_weight_sum=float(data['view_weights'].sum()))
                    return trace
                return None

            with self.scope(directory, raster=True):
                previous_trace = sys.gettrace()
                sys.settrace(trace)
                try:
                    result = function(runner, meshes, subset_idxs)
                finally:
                    sys.settrace(previous_trace)
            self.arrays(directory / 'normalized_weights.npz', weights=result['view_weights'])
            self.end(directory)
            return result
        return run

    def _selection(self, function):
        @wraps(function)
        def run(weights, *args, **kwargs):
            directory = self.begin('view_selection')
            self.arrays(directory / 'input_weights.npz', weights=weights)
            result = function(weights, *args, **kwargs)
            azi, alt, uniformity, new_weights = result
            self.json(directory / 'selection.json', dict(
                azimuth=None if azi is None else float(azi),
                altitude=None if alt is None else float(alt), uniformity=float(uniformity),
                has_new_weights=new_weights is not None,
            ))
            if new_weights is not None:
                self.arrays(directory / 'new_weights.npz', weights=new_weights)
            self.end(directory)
            return result
        return run

    def install_stage1(self, runner):
        from utils import plots

        plots.get_semantic_surface_trace_colors_mask_filter = self._surface(
            plots.get_semantic_surface_trace_colors_mask_filter)
        plots.measure.marching_cubes = self._marching_cubes(plots.measure.marching_cubes)
        plots.simplify_mesh = self._mesh(plots.simplify_mesh, 'simplify_mesh')
        plots.remesh = self._mesh(plots.remesh, 'remesh')
        runner.mask_filter = self._mask_filter(runner.mask_filter)
        runner.run = self._runner(runner.run, 'stage1')
        module = sys.modules[runner.__module__]
        module.rasterize_mesh = self._rasterize(module.rasterize_mesh)

    def install_completion(self, runner):
        from utils import general

        runner.mask_filter = self._mask_filter(runner.mask_filter)
        runner.run = self._runner(runner.run, 'completion')
        runner.get_view_weights_of_subset_meshes_with_training_views_backface_discount_limited_phi = self._visibility(
            runner.get_view_weights_of_subset_meshes_with_training_views_backface_discount_limited_phi)
        runner.get_view_weights_of_subset_meshes_with_training_views_backface_discount_limited_phi_strict_bbox = self._visibility(
            runner.get_view_weights_of_subset_meshes_with_training_views_backface_discount_limited_phi_strict_bbox)
        module = sys.modules[runner.__module__]
        module.simplify_mesh = general.simplify_mesh = self._trimesh(general.simplify_mesh, 'simplify_mesh')
        module.remesh = general.remesh = self._trimesh(general.remesh, 'remesh')
        module.rasterize_mesh = self._rasterize(module.rasterize_mesh)
        module.get_cam_normal_from_rast = self._normals(module.get_cam_normal_from_rast)
        module.find_best_additional_view = self._selection(module.find_best_additional_view)
