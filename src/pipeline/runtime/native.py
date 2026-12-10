"""Run official backends in their existing, isolated Python environments."""
import os
from pathlib import Path
import subprocess

from pipeline.runtime.io import _json_dump


def native_environment(settings, physical_gpu, *, extra_env=None, python_paths=()):
    storage = Path(settings.storage_root)
    cuda = Path("/usr/local/cuda-11.8")
    prefix = Path(settings.python).parent.parent
    source = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    for name in ("PYTHONHOME", "LD_PRELOAD", "CONDA_PREFIX", "CONDA_DEFAULT_ENV",
                 "http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        env.pop(name, None)
    cache = storage / "cache"
    temporary = storage / "tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    env.update(
        CUDA_VISIBLE_DEVICES=str(physical_gpu), CUDA_HOME=str(cuda),
        PATH=os.pathsep.join((str(prefix / "bin"), str(cuda / "bin"), env["PATH"])),
        LD_LIBRARY_PATH=str(cuda / "lib64"),
        PYTHONPATH=os.pathsep.join(map(str, (settings.root, *python_paths, source))),
        PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
        HF_HOME=str(storage.parent / "shared/cache/huggingface"),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_XET="1",
        TORCH_HOME=str(storage.parent / "shared/cache/torch"),
        TORCH_EXTENSIONS_DIR=str(cache / "torch_extensions"),
        CUDA_CACHE_PATH=str(cache / "cuda"),
        XDG_CACHE_HOME=str(cache), TMPDIR=str(temporary), TMP=str(temporary), TEMP=str(temporary),
        OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4",
        ATTN_BACKEND="xformers", SPARSE_ATTN_BACKEND="xformers",
        SPARSE_BACKEND="spconv", SPCONV_ALGO="native", TORCH_CUDA_ARCH_LIST="8.6",
    )
    env.update(extra_env or {})
    return env


def run_native(settings, context, script, job, workspace, *, extra_env=None, python_paths=()):
    job_path = Path(workspace) / "job.json"
    _json_dump(job_path, job)
    method = context.config.method
    log = context.scene_dir / f"{method}.log"
    command = [settings.python, str(script), "--job", str(job_path)]
    with log.open("w") as handle, context.timer.measure(f"{method}_process_including_model_load"):
        subprocess.run(command, cwd=settings.root,
                       env=native_environment(settings, context.physical_gpu,
                                              extra_env=extra_env, python_paths=python_paths),
                       stdout=handle, stderr=subprocess.STDOUT, check=True)


def install_local_dinov2(pipeline_class, source, checkpoint):
    """Use the official DINO model/normalization with existing local weights."""
    import torch
    from torchvision import transforms

    def initialize(self, name):
        model = torch.hub.load(source, name, source="local", pretrained=False)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        self.models["image_cond_model"] = model.eval()
        self.image_cond_model_transform = transforms.Compose([
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    pipeline_class._init_image_cond_model = initialize
