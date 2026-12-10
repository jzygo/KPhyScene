"""Environment for the isolated HoloScene interpreter and local model cache."""
import os
from pathlib import Path


def native_environment(config, physical_gpu):
    root = Path(config.storage_root)
    repo = Path(config.root)
    prefix = Path(config.python).parent.parent
    cuda = Path('/usr/local/cuda-11.8')
    source = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    for name in ('PYTHONHOME', 'LD_PRELOAD', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV',
                 'http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(name, None)
    env.update(
        CUDA_VISIBLE_DEVICES=str(physical_gpu), CUDA_HOME=str(cuda),
        PATH=os.pathsep.join((str(prefix / 'bin'), str(cuda / 'bin'), env['PATH'])),
        LD_LIBRARY_PATH=str(cuda / 'lib64'),
        PYTHONPATH=os.pathsep.join((str(repo), str(repo / 'MVMeshRecon'), str(source))),
        PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1',
        PYTHONFAULTHANDLER='1',
        TMPDIR=str(root / 'tmp'), TMP=str(root / 'tmp'), TEMP=str(root / 'tmp'),
        XDG_CACHE_HOME=str(root / 'cache'), XDG_CONFIG_HOME=str(root / 'config'),
        XDG_DATA_HOME=str(root / 'xdg_data'),
        HF_HOME=str(root / 'cache/huggingface'), HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_XET='1', HF_HUB_ENABLE_HF_TRANSFER='0',
        TORCH_HOME=str(root / 'cache/torch'),
        TORCH_EXTENSIONS_DIR=str(root / 'cache/torch_extensions/py310-torch251-cu118'),
        CUDA_CACHE_PATH=str(root / 'cache/cuda'),
        __GL_SHADER_DISK_CACHE_PATH=str(root / 'cache/nvidia/gl'),
        NUMBA_CACHE_DIR=str(root / 'cache/numba'),
        U2NET_HOME=str(root / 'models/rembg'), MPLCONFIGDIR=str(root / 'cache/matplotlib'),
        __EGL_VENDOR_LIBRARY_FILENAMES=str(repo / 'scripts/local_setup/nvidia_egl.json'),
        TORCH_CUDA_ARCH_LIST='8.6', MAX_JOBS='4',
        OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
        WANDB_MODE='disabled', WANDB_DIR=str(root / 'logs/wandb'),
        WANDB_CACHE_DIR=str(root / 'cache/wandb'),
        WANDB_CONFIG_DIR=str(root / 'config/wandb'),
    )
    return env
