"""Mesh-geodesic part embeddings, balanced losses and GT-free clustering."""
from dataclasses import asdict, dataclass, field
from math import isfinite
from pathlib import Path
import yaml
from ..unified_data import DEFAULT_UNIFIED_ROOT as DEFAULT_DATASET_ROOT, SOURCE_UP_AXES

OBJECT_SOURCES = tuple(SOURCE_UP_AXES)

@dataclass
class PathsConfig:
    dataset_root: str = DEFAULT_DATASET_ROOT
    output_dir: str = "/data/jizy/phys_world_outputs/point_part_segmentationv3"

@dataclass
class DataConfig:
    mode: str = 'object'
    sources: list = field(default_factory=lambda: list(OBJECT_SOURCES))
    validation_fraction: float = 0.1
    split_seed: int = 93
    workers: int = 4
    prefetch_factor: int = 2
    max_sample_attempts: int = 16
    movable_probability: float = 0.8
    canonical_bound: float = 1.0
    num_points: int = 32768
    weld_tolerance: float = 1e-6
    curvature_neighbors: tuple = (16, 32, 64)
    curvature_strength: float = 3.0
    geometry_threads: int = 3

@dataclass
class ModelConfig:
    hidden_dim: int = 512
    num_heads: int = 8
    num_layers: int = 18
    global_every: int = 3
    num_anchors: int = 4096
    pool_neighbors: int = 128
    graph_neighbors: int = 32
    dense_neighbors: int = 8
    branch_dim: int = 32
    token_dim: int = 128
    feature_dim: int = 128
    embedding_dim: int = 32
    output_resolution: str = "dense"
    gradient_checkpointing: bool = True
    query_chunk_size: int = 256

@dataclass
class LossConfig:
    samples_per_part: int = 64
    max_pair_points: int = 2048
    contrastive_weight: float = 1.0
    compactness_weight: float = 1.0
    separation_weight: float = 1.0
    temperature: float = 0.1
    separation_margin: float = 0.2

@dataclass
class ClusteringConfig:
    similarity_threshold: float = 0.7
    max_clusters: int = 256
    seed_points: int = 4096
    refinement_steps: int = 5

@dataclass
class TrainConfig:
    seed: int = 92
    max_steps: int = 100000
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 200
    gradient_clip: float = 5.0
    precision: str = "bf16"
    device: str = "auto"
    save_every: int = 1000
    eval_every: int = 1000
    eval_samples: int = 16
    log_every: int = 1
    first_maintenance_step: int = 0
    resume: str | None = None
    maintenance_timeout_seconds: int = 7200

@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self):
        return asdict(self)

    def validate(self):
        d, m, t, l = self.data, self.model, self.train, self.loss
        if d.mode not in {'object', 'aug_objects'}:
            raise ValueError('unknown data mode')
        if not d.sources or set(d.sources) - set(OBJECT_SOURCES):
            raise ValueError("unknown dataset source")
        counts = (d.num_points, d.max_sample_attempts, d.geometry_threads, d.prefetch_factor,
                  m.hidden_dim, m.num_heads, m.num_layers, m.global_every,
                  m.num_anchors, m.pool_neighbors, m.graph_neighbors,
                  m.dense_neighbors, m.feature_dim, m.embedding_dim,
                  m.query_chunk_size, l.samples_per_part, t.max_steps,
                  t.save_every, t.eval_every, t.log_every, t.maintenance_timeout_seconds)
        if min(counts) < 1 or m.hidden_dim % m.num_heads:
            raise ValueError("positive counts and hidden_dim divisible by num_heads required")
        if (m.branch_dim, m.token_dim) != (32, 128) or m.embedding_dim < 2:
            raise ValueError("requires 32-D input branches, 128-D tokens and embedding_dim >= 2")
        if m.num_anchors > d.num_points:
            raise ValueError("anchor count cannot exceed input count")
        if m.output_resolution not in {"dense", "anchors"}:
            raise ValueError("output_resolution must be dense or anchors")
        if not 0 < d.validation_fraction < 1 or not 0 <= d.movable_probability <= 1:
            raise ValueError("invalid dataset sampling probability")
        if d.canonical_bound != 1.0 or not isfinite(d.weld_tolerance) or d.weld_tolerance < 0 or d.curvature_strength < 0:
            raise ValueError("requires unit sphere, nonnegative welding tolerance (zero disables welding) and nonnegative curvature strength")
        if len(d.curvature_neighbors) != 3 or min(d.curvature_neighbors) < 2:
            raise ValueError("three curvature scales required")
        if min(d.workers, t.warmup_steps, t.eval_samples, t.first_maintenance_step) < 0:
            raise ValueError("counts must be nonnegative")
        if t.precision not in {"bf16", "fp16", "fp32"} or l.max_pair_points < 2:
            raise ValueError("invalid precision or contrastive point budget")
        if min(t.learning_rate, t.gradient_clip, l.temperature) <= 0 or t.weight_decay < 0:
            raise ValueError("invalid optimizer or temperature")
        if min(l.contrastive_weight, l.compactness_weight, l.separation_weight) < 0:
            raise ValueError("loss weights must be nonnegative")
        if l.samples_per_part < 2 or not 0 <= l.separation_margin < 1:
            raise ValueError("requires >=2 samples per part and separation_margin in [0,1)")
        if l.compactness_weight <= 0 or l.separation_weight <= 0:
            raise ValueError("compactness and separation must both supervise the embedding")
        c = self.clustering
        if (not l.separation_margin < c.similarity_threshold < 1
                or min(c.max_clusters, c.seed_points, c.refinement_steps) < 1):
            raise ValueError("clustering requires positive counts and margin < similarity_threshold < 1")
        return self

def load_config(path=None):
    config = Config()
    if path:
        for section, values in (yaml.safe_load(Path(path).read_text()) or {}).items():
            if not hasattr(config, section):
                raise ValueError(f"unknown section: {section}")
            for key, value in values.items():
                if not hasattr(getattr(config, section), key):
                    raise ValueError(f"unknown option: {section}.{key}")
                setattr(getattr(config, section), key, value)
    return config.validate()
