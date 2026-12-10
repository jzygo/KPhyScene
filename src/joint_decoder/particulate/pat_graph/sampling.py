"""Rank-synchronous 3:1 point-count batches with checkpointed consumption."""
from bisect import bisect_right
import numpy as np
from torch.utils.data import Dataset


class PointCountDataset(Dataset):
    def __init__(self, datasets):
        self.datasets = datasets
        self.ends = np.cumsum([len(dataset) for dataset in datasets]).tolist()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, request):
        index, count = request
        group = bisect_right(self.ends, index)
        offset = 0 if group == 0 else self.ends[group-1]
        dataset = self.datasets[group]
        # DataLoader invokes a worker's dataset sequentially. Restore even on
        # failed loads; persistent workers cannot leak the previous point count.
        previous = dataset.num_points
        dataset.num_points = count
        try:
            return dataset[index-offset]
        finally:
            dataset.num_points = previous


class MixedPointBatchSampler:
    """Emit W consecutive batches of equal N; Accelerate shards those W batches.

    Consumption advances in the training loop, never in the prefetching worker.
    Thus a checkpoint restores the point schedule despite outstanding prefetch.
    """
    def __init__(self, sampler, batch_size, world_size=1, seed=42):
        self.sampler, self.batch_size = sampler, batch_size
        self.world_size, self.seed, self.drop_last = world_size, seed, True
        self.epoch, self.consumed = 0, 0

    def __len__(self):
        return (len(self.sampler)//(self.world_size*self.batch_size)-self.consumed)*self.world_size

    def __iter__(self):
        self.sampler.set_epoch(self.epoch)
        indices = list(self.sampler)
        total = len(indices)//(self.world_size*self.batch_size)
        rng = np.random.default_rng(self.seed+1_000_003*self.epoch+0x504154)
        policy = np.tile(np.array([2048, 2048, 2048, 4096]), (total+3)//4).reshape(-1, 4)
        for block in policy:
            rng.shuffle(block)
        policy = policy.reshape(-1)
        start = self.consumed
        for batch in range(start, total):
            offset = batch*self.world_size*self.batch_size
            for rank in range(self.world_size):
                lo = offset+rank*self.batch_size
                yield [(i, int(policy[batch])) for i in indices[lo:lo+self.batch_size]]

    def advance(self):
        self.consumed += 1

    def next_epoch(self):
        self.epoch += 1
        self.consumed = 0

    def state_dict(self):
        return dict(epoch=self.epoch, consumed=self.consumed, seed=self.seed,
                    world_size=self.world_size, batch_size=self.batch_size)

    def load_state_dict(self, state):
        for key in ("seed", "world_size", "batch_size"):
            if state[key] != getattr(self, key):
                raise ValueError(f"Mixed point-count resume requires unchanged {key}")
        self.epoch, self.consumed = state["epoch"], state["consumed"]


def shutdown_loader(loader):
    """Drain only already-prefetched CPU work before closing pinned queues.

    PyTorch 2.4's immediate worker shutdown cancels the queue feeder thread;
    outstanding tensor transfers can then abort a worker at interpreter exit.
    Do not request any further samples or advance checkpointed consumption.
    """
    iterator = getattr(loader.base_dataloader, '_iterator', None)
    if iterator is not None:
        iterator._sampler_iter = iter(())
        for _ in iterator:
            pass
        iterator._shutdown_workers()
