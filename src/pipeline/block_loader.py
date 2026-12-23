"""Block-shuffled batches from aligned NumPy arrays, including memory maps."""
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from src.pipeline import configs
from src.pipeline.checkpoints import load


def training_loader_settings(device, marker):
    # Keep legacy checkpoint identities unchanged, even on CUDA.
    if marker.is_file():
        identity = json.loads(load(marker)["identity"])
        if not isinstance(identity[-1], dict):
            return {"strategy": "global_shuffle"}
        return identity[-1]["data_loading"]
    if configs.TRAIN_LOADING not in ("global_shuffle", "gpu_block_shuffle"):
        raise ValueError(f"Unknown training loader: {configs.TRAIN_LOADING}")
    if device.type != "cuda" or configs.TRAIN_LOADING == "global_shuffle":
        return {"strategy": "global_shuffle"}
    return {"strategy": configs.TRAIN_LOADING, "block_size": configs.BLOCK_SIZE,
            "num_buffers": configs.NUM_BUFFERS}


class BlockLoader:
    """One pinned staging area and two alternating device buffers per iterator.

    Only gathered batches escape the iterator. An independent generator tracks
    epoch seeds for EpochCheckpoint, leaving model random numbers untouched.
    """
    persistent_workers = False

    def __init__(self, arrays, *, device, batch_size, block_size, seed, num_buffers=2):
        if num_buffers != 2 or min(batch_size, block_size) <= 0:
            raise ValueError("Expected two buffers and positive batch and block sizes")
        sizes = {len(a) for a in arrays.values()}
        if len(sizes) != 1 or not min(sizes):
            raise ValueError("Expected nonempty, aligned fields")
        self.dataset = range(sizes.pop())
        self.arrays = arrays
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.block_size = block_size
        self.generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        cuda = self.device.type == "cuda"
        n = len(self.dataset)
        size = min(self.block_size, n)
        count = (n + size - 1) // size
        order = torch.randperm(count, generator=self.generator).tolist()
        local = torch.Generator(device=self.device)
        local.manual_seed(torch.empty((), dtype=torch.int64).random_(generator=self.generator).item())
        host = {k: torch.empty((size, *a.shape[1:]), dtype=torch.from_numpy(
            np.empty(0, dtype=a.dtype)).dtype, pin_memory=cuda) for k, a in self.arrays.items()}
        buffers = [{k: torch.empty_like(v, device=self.device) for k, v in host.items()}
                   for _ in range(2)]
        stream = torch.cuda.Stream(device=self.device) if cuda else None
        if cuda:
            stream.wait_stream(torch.cuda.current_stream(self.device))

        def fill(i, consumed):
            start = perf_counter()
            lo = order[i] * size
            rows = min(size, n - lo)
            for k, a in self.arrays.items():
                np.copyto(host[k][:rows].numpy(), a[lo:lo + rows])
            loaded = perf_counter()
            slot = buffers[i % 2]
            if cuda:
                with torch.cuda.stream(stream):
                    if consumed is not None:
                        stream.wait_event(consumed)
                    for k, v in slot.items():
                        v[:rows].copy_(host[k][:rows], non_blocking=True)
                    # Only the producer waits. It can then safely refill host.
                    stream.synchronize()
            else:
                for k, v in slot.items():
                    v[:rows].copy_(host[k][:rows])
            return rows, loaded - start, perf_counter() - loaded

        pending = None
        consumed = [None, None]
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(fill, 0, None)
            for i in range(count):
                start = perf_counter()
                rows, read, transfer = future.result()
                wait = perf_counter() - start
                if i + 1 < count:
                    future = pool.submit(fill, i + 1, consumed[(i + 1) % 2])
                print(f"block={i + 1}/{count} index={order[i]} rows={rows} "
                      f"read_s={read:.3f} copy_s={transfer:.3f} wait_s={wait:.3f}", flush=True)
                perm = torch.randperm(rows, generator=local, device=self.device)
                pos = 0
                while pos < rows:
                    used = 0 if pending is None else len(next(iter(pending.values())))
                    ids = perm[pos:pos + self.batch_size - used]
                    pos += len(ids)
                    batch = {k: v.index_select(0, ids) for k, v in buffers[i % 2].items()}
                    if pending is not None:
                        batch = {k: torch.cat((pending[k], v)) for k, v in batch.items()}
                    if used + len(ids) == self.batch_size:
                        pending = None
                        yield batch
                    else:
                        pending = batch
                if cuda:
                    consumed[i % 2] = torch.cuda.current_stream(self.device).record_event()
            if pending is not None:
                yield pending
