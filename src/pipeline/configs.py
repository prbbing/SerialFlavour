"""Runtime choices, independent of experiment JSON and processed cache identity."""

# New CUDA training runs. Use "global_shuffle" for the original DataLoader.
TRAIN_LOADING = "gpu_block_shuffle"
BLOCK_SIZE = 2**17
NUM_BUFFERS = 2
