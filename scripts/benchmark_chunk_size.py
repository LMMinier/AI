#!/usr/bin/env python3
"""Benchmark optimal chunk_size for RFTVertexCodec assembly backend."""
import numpy as np
import time
from algorithms.rft.compression.rft_vertex_codec import encode_tensor, enable_assembly_rft

enable_assembly_rft(True)

data = np.random.randn(1024, 3).astype(np.float64)

print('--- CHUNK SIZE BENCHMARK ---')
for cs in [64, 128, 256, 512, 1024]:
    t0 = time.time()
    encoded = encode_tensor(data, chunk_size=cs)
    elapsed = round(time.time() - t0, 3)
    print(f'chunk={cs:<6} | Time: {elapsed:>7}s | Backend: {encoded["backend"]}')

print('--- DONE ---')
