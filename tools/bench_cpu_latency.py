#!/usr/bin/env python
"""Single-thread CPU latency of the 2.5D model (batch size 1, ten 224x224 slices, covariates zeroed).

The model classes are read from the main notebook (Cell 9), so no architecture code is duplicated here.
Weights come from checkpoints/best_model_v2_unified.pt; the backbone configuration comes from the local
Hugging Face cache (offline). Protocol: 5 warmup passes, then the mean of 20 timed passes, repeated 5 times.

    python tools/bench_cpu_latency.py   # run from the repository root, with no other heavy process running
"""
import json
import os
import platform
import statistics
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
import torch
import torch.nn as nn
from transformers import MobileViTConfig, MobileViTForImageClassification

NOTEBOOK = 'mobilevit_alzheimer_2,5D 2stage streamlined.ipynb'
CHECKPOINT = 'checkpoints/best_model_v2_unified.pt'
MODEL_NAME, NUM_CLASSES, SLICES_PER_VOL, TABULAR_DIM, TABULAR_HIDDEN_DIM, IMG_SIZE = 'apple/mobilevit-small', 3, 10, 8, 64, 224
WARMUP, TIMED, REPEATS = 5, 20, 5

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

with open(NOTEBOOK) as f:
    cells = [''.join(c['source']) for c in json.load(f)['cells'] if c['cell_type'] == 'code']
cell = next(c for c in cells if 'class GatedAttentionFusion' in c)
exec(cell[cell.index('class GatedAttentionFusion'):cell.index('class FocalLoss')])

model = MobileViT25DMultimodalV2(pretrained=False)
ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
print('load_state_dict:', model.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt, strict=True))
print(f'parameters {sum(p.numel() for p in model.parameters()):,} | threads {torch.get_num_threads()} | '
      f'{platform.platform()} | torch {torch.__version__}')
model.eval()

volume = torch.randn(1, SLICES_PER_VOL, 3, IMG_SIZE, IMG_SIZE)
covariates = torch.zeros(1, TABULAR_DIM)
trials = []
with torch.no_grad():
    for _ in range(REPEATS):
        for _ in range(WARMUP):
            model(volume, tabular_feat=covariates)
        t0 = time.perf_counter()
        for _ in range(TIMED):
            model(volume, tabular_feat=covariates)
        trials.append((time.perf_counter() - t0) / TIMED * 1000)
print('repetitions (ms/volume):', [round(t, 2) for t in trials])
print(f'mean {statistics.mean(trials):.2f} | median {statistics.median(trials):.2f} | '
      f'min {min(trials):.2f} | max {max(trials):.2f} ms/volume')
