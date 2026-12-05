#!/usr/bin/env python
"""Qualitative comparison of three attribution methods on one test session.

Rows: Grad-CAM (7x7 layer), HiResCAM (14x14 layer) and Integrated Gradients; columns: the ten
slices of the volume, each titled with its gated-attention weight. The script is self-contained: the
architecture, attribution kernels, labelling rule, catalogue, split and dataset follow the training and
XAI benchmark notebooks, so the same test session, checkpoint and kernels are reproduced.

Attribution maps are brain-masked and normalised per slice by clipping at a percentile of the positive
values and applying a gamma, identically for all methods. Dividing by the raw maximum would let a few
outlier pixels of the sparse Integrated-Gradients map hide the rest of the signal.

The checkpoint (checkpoints/best_model_v2_unified.pt) is only read. Output:
checkpoints/xai_qualitative_comparison.png

    python tools/xai_qualitative_comparison_figure.py   # run from the repository root
"""
import json
import os
import random
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms

from transformers import MobileViTConfig, MobileViTForImageClassification
from pytorch_grad_cam.utils.image import show_cam_on_image

warnings.filterwarnings('ignore')

# =====================================================================
# Environment, constants and reproducibility
# =====================================================================
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.backends.mps.is_available():
    torch.mps.manual_seed(RANDOM_SEED)


def resolve_device() -> torch.device:
    """Pick CUDA, then MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


device = resolve_device()

BASE_DIR = Path(os.environ.get('ALZHEIMER_BASE_DIR', Path.cwd()))
if not (BASE_DIR / 'oasis_data' / 'clinical_metadata.json').exists():
    raise FileNotFoundError(
        'Project root not found: run from the repository root or set ALZHEIMER_BASE_DIR to a '
        'directory containing oasis_data/clinical_metadata.json.')

CLINICAL_JSON        = BASE_DIR / 'oasis_data' / 'clinical_metadata.json'
FREESURFER_DIR       = BASE_DIR / 'oasis_data' / 'freesurfer_data'
SLICE_CACHE_DIR      = BASE_DIR / 'oasis_data' / 'slice_cache'
ADNI_CLINICAL_JSON   = BASE_DIR / 'adni_data' / 'clinical_metadata.json'
ADNI_FREESURFER_DIR  = BASE_DIR / 'adni_data' / 'freesurfer_data'
ADNI_SLICE_CACHE_DIR = BASE_DIR / 'adni_data' / 'slice_cache'
CHECKPOINT_DIR       = BASE_DIR / 'checkpoints'
SLICE_CACHE_DIRS     = {'OASIS': SLICE_CACHE_DIR, 'ADNI': ADNI_SLICE_CACHE_DIR}
SPLIT_MANIFEST_PATH  = CHECKPOINT_DIR / 'split_manifest.json'

MODEL_NAME     = 'apple/mobilevit-small'
IMG_SIZE       = 224
NUM_CLASSES    = 3
CLASS_NAMES    = ['CN', 'MCI', 'AD']
LABEL_MAP      = {'CN': 0, 'MCI': 1, 'AD': 2}
LABEL_PRIORITY = {'AD': 2, 'MCI': 1, 'CN': 0}
N_AXIAL, N_CORONAL, N_SAGITTAL = 5, 3, 2
SLICES_PER_VOL = N_AXIAL + N_CORONAL + N_SAGITTAL
TABULAR_DIM, TABULAR_HIDDEN_DIM = 8, 64

# Anatomical display names: files `slice_*.png` are anatomically coronal and `coronal_*.png`
# anatomically axial; file names and extraction bands are unchanged.
plane_names = ([f'Coronal {i+1}' for i in range(N_AXIAL)] + [f'Axial {i+1}' for i in range(N_CORONAL)]
               + [f'Sagittal {i+1}' for i in range(N_SAGITTAL)])

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
base_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def build_tabular_vector(gender, age_norm, mmse_norm, has_mmse, apoe4, has_apoe,
                          has_gender=1.0, has_age=1.0) -> List[float]:
    """8-D covariate vector: (value, availability flag) pairs for gender, age, MMSE and APOE4."""
    return [gender, has_gender, age_norm, has_age, mmse_norm, has_mmse, apoe4, has_apoe]


# =====================================================================
# Model architecture and attribution kernels (same as the training and XAI notebooks)
# =====================================================================
class GatedAttentionFusion(nn.Module):
    """Gated attention MIL pooling with a residual mean path."""

    def __init__(self, in_features: int = 640, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.attention_V = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.Sigmoid())
        self.attention_weights = nn.Linear(hidden_dim, 1)
        self.fusion_norm = nn.LayerNorm(in_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h):
        A_gate = self.attention_weights(self.attention_V(h) * self.attention_U(h))
        attn_scores = torch.softmax(A_gate, dim=1)
        volume_rep = self.fusion_norm(torch.sum(attn_scores * h, dim=1) + h.mean(dim=1))
        return self.dropout(volume_rep), attn_scores.squeeze(-1)


class MobileViT25DMultimodalV2(nn.Module):
    """2.5D multimodal MobileViT classifier (backbone, slice positions, gated fusion, covariate branch, MLP head)."""

    def __init__(self, model_name: str = MODEL_NAME, num_classes: int = NUM_CLASSES,
                 num_slices: int = SLICES_PER_VOL, embed_dim: int = 640, hidden_dim: int = 128,
                 tabular_input_dim: int = TABULAR_DIM, tabular_hidden_dim: int = TABULAR_HIDDEN_DIM,
                 pretrained: bool = True):
        super().__init__()
        self.num_slices, self.embed_dim = num_slices, embed_dim
        self.tabular_input_dim, self.tabular_hidden_dim = tabular_input_dim, tabular_hidden_dim
        cfg = MobileViTConfig.from_pretrained(model_name)
        cfg.num_labels = num_classes
        hf_model = (MobileViTForImageClassification.from_pretrained(model_name, config=cfg, ignore_mismatched_sizes=True)
                    if pretrained else MobileViTForImageClassification(cfg))
        self.backbone = hf_model.mobilevit
        self.slice_pos_embed = nn.Parameter(torch.randn(1, num_slices, embed_dim) * 0.02)
        self.fusion = GatedAttentionFusion(in_features=embed_dim, hidden_dim=hidden_dim, dropout=0.2)
        self.tabular_proj = nn.Sequential(
            nn.Linear(tabular_input_dim, tabular_hidden_dim), nn.SiLU(),
            nn.Linear(tabular_hidden_dim, tabular_hidden_dim), nn.LayerNorm(tabular_hidden_dim))
        fused_dim = embed_dim + tabular_hidden_dim
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(fused_dim, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, num_classes))

    def encode_volume(self, x):
        B, S, C, H, W = x.shape
        features = self.backbone(pixel_values=x.view(B * S, C, H, W)).last_hidden_state
        slice_emb = features.mean(dim=[-2, -1]).view(B, S, self.embed_dim)
        slice_emb = slice_emb + self.slice_pos_embed[:, :S, :]
        return self.fusion(slice_emb)

    def forward(self, x, tabular_feat=None, return_attention: bool = False):
        volume_rep, attn_weights = self.encode_volume(x)
        if tabular_feat is None:
            tabular_feat = torch.zeros((x.size(0), self.tabular_input_dim), device=x.device, dtype=torch.float32)
        else:
            tabular_feat = tabular_feat.to(x.device).float()
        logits = self.classifier(torch.cat([volume_rep, self.tabular_proj(tabular_feat)], dim=-1))
        return (logits, attn_weights) if return_attention else logits


_IMEAN = np.array(IMAGENET_MEAN, dtype=np.float32)
_ISTD = np.array(IMAGENET_STD, dtype=np.float32)


def _get_backbone_module(model, dotted: str):
    """Resolve a dotted layer path inside the backbone."""
    m = model.backbone
    for part in dotted.split('.'):
        m = m[int(part)] if part.isdigit() else getattr(m, part)
    return m


def cam_attr(model, vol_tensor, tab_tensor, target_id,
             layer: str = 'conv_1x1_exp', mode: str = 'hirescam') -> np.ndarray:
    """Grad-CAM or HiResCAM maps of all slices from one backward pass, each scaled to [0, 1]."""
    model.eval()
    store = {}
    h = _get_backbone_module(model, layer).register_forward_hook(
        lambda _m, _i, _o: store.__setitem__('a', _o[0] if isinstance(_o, (tuple, list)) else _o))
    try:
        with torch.enable_grad():
            v = vol_tensor.unsqueeze(0).to(device)
            t = tab_tensor.unsqueeze(0).to(device)
            logits = model(v, tabular_feat=t)
            g = torch.autograd.grad(logits[0, int(target_id)], store['a'])[0]
        a = store['a'].detach()
    finally:
        h.remove()
    if mode == 'gradcam':
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * a).sum(dim=1, keepdim=True))
    elif mode == 'hirescam':
        cam = torch.relu((g * a).sum(dim=1, keepdim=True))
    else:
        raise ValueError(f'unknown mode {mode!r}')
    cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode='bilinear', align_corners=False)[:, 0]
    cam = cam.detach().cpu().numpy()
    for _s in range(cam.shape[0]):
        _mx = cam[_s].max()
        if _mx > 0:
            cam[_s] = cam[_s] / _mx
    return cam


def _ig_raw(model, vol_tensor, tab_tensor, target_id, steps: int = 16, chunk: int = 4,
            baseline: str = 'blur'):
    """Integrated gradients from a blurred or black baseline; returns (attribution, F(x) - F(baseline), sum of attributions)."""
    model.eval()
    v0 = vol_tensor.to(device)
    px = v0.cpu().numpy() * _ISTD[None, :, None, None] + _IMEAN[None, :, None, None]
    if baseline == 'blur':
        bpx = np.stack([gaussian_filter(px[s], sigma=(0, 8, 8)) for s in range(px.shape[0])])
        base = torch.tensor((bpx - _IMEAN[None, :, None, None]) / _ISTD[None, :, None, None],
                             dtype=torch.float32, device=device)
    elif baseline == 'black':
        base = torch.tensor((0.0 - _IMEAN[None, :, None, None]) / _ISTD[None, :, None, None],
                             dtype=torch.float32, device=device).expand_as(v0).contiguous()
    else:
        raise ValueError(baseline)
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=device)
    diff = v0 - base
    grad_acc = torch.zeros_like(v0)
    t = tab_tensor.unsqueeze(0).to(device)
    for i in range(0, steps, chunk):
        al = alphas[i:i + chunk]
        xb = (base.unsqueeze(0) + al[:, None, None, None, None] * diff.unsqueeze(0)).requires_grad_(True)
        gb = torch.autograd.grad(model(xb, tabular_feat=t.expand(xb.size(0), -1))[:, int(target_id)].sum(), xb)[0]
        grad_acc += gb.sum(0).detach()
    ig = diff * grad_acc / steps
    with torch.no_grad():
        fx = float(model(v0.unsqueeze(0), tabular_feat=t)[0, int(target_id)])
        fb = float(model(base.unsqueeze(0), tabular_feat=t)[0, int(target_id)])
    return ig, fx - fb, float(ig.sum())


def ig_attr(model, vol_tensor, tab_tensor, target_id, steps: int = 16, chunk: int = 4,
            baseline: str = 'blur') -> np.ndarray:
    """Positive integrated-gradients maps of all slices, each scaled to [0, 1]."""
    ig, _, _ = _ig_raw(model, vol_tensor, tab_tensor, target_id, steps, chunk, baseline)
    att = torch.relu(ig.sum(dim=1)).cpu().numpy()
    for _s in range(att.shape[0]):
        _mx = att[_s].max()
        if _mx > 0:
            att[_s] = att[_s] / _mx
    return att


# The three compared methods
IG_STEPS = 16
METHOD_GRADCAM7 = lambda _m, _v, _t, _p: cam_attr(_m, _v, _t, _p, layer='conv_1x1_exp',    mode='gradcam')
METHOD_HIRES14  = lambda _m, _v, _t, _p: cam_attr(_m, _v, _t, _p, layer='encoder.layer.3', mode='hirescam')
METHOD_IG_INPUT = lambda _m, _v, _t, _p: ig_attr(_m, _v, _t, _p, steps=IG_STEPS, chunk=4, baseline='blur')


# =====================================================================
# Labelling rule, catalogue, split and dataset
# =====================================================================
def map_cdr_to_label(dx1: str, cdr: str) -> Optional[str]:
    """Map CDR (or, when missing, the free-text diagnosis) to CN / MCI / AD."""
    try:
        cdr_val = float(cdr)
    except (ValueError, TypeError):
        dx1_clean = str(dx1).lower().strip()
        if 'cognitively normal' in dx1_clean or 'normal' in dx1_clean:
            return 'CN'
        elif any(k in dx1_clean for k in ['mci', 'mild cognitive', 'impairment']):
            return 'MCI'
        elif any(k in dx1_clean for k in ['alzheimer', 'dementia', 'ad', 'probable ad', 'possible ad']):
            return 'AD'
        return None
    if cdr_val == 0:
        return 'CN'
    elif cdr_val == 0.5:
        return 'MCI'
    elif cdr_val >= 1.0:
        return 'AD'
    return None


def build_catalog(clinical_json_path: Path, freesurfer_dir: Path, cohort_name: str, require_aseg: bool = True) -> pd.DataFrame:
    """Catalogue the labelled sessions of a cohort with their normalised covariates."""
    with open(clinical_json_path) as f:
        clinical_meta = json.load(f)
    catalog = []
    for session_id, info in clinical_meta.items():
        brain_path = freesurfer_dir / session_id / 'brain.mgz'
        if not brain_path.exists():
            brain_path = freesurfer_dir / session_id / 'mri' / 'brain.mgz'
        if not brain_path.exists():
            continue
        aseg_path = brain_path.parent / 'aseg.mgz'
        if require_aseg and not aseg_path.exists():
            continue

        label = map_cdr_to_label(info.get('diagnosis', ''), info.get('cdr', ''))
        if label is None:
            continue

        gender_str = str(info.get('gender', '')).lower()
        gender = 1.0 if 'male' in gender_str and 'female' not in gender_str else 0.0
        try:
            age_norm = float(np.clip((float(info.get('age_at_scan', '70')) - 47.0) / 50.0, 0.0, 1.0))
        except (ValueError, TypeError):
            age_norm = 0.5
        try:
            mmse_norm = float(np.clip((float(info.get('mmse', '')) - 7.0) / 23.0, 0.0, 1.0))
            has_mmse = 1.0
        except (ValueError, TypeError):
            mmse_norm, has_mmse = 0.0, 0.0
        apoe_raw = str(info.get('apoe', '')).strip()
        if apoe_raw in ('', '#N/A', '0', 'nan', 'None'):
            apoe4, has_apoe = 0.0, 0.0
        else:
            apoe4, has_apoe = (1.0 if '4' in apoe_raw else 0.0), 1.0

        catalog.append({'session_id': session_id, 'subject_id': info.get('subject_id', session_id.split('_')[0]),
                         'cohort': cohort_name, 'brain_path': str(brain_path), 'aseg_path': str(aseg_path),
                         'label': label, 'label_id': LABEL_MAP[label],
                         'gender': gender, 'age_norm': age_norm, 'mmse_norm': mmse_norm,
                         'has_mmse': has_mmse, 'apoe4': apoe4, 'has_apoe': has_apoe})
    return pd.DataFrame(catalog)


def filter_consistent_sessions(df: pd.DataFrame, priority: Dict[str, int] = LABEL_PRIORITY) -> pd.DataFrame:
    """Keep only sessions labelled with the subject's most severe label."""
    max_label = (df[['subject_id', 'label']].assign(lp=df['label'].map(priority))
                 .groupby('subject_id')['lp'].max().reset_index().rename(columns={'lp': 'max_lp'}))
    inv_priority = {v: k for k, v in priority.items()}
    max_label['max_label'] = max_label['max_lp'].map(inv_priority)
    merged = df.merge(max_label[['subject_id', 'max_label']], on='subject_id')
    return merged[merged['label'] == merged['max_label']].drop(columns='max_label').reset_index(drop=True)


class AlzheimerMultiPlaneXAIDataset(Dataset):
    """Ten cached slices per session with a zeroed covariate vector (image-only decision path)."""

    def __init__(self, data_df: pd.DataFrame):
        self.data = data_df.reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        sess_dir = Path(SLICE_CACHE_DIRS[row['cohort']]) / row['session_id']
        paths = ([sess_dir / f'slice_{i:03d}.png' for i in range(N_AXIAL)]
                 + [sess_dir / f'coronal_{i:03d}.png' for i in range(N_CORONAL)]
                 + [sess_dir / f'sagittal_{i:03d}.png' for i in range(N_SAGITTAL)])
        slices = [base_transform(Image.open(p).convert('RGB')) for p in paths]
        tab_full = torch.tensor(build_tabular_vector(float(row['gender']), float(row['age_norm']), float(row['mmse_norm']),
                                                       float(row['has_mmse']), float(row['apoe4']), float(row['has_apoe'])),
                                 dtype=torch.float32)
        # The primary decision path is image-only, so the covariates are zeroed
        tab = torch.zeros_like(tab_full)
        return torch.stack(slices, dim=0), tab, int(row['label_id'])


def load_test_dataset() -> AlzheimerMultiPlaneXAIDataset:
    """Build the test-fold dataset from the split manifest and verify that no training or validation subject is included."""
    df_oasis = build_catalog(CLINICAL_JSON, FREESURFER_DIR, 'OASIS', require_aseg=True)
    df_adni = build_catalog(ADNI_CLINICAL_JSON, ADNI_FREESURFER_DIR, 'ADNI', require_aseg=True)
    df_filtered = filter_consistent_sessions(pd.concat([df_oasis, df_adni], ignore_index=True))

    if not SPLIT_MANIFEST_PATH.exists():
        raise FileNotFoundError(f'{SPLIT_MANIFEST_PATH} not found.')
    with open(SPLIT_MANIFEST_PATH) as f:
        manifest = json.load(f)

    def take(subjects):
        return df_filtered[df_filtered['subject_id'].isin(set(subjects))].reset_index(drop=True)

    test_df = take(manifest['test'])
    fitted = set(manifest['train']) | set(manifest['val'])
    leak = set(test_df['subject_id']) & fitted
    assert not leak, f'test fold contains {len(leak)} fitted subjects: {sorted(leak)[:5]}'
    return AlzheimerMultiPlaneXAIDataset(test_df)


# =====================================================================
# Map normalisation for the figure
# =====================================================================
def normalize_masked_map(mc: np.ndarray, pct: float, gamma: float) -> np.ndarray:
    """Normalise a brain-masked map by clipping at a percentile of its positive values, then applying a gamma."""
    pos = mc[mc > 0]
    vmax = np.percentile(pos, pct) if pos.size else 1.0
    out = np.clip(mc / max(vmax, 1e-8), 0, 1)
    return out ** gamma


def main():
    """Select the first AD test session, compute the three attribution methods and save the figure."""
    # Normalisation parameters (percentile and gamma)
    PCT = 98.0
    GAMMA = 0.6

    out_path = BASE_DIR / 'checkpoints' / 'xai_qualitative_comparison.png'

    print(f'Compute device : {device}')
    test_dataset = load_test_dataset()
    print(f'Test fold      : {len(test_dataset)} sessions')

    model_v2 = MobileViT25DMultimodalV2().to(device)
    ckpt_path = CHECKPOINT_DIR / 'best_model_v2_unified.pt'
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_v2.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
    model_v2.eval()
    print(f'Checkpoint     : {ckpt_path} (read-only)')

    # First AD-labelled test session and its prediction
    rec_i = next(i for i in range(len(test_dataset)) if test_dataset.data['label'].iloc[i] == 'AD')
    vr, tr_, _ = test_dataset[rec_i]
    row_r = test_dataset.data.iloc[rec_i]
    with torch.no_grad():
        lg, aw = model_v2(vr.unsqueeze(0).to(device), tabular_feat=tr_.unsqueeze(0).to(device), return_attention=True)
        pid_r = lg.argmax(1).item()
        attn_r = aw[0].cpu().numpy()
        conf_r = torch.softmax(lg, -1)[0, pid_r].item()

    print(f'Selected session: {row_r["cohort"]} {row_r["session_id"]} | true {row_r["label"]} | '
          f'predicted {CLASS_NAMES[pid_r]} ({conf_r:.1%})')

    sd = SLICE_CACHE_DIRS[row_r['cohort']] / row_r['session_id']
    paths_r = ([sd / f'slice_{i:03d}.png' for i in range(N_AXIAL)]
               + [sd / f'coronal_{i:03d}.png' for i in range(N_CORONAL)]
               + [sd / f'sagittal_{i:03d}.png' for i in range(N_SAGITTAL)])
    imgs_r = [np.array(Image.open(p).convert('L').resize((IMG_SIZE, IMG_SIZE))).astype(np.float32) / 255.0
              for p in paths_r]
    rgb_r = [np.stack([im] * 3, -1) for im in imgs_r]

    # Attribution maps of the three methods
    print('Computing Grad-CAM 7x7 ...')
    maps_r = {'GradCAM 7x7': METHOD_GRADCAM7(model_v2, vr, tr_, pid_r)}
    print('Computing HiResCAM 14x14 ...')
    maps_r['HiResCAM 14x14'] = METHOD_HIRES14(model_v2, vr, tr_, pid_r)
    print(f'Computing Integrated Gradients ({IG_STEPS} steps, blur baseline) ...')
    maps_r['Integrated Gradients'] = METHOD_IG_INPUT(model_v2, vr, tr_, pid_r)

    # Figure: one row per method, one column per slice, titled with the attention weight
    fig = plt.figure(figsize=(24, 8.4))
    gs = fig.add_gridspec(3, SLICES_PER_VOL, height_ratios=[1.0, 1.0, 1.0], hspace=0.32, wspace=0.08)

    for r, (name, cams) in enumerate(maps_r.items()):
        for s in range(SLICES_PER_VOL):
            ax = fig.add_subplot(gs[r, s])
            mc = cams[s] * (imgs_r[s] > 0.04)
            mc = normalize_masked_map(mc, PCT, GAMMA)
            ax.imshow(show_cam_on_image(rgb_r[s], mc, use_rgb=True))
            if r == 0:
                ax.set_title(f'{plane_names[s]}\n{attn_r[s] * 100:.1f}%', fontsize=8, weight='bold')
            if s == 0:
                ax.text(-0.2, 0.5, name, transform=ax.transAxes, rotation=90,
                        va='center', ha='center', weight='bold', fontsize=10)
            ax.axis('off')

    plt.suptitle(f'Pipeline on {row_r["cohort"]} {row_r["session_id"]}  -  true {row_r["label"]}, '
                 f'predicted {CLASS_NAMES[pid_r]} ({conf_r:.0%})\n'
                 f'Per-column labels: slice name and its gated-attention MIL weight (%). '
                 f'Rows: the same volume seen by three attribution methods.',
                 fontsize=13, weight='bold')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out_path}')
    print(f'Normalisation  : percentile={PCT}, gamma={GAMMA}')


if __name__ == '__main__':
    main()
