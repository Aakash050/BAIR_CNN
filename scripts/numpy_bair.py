"""Torch-free reimplementation of the notebook 02/03 model, rollout, and metrics.

Used where PyTorch is unavailable. It reads the saved ``*_best.pt`` checkpoints
directly from their zip/pickle layout, reproduces ``ActionVideoModel`` and
``rollout`` from notebook 02 in float32 NumPy, and reproduces the notebook 03
``score_clip`` metrics (skimage SSIM with win_size=7, uniform window,
sample covariance, data_range=1, channel mean) with SciPy.

Inference only. It cannot train.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

CONTEXT, ACTION_DIM = 3, 4
MOTION_THRESHOLD = 10 / 255

# --------------------------------------------------------------------------- #
# Checkpoint reading (no torch import)
# --------------------------------------------------------------------------- #
_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64,
           "LongStorage": np.int64, "IntStorage": np.int32,
           "HalfStorage": np.float16, "BoolStorage": np.bool_}


class _StorageType:
    def __init__(self, name):
        self.name = name


def _rebuild_tensor_v2(storage, offset, size, stride, *_args):
    itemsize = storage.itemsize
    if len(size) == 0:
        return storage[offset].copy()
    arr = np.lib.stride_tricks.as_strided(
        storage[offset:], shape=tuple(size),
        strides=tuple(s * itemsize for s in stride))
    return np.ascontiguousarray(arr)


def load_checkpoint(path: Path) -> dict:
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        prefix = names[0].split("/")[0]
        byteorder = zf.read(f"{prefix}/byteorder").decode().strip() if f"{prefix}/byteorder" in names else "little"
        assert byteorder == "little", byteorder
        cache = {}

        class Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in _DTYPES:
                    return _StorageType(name)
                if module == "collections" and name == "OrderedDict":
                    return OrderedDict
                if module in {"builtins", "numpy", "numpy.core.multiarray",
                              "numpy._core.multiarray"}:
                    return super().find_class(module, name)
                raise pickle.UnpicklingError(f"Refusing {module}.{name}")

            def persistent_load(self, pid):
                _, stype, key, _location, numel = pid
                if key not in cache:
                    raw = zf.read(f"{prefix}/data/{key}")
                    cache[key] = np.frombuffer(raw, dtype=_DTYPES[stype.name])[:numel]
                return cache[key]

        return Unpickler(__import__("io").BytesIO(zf.read(f"{prefix}/data.pkl"))).load()


# --------------------------------------------------------------------------- #
# Layers (NCHW, float32)
# --------------------------------------------------------------------------- #
def conv2d(x, w, b, stride, pad):
    n, c, h, wd = x.shape
    o, _, kh, kw = w.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    oh = (h + 2 * pad - kh) // stride + 1
    ow = (wd + 2 * pad - kw) // stride + 1
    s = xp.strides
    cols = np.lib.stride_tricks.as_strided(
        xp, shape=(n, c, kh, kw, oh, ow),
        strides=(s[0], s[1], s[2], s[3], s[2] * stride, s[3] * stride))
    out = np.tensordot(cols, w, axes=([1, 2, 3], [1, 2, 3]))  # n, oh, ow, o
    return out.transpose(0, 3, 1, 2) + b[None, :, None, None]


def conv_transpose2d(x, w, b, stride, pad):
    """PyTorch ConvTranspose2d; weight shape (in, out, kh, kw)."""
    n, c, h, wd = x.shape
    _, o, kh, kw = w.shape
    # Scatter: each input pixel contributes w * x to a kh x kw patch.
    full_h, full_w = (h - 1) * stride + kh, (wd - 1) * stride + kw
    out = np.zeros((n, o, full_h, full_w), dtype=np.float32)
    contrib = np.tensordot(x, w, axes=([1], [0]))  # n, h, w, o, kh, kw
    for i in range(kh):
        for j in range(kw):
            out[:, :, i:i + stride * h:stride, j:j + stride * wd:stride] += \
                contrib[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    out = out[:, :, pad:full_h - pad, pad:full_w - pad]
    return out + b[None, :, None, None]


relu = lambda x: np.maximum(x, 0, dtype=np.float32)
sigmoid = lambda x: (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


class NumpyActionVideoModel:
    def __init__(self, state: dict):
        self.p = {k: np.asarray(v, dtype=np.float32) for k, v in state.items()}

    def __call__(self, context, action):
        p = self.p
        b = context.shape[0]
        assert context.shape[1:] == (3, 3, 64, 64)
        x = context.reshape(b, 9, 64, 64)
        x = relu(conv2d(x, p["encoder.0.weight"], p["encoder.0.bias"], 2, 1))
        x = relu(conv2d(x, p["encoder.2.weight"], p["encoder.2.bias"], 2, 1))
        x = relu(conv2d(x, p["encoder.4.weight"], p["encoder.4.bias"], 2, 1))
        a = relu(action.astype(np.float32) @ p["action_encoder.0.weight"].T + p["action_encoder.0.bias"])
        amap = np.broadcast_to(a[:, :, None, None], (b, a.shape[1], x.shape[2], x.shape[3]))
        x = relu(conv2d(np.concatenate([x, amap], axis=1), p["fuse.0.weight"], p["fuse.0.bias"], 1, 1))
        x = relu(conv_transpose2d(x, p["decoder.0.weight"], p["decoder.0.bias"], 2, 1))
        x = relu(conv_transpose2d(x, p["decoder.2.weight"], p["decoder.2.bias"], 2, 1))
        return sigmoid(conv_transpose2d(x, p["decoder.4.weight"], p["decoder.4.bias"], 2, 1))


def rollout(model, context, actions):
    history, preds = context, []
    for step in range(actions.shape[1]):
        pred = model(history, actions[:, step])
        preds.append(pred)
        history = np.concatenate([history[:, 1:], pred[:, None]], axis=1)
    return np.stack(preds, axis=1)


# --------------------------------------------------------------------------- #
# Data (mirrors notebook 03 BAIRWindows with all_windows=False)
# --------------------------------------------------------------------------- #
def load_split(data_dir: Path, split: str, horizon: int = 10):
    manifest = pd.read_csv(data_dir / "manifest.csv")
    metadata = json.loads((data_dir / "metadata.json").read_text())
    manifest_hash = hashlib.sha256((data_dir / "manifest.csv").read_bytes()).hexdigest()
    assert manifest_hash == metadata["manifest_sha256"]
    with np.load(data_dir / "action_stats.npz", allow_pickle=False) as st:
        mean, std = st["mean"].copy(), st["std"].copy()
    rows = manifest[manifest.split.eq(split)].sort_values("clip_id")
    ctx, act, tgt, raw_act, ids = [], [], [], [], []
    for row in rows.itertuples():
        with np.load(data_dir / row.path, allow_pickle=False) as clip:
            frames = clip["frames"][0:CONTEXT + horizon].copy()
            a0 = CONTEXT - 1
            actions = clip["actions"][a0:a0 + horizon].copy()
        assert len(actions) == horizon
        f = frames.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
        ctx.append(f[:CONTEXT]); tgt.append(f[CONTEXT:])
        raw_act.append(actions)
        # Notebook: torch.from_numpy((actions - mean) / std) then .to(device) (float32 on MPS)
        act.append(((actions - mean) / std))
        ids.append(row.clip_id)
    return dict(context=np.stack(ctx), actions=np.stack(act), target=np.stack(tgt),
                raw_actions=np.stack(raw_act), clip_id=ids, manifest=manifest,
                metadata=metadata, manifest_sha256=manifest_hash,
                action_mean=mean, action_std=std)


# --------------------------------------------------------------------------- #
# Metrics (mirrors notebook 03 score_clip)
# --------------------------------------------------------------------------- #
def ssim_skimage(im1, im2, win_size=7, data_range=1.0):
    """skimage.metrics.structural_similarity, channel_axis=-1, gaussian_weights=False."""
    vals = []
    for ch in range(im1.shape[-1]):
        x = im1[..., ch].astype(np.float64); y = im2[..., ch].astype(np.float64)
        np_ = win_size ** 2
        cov_norm = np_ / (np_ - 1)
        ux, uy = uniform_filter(x, win_size), uniform_filter(y, win_size)
        uxx, uyy, uxy = uniform_filter(x * x, win_size), uniform_filter(y * y, win_size), uniform_filter(x * y, win_size)
        vx, vy, vxy = cov_norm * (uxx - ux * ux), cov_norm * (uyy - uy * uy), cov_norm * (uxy - ux * uy)
        c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
        s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux ** 2 + uy ** 2 + c1) * (vx + vy + c2))
        pad = (win_size - 1) // 2
        vals.append(s[pad:-pad, pad:-pad].mean())
    return float(np.mean(vals))


def score_clip(pred, target, context):
    previous_truth = np.concatenate([context[-1:], target[:-1]], axis=0)
    moving = np.abs(target - previous_truth).mean(axis=1) > MOTION_THRESHOLD
    rows = []
    for k in range(len(target)):
        error = (pred[k] - target[k]) ** 2
        mse = float(error.mean())
        mp = int(moving[k].sum())
        rows.append(dict(
            horizon=k + 1, mse=mse,
            psnr=float(-10 * np.log10(mse)) if mse > 0 else float("inf"),
            ssim=ssim_skimage(target[k].transpose(1, 2, 0), pred[k].transpose(1, 2, 0)),
            motion_mse=float(error.mean(axis=0)[moving[k]].mean()) if mp else np.nan,
            motion_pixels=mp))
    return rows


def paired_comparison(scores, reference, candidate, horizon, seed=4620, repetitions=2000, metric="mse"):
    """Notebook 03 paired_comparison (same RNG stream), generalised to any model column."""
    wide = scores[scores.horizon.eq(horizon)].pivot(index="clip_id", columns="model", values=metric)
    pair = wide[[reference, candidate]].dropna().to_numpy()
    den = pair[:, 0].mean()
    improvement = 100 * (1 - pair[:, 1].mean() / den)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(repetitions):
        s = pair[rng.integers(0, len(pair), size=len(pair))]
        if s[:, 0].mean() > 0:
            boot.append(100 * (1 - s[:, 1].mean() / s[:, 0].mean()))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(reference=reference, candidate=candidate, horizon=horizon,
                improvement_percent=improvement, ci_low=lo, ci_high=hi,
                point_estimate_meets_10_percent=bool(improvement >= 10), clips=len(pair))
