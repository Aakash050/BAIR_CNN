"""Append community BAIR training clips while preserving the original holdouts."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def prepare(base, parquet, output):
    base, output = base.resolve(), output.resolve()
    manifest = pd.read_csv(base / "manifest.csv", dtype={"clip_id": str})
    source_ids = set(manifest.source_id)
    content_hashes = set(manifest.content_sha256)
    output.mkdir(parents=True, exist_ok=False)
    (output / "clips").mkdir()
    for path in manifest.path:
        (output / path).symlink_to(base / path)

    appended = []
    columns = ["clip_id", "source_split", "video_aux1_mp4", "actions"]
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=32, columns=columns):
        for item in batch.to_pylist():
            source_id = f"hf/{item['clip_id']}"
            if item["source_split"] != "train" or source_id in source_ids:
                continue
            with av.open(io.BytesIO(item["video_aux1_mp4"]), format="mp4") as video:
                frames = np.stack([frame.to_ndarray(format="rgb24") for frame in video.decode(video=0)])
            actions = np.asarray(item["actions"], dtype=np.float32)
            if frames.shape != (30, 64, 64, 3) or actions.shape != (30, 4) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid BAIR clip {source_id}")
            actions = actions[:-1].copy()
            content_hash = hashlib.sha256(frames.tobytes() + actions.tobytes()).hexdigest()
            if content_hash in content_hashes:
                raise ValueError(f"Duplicate BAIR content for {source_id}")
            clip_id = hashlib.sha256(source_id.encode()).hexdigest()[:20]
            relative = f"clips/{clip_id}.npz"
            with (output / relative).open("xb") as stream:
                np.savez_compressed(stream, frames=frames, actions=actions)
            appended.append(dict(clip_id=clip_id, source_id=source_id, source_split="train",
                                 path=relative, frames=len(frames), content_sha256=content_hash, split="train"))
            source_ids.add(source_id)
            content_hashes.add(content_hash)
    if not appended:
        raise ValueError("The expanded Parquet file supplied no new training clips")

    expanded = pd.concat([manifest, pd.DataFrame(appended)]).sort_values(["split", "clip_id"])
    csv_text = expanded.to_csv(index=False)
    metadata = json.loads((base / "metadata.json").read_text())
    metadata.update(manifest_sha256=hashlib.sha256(csv_text.encode()).hexdigest(),
                    validation_fraction=float((expanded.split == "val").sum() / (expanded.source_split == "train").sum()),
                    max_train_clips=int((expanded.source_split == "train").sum()),
                    added_training_clips=len(appended),
                    parent_manifest_sha256=metadata["manifest_sha256"])
    provenance = parquet.parent / "source.json"
    if provenance.exists():
        metadata["parquet_provenance"] = json.loads(provenance.read_text())

    training_actions = []
    for path in expanded.loc[expanded.split == "train", "path"]:
        with np.load(output / path, allow_pickle=False) as clip:
            training_actions.append(clip["actions"].astype(np.float64))
    actions = np.concatenate(training_actions)
    np.savez(output / "action_stats.npz", mean=actions.mean(axis=0).astype(np.float32),
             std=actions.std(axis=0).clip(min=1e-6).astype(np.float32))
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "manifest.csv").write_text(csv_text)
    print(expanded.groupby("split").size().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.base, args.parquet, args.output)
