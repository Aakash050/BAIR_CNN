"""Compare action arrays in the official BAIR test TFRecord and the community mirror."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import pyarrow.parquet as pq
from google.protobuf import descriptor_pool, message_factory
from google.protobuf.descriptor_pb2 import FileDescriptorProto


def example_type():
    # Wire-compatible subset of tf.train.Example. Image and other fields are skipped.
    schema = FileDescriptorProto(name="bair_action.proto", syntax="proto3")
    floats = schema.message_type.add(name="FloatList")
    floats.field.add(name="value", number=1, type=2, label=3)
    feature = schema.message_type.add(name="Feature")
    feature.field.add(name="float_list", number=2, type=11, type_name=".FloatList")
    features = schema.message_type.add(name="Features")
    entry = features.nested_type.add(name="FeatureEntry")
    entry.options.map_entry = True
    entry.field.add(name="key", number=1, type=9)
    entry.field.add(name="value", number=2, type=11, type_name=".Feature")
    features.field.add(name="feature", number=1, type=11, type_name=".Features.FeatureEntry", label=3)
    example = schema.message_type.add(name="Example")
    example.field.add(name="features", number=1, type=11, type_name=".Features")
    pool = descriptor_pool.DescriptorPool()
    pool.Add(schema)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("Example"))


def read_original(path):
    example = example_type()
    actions, positions = [], []
    with path.open("rb") as stream:
        while header := stream.read(12):
            length, _ = struct.unpack("<QI", header)
            payload = stream.read(length)
            if len(payload) != length or len(stream.read(4)) != 4:
                raise ValueError(f"Truncated TFRecord: {path}")
            features = example.FromString(payload).features.feature
            actions.append([features[f"{t}/action"].float_list.value for t in range(30)])
            positions.append([features[f"{t}/endeffector_pos"].float_list.value for t in range(30)])
    return np.asarray(actions, dtype=np.float32), np.asarray(positions, dtype=np.float64)


def pair_phase(actions):
    return {
        "even": int((actions[:, 0::2] == actions[:, 1::2]).all(axis=(1, 2)).sum()),
        "odd": int((actions[:, 1:-1:2] == actions[:, 2::2]).all(axis=(1, 2)).sum()),
    }


def compare(raw, parquet):
    original, position = read_original(raw)
    rows = pq.read_table(parquet, columns=["clip_id", "source_split", "actions"]).to_pylist()
    community = {int(row["clip_id"].split("/")[1]): row["actions"]
                 for row in rows if row["source_split"] == "test"}
    if original.shape != (256, 30, 4) or position.shape != (256, 30, 3) or set(community) != set(range(256)):
        raise ValueError("Expected all 256 clips in original TFRecord order and the re-encode")
    reencoded = np.asarray([community[i] for i in range(256)], dtype=np.float32)
    delta = np.diff(position[:, :, :2], axis=1)
    correlations = {}
    for lag in range(-3, 4):
        t = np.arange(max(0, -lag), min(29, 30 - lag))
        correlations[lag] = [float(np.corrcoef(original[:, t + lag, dim].ravel(), delta[:, t, dim].ravel())[0, 1])
                             for dim in range(2)]
    with raw.open("rb") as stream:
        raw_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(tfrecord_sha256=raw_sha256, clips=len(original), original_pair_phase=pair_phase(original),
                community_pair_phase=pair_phase(reencoded),
                exact_action_sequences=int((original == reencoded).all(axis=(1, 2)).sum()),
                xy_action_vs_next_position_delta_by_action_lag=correlations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tfrecord", type=Path)
    parser.add_argument("parquet", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.tfrecord, args.parquet), indent=2))
