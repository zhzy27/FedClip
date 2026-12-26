"""Repartition trusted FedClip Cifar100/pat_20 shards without moving examples
across train/test. Independent adapter, not a replacement for dataset_utils.

References for partition semantics:
https://github.com/SMILELab-FL/FedLab/blob/master/fedlab/utils/dataset/functional.py
https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np

N, C = 20, 100


class PlainMetadata(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Unexpected object in CIFAR metadata")


def mapping(src):
    with (src / "rawdata/cifar-100-python/meta").open("rb") as f:
        names = PlainMetadata(f, encoding="latin1").load()["fine_label_names"]
    if len(names) != C or len(set(names)) != C or names[0] != "apple" or names[4] != "beaver":
        raise ValueError("Unexpected CIFAR-100 fine label order")
    return {name: i for i, name in enumerate(names)}


def read(path):
    # FedClip stores object arrays. Only use trusted local shards.
    with np.load(path, allow_pickle=True) as f:
        data = f["data"].item()
    x, y = np.asarray(data["x"]), np.asarray(data["y"])
    if (x.dtype != np.float32 or x.shape != (len(y), 3, 32, 32) or not np.isfinite(x).all()
            or y.ndim != 1 or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= C):
        raise ValueError(f"Unexpected image or label format in {path}")
    return x, y.astype(np.int64, copy=False)


def allocate(y, mode, seed):
    rng = np.random.RandomState(seed)
    if mode == "iid":
        # Equal-size random partition, as in FedLab's balanced homo_partition.
        return np.split(rng.permutation(len(y)), N)
    from sklearn.model_selection import StratifiedKFold
    folds = StratifiedKFold(n_splits=N, shuffle=True, random_state=seed)
    # Each held-out index vector becomes a distinct client, no classifier is fit.
    return [rng.permutation(ids) for _, ids in folds.split(np.zeros(len(y)), y)]


def redistribute(src, root, split, size, mode, seed, hashes):
    x = np.empty((N * size, 3, 32, 32), dtype=np.float32)
    y = np.empty(N * size, dtype=np.int64)
    for cid in range(N):
        rel = f"{split}/{cid}.npz"
        path = src / rel
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
        images, labels = read(path)
        if len(labels) != size:
            raise ValueError(f"Expected {size} samples in {path}")
        x[cid*size:(cid+1)*size], y[cid*size:(cid+1)*size] = images, labels
    if np.bincount(y, minlength=C).min() < N:
        raise ValueError(f"Too few examples of a class in {split}")
    parts = allocate(y, mode, seed)
    if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(y))):
        raise RuntimeError("Missing or duplicate source indices")
    counts = np.array([np.bincount(y[idx], minlength=C) for idx in parts])
    if mode == "stratified" and np.ptp(counts, axis=0).max() > 1:
        raise RuntimeError("Failed per-class balance check")
    print(f"{split}: {len(y)} examples, {size}/client, min classes/client "
          f"{(counts > 0).sum(axis=1).min()}, max per-class count gap {np.ptp(counts, axis=0).max()}", flush=True)
    (root / split).mkdir()
    for cid, ids in enumerate(parts):
        if len(ids) != size:
            raise RuntimeError("Unexpected shard size")
        path = root / split / f"{cid}.npz"
        np.savez_compressed(path, data={"x": x[ids], "y": y[ids]})
        xx, yy = read(path)
        if not np.array_equal(xx, x[ids]) or not np.array_equal(yy, y[ids]):
            raise RuntimeError(f"Read-back failed: {path}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("Cifar100/pat_20"))
    parser.add_argument("--output", type=Path, required=True, help="New directory only")
    parser.add_argument("--mode", choices=["iid", "stratified"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32-1:
        parser.error("Seed must allow seed + 1 as a uint32")
    src, dst = args.source.resolve(), args.output.absolute()
    if os.path.lexists(dst) or src == dst.resolve() or src in dst.resolve().parents:
        parser.error("Choose a new output directory outside the source directory")
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if (cfg.get("partition"), cfg.get("class_per_client"), cfg.get("num_clients"),
            cfg.get("num_classes"), cfg.get("non_iid")) != ("pat", 20, N, C, True):
        parser.error("Expected existing 20-client CIFAR-100 Pat20 config")
    names = mapping(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    hashes = {}
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".fedclip-iid-") as tmp:
        root = Path(tmp)
        train = redistribute(src, root, "train", 2250, args.mode, args.seed, hashes)
        test = redistribute(src, root, "test", 750, args.mode, args.seed+1, hashes)
        total = train + test
        if not np.all(total.sum(axis=0) == 600):
            raise RuntimeError("Expected 600 examples per fine label across train and test")
        stats = [[[j, int(n)] for j, n in enumerate(row) if n] for row in total]
        meta = dict(num_clients=N, num_classes=C, non_iid=False, balance=True,
                    partition="pat", class_per_client=C, alpha=None,
                    batch_size=cfg.get("batch_size", 10), class_to_idx=names,
                    allocation_method=args.mode, source=str(src), source_sha256=hashes,
                    train_seed=args.seed, test_seed=args.seed+1,
                    train_label_counts=train.tolist(), test_label_counts=test.tolist())
        meta["Size of samples for labels in clients"] = stats
        (root / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if os.path.lexists(dst):
            raise FileExistsError(dst)
        root.rename(dst)
    print(f"Verified and saved {dst}")


if __name__ == "__main__":
    main()
