"""Prepare the pooled, group-aware Phase 2 repeated holdouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load_dataset import ALL_COLUMNS_WITH_DIFFICULTY, NSL_KDD_FEATURES, load_nsl_kdd_file
from src.data.preprocessing import ConditionalPreprocessor
from src.utils.config import load_yaml_config, resolve_path

X_FEATURES = ["duration", "protocol_type", "land", "wrong_fragment", "urgent"]
W_FEATURES = NSL_KDD_FEATURES[9:]
EXCLUDED = ["service", "flag", "src_bytes", "dst_bytes"]
BINARY = ["logged_in", "root_shell", "is_host_login", "is_guest_login"]
RATES = [name for name in W_FEATURES if name.endswith("_rate")]
LABELS = set("""
normal back buffer_overflow ftp_write guess_passwd imap ipsweep land loadmodule
multihop neptune nmap perl phf pod portsweep rootkit satan smurf spy teardrop warezclient
warezmaster apache2 httptunnel mailbomb mscan named processtable ps saint sendmail
snmpgetattack snmpguess sqlattack udpstorm worm xlock xsnoop xterm
""".split())
PROTOCOLS = {"tcp", "udp", "icmp"}
PARTITIONS = ("train", "val", "test")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def build_default_feature_mapping() -> dict:
    return {
        "version": "phase2",
        "cost_basis": "Inexpensive and expensive designations are research assumptions.",
        "X": [
            {"name": name, "type": {"protocol_type": "categorical", "land": "binary"}.get(name, "numerical")}
            for name in X_FEATURES
        ],
        "W": [{"name": name, "type": "binary" if name in BINARY else "numerical",
               "domain": "rate" if name in RATES else "ordinal_0_2" if name == "su_attempted"
               else "binary" if name in BINARY else "count"} for name in W_FEATURES],
        "Y": {"normal": 0, "attack": 1},
        "excluded": EXCLUDED,
        "metadata": ["attack_subtype", "difficulty_level", "source_file", "source_row", "row_id"],
    }


def encode_labels(raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    labels = raw.str.strip().str.rstrip(".").str.strip()
    unknown = set(labels.dropna()) - LABELS
    if labels.isna().any() or unknown:
        raise ValueError(f"Invalid or missing NSL-KDD labels: {sorted(unknown)}")
    return labels, labels.ne("normal").astype("uint8")


def validate_feature_mapping(mapping: dict, *frames: pd.DataFrame) -> None:
    x = [f["name"] for f in mapping["X"]]
    w = [f["name"] for f in mapping["W"]]
    columns = x + w + mapping["excluded"]
    if x != X_FEATURES or w != W_FEATURES or len(columns) != 41 or set(columns) != set(NSL_KDD_FEATURES):
        raise ValueError("Expected the ordered 5 X, 32 W and 4 excluded NSL-KDD features.")
    for frame in frames:
        if list(frame.columns) != ALL_COLUMNS_WITH_DIFFICULTY or frame.isna().any().any():
            raise ValueError("Expected the full 43-column NSL-KDD schema and no missing values.")
        if not set(frame.protocol_type).issubset(PROTOCOLS):
            raise ValueError("Invalid protocol in source file.")
        for name in w + [f for f in x if f != "protocol_type"]:
            values = frame[name].to_numpy(dtype=float)
            upper = 1 if name in RATES + BINARY + ["land"] else 2 if name == "su_attempted" else np.inf
            if (not np.isfinite(values).all() or (values < 0).any() or (values > upper).any()
                or (name not in RATES and (values != np.rint(values)).any())
                or (name in RATES and not np.allclose(values, np.round(values, 2), atol=1e-8, rtol=0))):
                raise ValueError(f"Invalid values in {name}.")


def audit_duplicates(frame: pd.DataFrame, groups: np.ndarray | None = None) -> dict:
    if groups is None:
        groups = frame.groupby(list(frame.columns), sort=False, dropna=False).ngroup().to_numpy()
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return {"groups": len(counts), "duplicate_groups": int((counts > 1).sum()),
            "duplicate_rows_beyond_first": len(frame) - len(counts),
            "rows_in_duplicate_groups": int((counts[inverse] > 1).sum())}


def load_pool(cfg: dict) -> tuple[pd.DataFrame, dict]:
    sources = cfg["dataset"]
    frames, input_hashes = [], {}
    mapping = build_default_feature_mapping()
    for name, expected in zip((sources["train_file"], sources["test_file"]), sources["expected_rows"]):
        path = resolve_path(sources["raw_dir"]) / name
        df = load_nsl_kdd_file(path)
        if len(df) != expected:
            raise ValueError(f"{name}: expected {expected} rows, found {len(df)}.")
        validate_feature_mapping(mapping, df)
        df["attack_subtype"], df["Y"] = encode_labels(df["class"])
        df["source_file"] = name
        df["source_row"] = np.arange(1, len(df) + 1)
        df["row_id"] = name + ":" + df.source_row.astype(str)
        frames.append(df)
        input_hashes[name] = sha256(path)
    pool = pd.concat(frames, ignore_index=True)
    model_columns = X_FEATURES + ["Y"] + W_FEATURES
    pool["group_id"] = pool.groupby(model_columns, sort=False).ngroup()
    crossing = pool.groupby("group_id").source_file.nunique().gt(1)
    exact = pool.groupby(ALL_COLUMNS_WITH_DIFFICULTY, sort=False).ngroup()
    exact_crossing = pool.groupby(exact).source_file.nunique().gt(1)
    audit = {
        "input_hashes": input_hashes, "source_counts": pool.source_file.value_counts().to_dict(),
        "exact_records": {**audit_duplicates(pool, exact.to_numpy()),
                          "groups_crossing_original_files": int(exact_crossing.sum())},
        "modelling_records": {**audit_duplicates(pool, pool.group_id.to_numpy()),
                              "groups_crossing_original_files": int(crossing.sum())},
        "deduplication": "Keep all rows. Group on exact retained (X,Y,W).",
        "su_attempted_values": sorted(map(int, pool.su_attempted.unique())),
    }
    return pool, audit


def partition_groups(pool: pd.DataFrame, seed: int, test_size: float, validation_size: float) -> dict:
    if not 0 < test_size < 1 or not 0 < validation_size < 1:
        raise ValueError("Split fractions must be in (0, 1).")
    rng = np.random.default_rng(seed)
    groups = pool.groupby("group_id", sort=False).agg(y=("Y", "first"), size=("Y", "size"))
    assignment = np.full(len(groups), -1, dtype=np.int8)
    for _, stratum in groups.groupby("y", sort=True):
        order = rng.permutation(len(stratum))
        ids = stratum.index.to_numpy()[order]
        sizes = stratum["size"].to_numpy()[order]
        cumulative = np.r_[0, np.cumsum(sizes)]
        test_end = np.abs(cumulative - cumulative[-1] * test_size).argmin()
        outer = cumulative[-1] - cumulative[test_end]
        val_end = test_end + np.abs(cumulative[test_end:] - cumulative[test_end] - outer * validation_size).argmin()
        assignment[ids[:test_end]] = 2
        assignment[ids[test_end:val_end]] = 1
        assignment[ids[val_end:]] = 0
    row_part = assignment[pool.group_id.to_numpy()]
    assert pool.row_id.is_unique and (row_part >= 0).all()
    partitions = {name: pool.loc[row_part == k] for k, name in enumerate(PARTITIONS)}
    if any(part.Y.nunique() != 2 for part in partitions.values()):
        raise ValueError("Each partition requires both Y classes.")
    return partitions


def summarize(part: pd.DataFrame) -> dict:
    return {
        "n_rows": len(part), "class_counts": part.Y.value_counts().to_dict(),
        "class_proportions": part.Y.value_counts(normalize=True).to_dict(),
        "subtype_counts": part.attack_subtype.value_counts().to_dict(),
        "source_counts": part.source_file.value_counts().to_dict(),
        "row_id_fingerprint": fingerprint(part.row_id.tolist()),
        "modelling_groups": int(part.group_id.nunique()),
    }


def run_data_pipeline(data_cfg_path="configs/data.yaml", output=None, resume=False) -> dict:
    cfg = load_yaml_config(data_cfg_path)
    root = Path(output) if output else resolve_path("data/phase2")
    pool, audit = load_pool(cfg)
    mapping = build_default_feature_mapping()
    write_json(root / "feature_mapping.json", mapping)
    split_cfg = cfg["splits"]
    seeds = split_cfg["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct holdout seeds.")
    reports = []
    for index, seed in enumerate(seeds, 1):
        split_id = f"split_{index:02}"
        path = root / split_id
        processed = path / "processed"
        identity = fingerprint([cfg, mapping, audit["input_hashes"], split_id])
        manifest_path = path / "manifest.json"
        prep_file = processed / "preprocessor.joblib"
        if resume and manifest_path.exists() and prep_file.exists():
            existing = read_json(manifest_path)
            csvs_exist = all((path / part / f"{field}_{part}.csv").exists()
                            for part in PARTITIONS for field in ("X", "Y", "W", "metadata"))
            arrays_exist = all((processed / f"{field}_{part}.npy").exists()
                               for part in PARTITIONS for field in ("C", "W"))
            if (existing["identity"] == identity and csvs_exist and arrays_exist
                    and sha256(prep_file) == existing["preprocessor_hash"]):
                reports.append(existing)
                continue
        partitions = partition_groups(pool, seed, split_cfg["test_size"], split_cfg["validation_size"])
        train = partitions["train"]
        prep = ConditionalPreprocessor(mapping, rate_features=RATES, **cfg["preprocessing"])
        prep.fit(train[X_FEATURES], train[W_FEATURES])
        processed.mkdir(parents=True, exist_ok=True)
        prep_path = prep.save(processed / "preprocessor.joblib")
        train_subtypes = set(train.attack_subtype)
        report = {
            "experiment": "phase2", "split_id": split_id, "seed": seed, "identity": identity,
            "test_size": split_cfg["test_size"], "validation_size": split_cfg["validation_size"],
            "schema": prep.get_metadata(), "schema_fingerprint": fingerprint(prep.get_metadata()),
            "preprocessor_hash": sha256(prep_path), "partitions": {}, "unseen_subtypes": {},
            "subtype_overlap_with_train": {}, "status": "prepared",
        }
        for name, part in partitions.items():
            out = path / name
            out.mkdir(parents=True, exist_ok=True)
            for prefix, columns in (("X", X_FEATURES), ("Y", ["Y"]), ("W", W_FEATURES),
                                    ("metadata", mapping["metadata"][0:4] + ["group_id"])):
                part[["row_id", *columns]].to_csv(out / f"{prefix}_{name}.csv", index=False)
            np.save(processed / f"C_{name}.npy", prep.condition(part[X_FEATURES], part.Y.to_numpy()))
            np.save(processed / f"W_{name}.npy", prep.transform_W(part[W_FEATURES]))
            report["partitions"][name] = summarize(part)
            report["unseen_subtypes"][name] = sorted(set(part.attack_subtype) - train_subtypes)
            report["subtype_overlap_with_train"][name] = sorted(set(part.attack_subtype) & train_subtypes)
        write_json(manifest_path, report)
        print(split_id, {name: report["partitions"][name]["n_rows"] for name in PARTITIONS}, flush=True)
        reports.append(report)
    summary = {**audit, "split_ids": [report["split_id"] for report in reports], "configuration": cfg}
    write_json(root / "pool_manifest.json", summary)
    return summary


def read_partition(split_path: Path, name: str):
    path = split_path / name
    items = [pd.read_csv(path / f"{prefix}_{name}.csv", index_col="row_id")
             for prefix in ("X", "Y", "W", "metadata")]
    if not items[0].index.is_unique or not all(item.index.equals(items[0].index) for item in items):
        raise ValueError(f"Unaligned row IDs in {path}")
    if read_json(split_path / "manifest.json")["partitions"][name]["row_id_fingerprint"] != fingerprint(items[0].index.tolist()):
        raise ValueError(f"Row IDs differ from manifest in {path}")
    x, y, w, meta = items
    return x, y.Y.to_numpy(), w, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["phase2"], default="phase2")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run_data_pipeline(args.config, resume=args.resume)


if __name__ == "__main__":
    main()
