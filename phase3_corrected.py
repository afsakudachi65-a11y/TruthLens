"""Create and evaluate leakage-controlled Phase 3 data/model artifacts.

Run `python phase3_corrected.py prepare` before
`python phase3_corrected.py train`. Existing Phase 3 files are read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from predictor import clean_news_text


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
CORRECTED_DATA_DIR = DATASET_DIR / "corrected_v5"
CLEANED_OUTPUT_PATH = DATASET_DIR / "cleaned_dataset_v5.csv"
REPORT_DIR = ROOT / "reports" / "corrected_v5"
MODEL_DIR = ROOT / "models" / "corrected_v5"
SOURCE_SPLITS = ("train", "validation", "test")
SPLIT_RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
RANDOM_STATE = 42
NEAR_DUPLICATE_JACCARD = 0.80
QUARANTINED_RECORDS = {"train:025686", "test:004129"}
APPROVED_NEAR_DUPLICATE_GROUPS = (
    ("train:016486", "train:024081"),
    (
        "train:004877",
        "train:005414",
        "train:006153",
        "train:006397",
        "train:010479",
        "train:015704",
        "test:000188",
    ),
    ("validation:003638", "test:001211"),
    (
        "train:001734",
        "train:008212",
        "train:012874",
        "train:019378",
        "train:019529",
        "train:026188",
        "validation:004318",
        "validation:005197",
    ),
)
DATA_COLUMNS = [
    "title",
    "text",
    "subject",
    "date",
    "label",
    "title_clean",
    "text_clean",
    "combined_clean",
]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_source_splits() -> tuple[pd.DataFrame, dict[str, str]]:
    frames = []
    hashes = {}
    for split in SOURCE_SPLITS:
        path = DATASET_DIR / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Required source split not found: {path}")
        hashes[str(path.relative_to(ROOT))] = _file_sha256(path)
        frame = pd.read_csv(path, keep_default_na=False)
        missing = set(DATA_COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        frame = frame[DATA_COLUMNS].copy()
        frame["source_split"] = split
        frame["source_row"] = np.arange(1, len(frame) + 1)
        frame["record_id"] = [
            f"{split}:{row:06d}" for row in frame["source_row"]
        ]
        frame["source_label"] = frame["label"].astype(int)
        if not set(frame["source_label"].unique()).issubset({0, 1}):
            raise ValueError(f"{path.name} contains labels outside {{0, 1}}.")
        frame["label"] = frame["source_label"].map({0: 1, 1: 0}).astype(int)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if data["record_id"].duplicated().any():
        raise ValueError("Source record identifiers are not unique.")
    if set(data["label"].unique()) != {0, 1}:
        raise ValueError("Expected binary labels 0=Fake and 1=Real.")
    return data, hashes


def _exact_edges(
    data: pd.DataFrame,
    field: str,
    match_type: str,
) -> dict[tuple[int, int], dict[str, Any]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, value in enumerate(data[field].astype(str)):
        if value.strip():
            groups[hashlib.sha256(value.encode("utf-8")).hexdigest()].append(index)

    edges = {}
    for members in groups.values():
        for position, left in enumerate(members):
            for right in members[position + 1 :]:
                edge = (min(left, right), max(left, right))
                edges[edge] = {"match_types": {match_type}, "similarity": 1.0}
    return edges


def _word_shingle_jaccard(left_text: str, right_text: str, size: int = 5) -> float:
    def shingles(text: str) -> set[tuple[str, ...]]:
        tokens = re.findall(r"(?u)\b\w+\b", str(text).lower())
        if len(tokens) < size:
            return set()
        return set(zip(*(tokens[offset:] for offset in range(size))))

    left, right = shingles(left_text), shingles(right_text)
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _near_edges(
    data: pd.DataFrame,
    field: str,
    ngram_size: int,
    minimum_tokens: int,
    seed: int,
) -> dict[tuple[int, int], float]:
    texts = data[field].astype(str).tolist()
    token_counts = np.fromiter(
        (len(re.findall(r"(?u)\b\w+\b", text)) for text in texts),
        dtype=np.int32,
        count=len(texts),
    )
    vectorizer = HashingVectorizer(
        analyzer="word",
        ngram_range=(ngram_size, ngram_size),
        n_features=2**20,
        alternate_sign=False,
        binary=True,
        norm=None,
        dtype=np.uint8,
        token_pattern=r"(?u)\b\w+\b",
    )
    matrix = vectorizer.transform(texts)
    valid = np.flatnonzero(
        (token_counts >= minimum_tokens) & (np.diff(matrix.indptr) > 0)
    )

    rng = np.random.default_rng(seed)
    multipliers = rng.integers(1, 2**64, size=64, dtype=np.uint64) | np.uint64(1)
    offsets = rng.integers(0, 2**64, size=64, dtype=np.uint64)
    signatures = np.full(
        (len(data), 64), np.iinfo(np.uint64).max, dtype=np.uint64
    )
    for index in valid:
        features = matrix.indices[
            matrix.indptr[index] : matrix.indptr[index + 1]
        ].astype(np.uint64, copy=False)
        signatures[index] = (
            features[:, None] * multipliers[None, :] + offsets[None, :]
        ).min(axis=0)

    buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
    for index in valid:
        for band in range(16):
            key = (band,) + tuple(
                int(value)
                for value in signatures[index, band * 4 : (band + 1) * 4]
            )
            buckets[key].append(int(index))

    candidates: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        members.sort()
        for position, left in enumerate(members[:-1]):
            for right in members[position + 1 :]:
                candidates.add((left, right))

    matches = {}
    for left, right in candidates:
        left_features = matrix.indices[
            matrix.indptr[left] : matrix.indptr[left + 1]
        ]
        right_features = matrix.indices[
            matrix.indptr[right] : matrix.indptr[right + 1]
        ]
        intersection = np.intersect1d(
            left_features, right_features, assume_unique=True
        ).size
        union = len(left_features) + len(right_features) - intersection
        similarity = intersection / union if union else 1.0
        if (
            similarity >= NEAR_DUPLICATE_JACCARD
            and data.iloc[left][field] != data.iloc[right][field]
        ):
            matches[(left, right)] = float(similarity)
    return matches


def _add_edges(
    target: dict[tuple[int, int], dict[str, Any]],
    source: dict[tuple[int, int], dict[str, Any]],
) -> None:
    for edge, details in source.items():
        current = target.setdefault(
            edge, {"match_types": set(), "similarity": details["similarity"]}
        )
        current["match_types"].update(details["match_types"])
        current["similarity"] = max(current["similarity"], details["similarity"])


def _connected_components(
    record_count: int,
    edges: dict[tuple[int, int], dict[str, Any]],
) -> list[list[int]]:
    parent = list(range(record_count))
    sizes = [1] * record_count

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left, right in edges:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            continue
        if sizes[left_root] < sizes[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        sizes[left_root] += sizes[right_root]

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(record_count):
        groups[find(index)].append(index)
    return list(groups.values())


def _assign_groups(
    groups: list[dict[str, Any]],
    class_totals: dict[int, int],
) -> dict[str, str]:
    rng = np.random.default_rng(RANDOM_STATE)
    assignment = {}
    split_names = list(SPLIT_RATIOS)

    for label in (0, 1):
        label_groups = [group for group in groups if group["label"] == label]
        rng.shuffle(label_groups)
        label_groups.sort(key=lambda group: -group["size"])
        targets = np.array(
            [class_totals[label] * SPLIT_RATIOS[name] for name in split_names],
            dtype=float,
        )
        current = np.zeros(3, dtype=float)
        for group in label_groups:
            size = group["size"]
            costs = []
            for split_index in range(3):
                proposed = current.copy()
                proposed[split_index] += size
                normalized_error = (proposed - targets) / np.maximum(targets, 1)
                costs.append(float(np.dot(normalized_error, normalized_error)))
            best_cost = min(costs)
            choices = [index for index, cost in enumerate(costs) if cost == best_cost]
            selected = int(rng.choice(choices))
            current[selected] += size
            assignment[group["group_id"]] = split_names[selected]
    return assignment


def _group_id(record_ids: list[str]) -> str:
    content = "|".join(sorted(record_ids)).encode("utf-8")
    return "g_" + hashlib.sha256(content).hexdigest()[:16]


def _prepare() -> None:
    for path in (CORRECTED_DATA_DIR, REPORT_DIR, CLEANED_OUTPUT_PATH):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing correction output: {path}"
            )

    data, source_hashes = _load_source_splits()
    edges: dict[tuple[int, int], dict[str, Any]] = {}
    _add_edges(edges, _exact_edges(data, "title_clean", "exact_title"))
    _add_edges(edges, _exact_edges(data, "text_clean", "exact_body"))
    _add_edges(edges, _exact_edges(data, "combined_clean", "exact_combined"))

    body_near = _near_edges(data, "text_clean", ngram_size=5, minimum_tokens=20, seed=47)
    for edge, similarity in body_near.items():
        edges.setdefault(
            edge, {"match_types": set(), "similarity": similarity}
        )["match_types"].add("near_body")
        edges[edge]["similarity"] = max(edges[edge]["similarity"], similarity)

    title_near = _near_edges(
        data, "title_clean", ngram_size=2, minimum_tokens=4, seed=44
    )
    index_for_record = {
        str(record_id): index for index, record_id in enumerate(data["record_id"])
    }
    for record_ids in APPROVED_NEAR_DUPLICATE_GROUPS:
        missing_ids = set(record_ids) - set(index_for_record)
        if missing_ids:
            raise ValueError(
                f"Approved near-duplicate records are missing: {sorted(missing_ids)}"
            )
        anchor = index_for_record[record_ids[0]]
        for record_id in record_ids[1:]:
            other = index_for_record[record_id]
            edge = (min(anchor, other), max(anchor, other))
            similarity = _word_shingle_jaccard(
                data.iloc[anchor]["text_clean"], data.iloc[other]["text_clean"]
            )
            details = edges.setdefault(
                edge, {"match_types": set(), "similarity": similarity}
            )
            details["match_types"].add("approved_near_duplicate_group")
            details["similarity"] = max(details["similarity"], similarity)

    components = _connected_components(len(data), edges)
    component_for_record = {}
    groups = []
    for members in components:
        labels = sorted({int(data.iloc[index]["label"]) for index in members})
        record_ids = [str(data.iloc[index]["record_id"]) for index in members]
        group_id = _group_id(record_ids)
        for index in members:
            component_for_record[index] = group_id
        groups.append(
            {
                "group_id": group_id,
                "members": members,
                "record_ids": record_ids,
                "size": len(members),
                "labels": labels,
                "label": labels[0] if len(labels) == 1 else None,
            }
        )

    mixed_groups = [group for group in groups if group["label"] is None]
    conflict_ids = {
        str(data.iloc[index]["record_id"])
        for group in mixed_groups
        for index in group["members"]
    }
    if conflict_ids != QUARANTINED_RECORDS:
        raise ValueError(
            "Detected mixed-label groups differ from the approved quarantine: "
            f"{sorted(conflict_ids)}"
        )

    quarantined_group_ids = {group["group_id"] for group in mixed_groups}
    kept_groups = [group for group in groups if group["group_id"] not in quarantined_group_ids]
    class_totals = {
        label: sum(group["size"] for group in kept_groups if group["label"] == label)
        for label in (0, 1)
    }
    group_assignment = _assign_groups(kept_groups, class_totals)

    record_partition = {}
    group_match_types: dict[str, set[str]] = defaultdict(set)
    for (left, _right), details in edges.items():
        group_match_types[component_for_record[left]].update(details["match_types"])
    group_rows = []
    for group in groups:
        is_quarantined = group["group_id"] in quarantined_group_ids
        partition = (
            "quarantined_conflict"
            if is_quarantined
            else group_assignment[group["group_id"]]
        )
        record_partition[group["group_id"]] = partition
        old_partitions = Counter(
            str(data.iloc[index]["source_split"]) for index in group["members"]
        )
        group_rows.append(
            {
                "group_id": group["group_id"],
                "group_size": group["size"],
                "labels": "|".join(map(str, group["labels"])),
                "old_partition_counts": json.dumps(dict(old_partitions), sort_keys=True),
                "corrected_partition": partition,
                "record_ids": "|".join(sorted(group["record_ids"])),
                "grouping_basis": "|".join(
                    sorted(group_match_types[group["group_id"]])
                ),
                "quarantine_reason": (
                    "approved conflicting-label group" if is_quarantined else ""
                ),
            }
        )

    manifest_rows = []
    for index, row in data.iterrows():
        group_id = component_for_record[index]
        partition = record_partition[group_id]
        manifest_rows.append(
            {
                "record_id": row["record_id"],
                "source_split": row["source_split"],
                "source_row": int(row["source_row"]),
                "source_label": int(row["source_label"]),
                "label": int(row["label"]),
                "group_id": group_id,
                "status": "quarantined" if partition == "quarantined_conflict" else "retained",
                "corrected_partition": partition,
                "reason": (
                    "conflicting-label near-duplicate pair; quarantined by approval"
                    if partition == "quarantined_conflict"
                    else ""
                ),
            }
        )
    manifest = pd.DataFrame(manifest_rows)
    data["group_id"] = [component_for_record[index] for index in range(len(data))]
    data["corrected_partition"] = [
        record_partition[group_id] for group_id in data["group_id"]
    ]

    CORRECTED_DATA_DIR.mkdir(parents=True)
    REPORT_DIR.mkdir(parents=True)
    data[
        DATA_COLUMNS + ["source_label", "record_id", "group_id", "corrected_partition"]
    ].to_csv(CLEANED_OUTPUT_PATH, index=False, encoding="utf-8")
    for split in SPLIT_RATIOS:
        subset = data[data["corrected_partition"] == split]
        subset[DATA_COLUMNS + ["record_id", "group_id"]].to_csv(
            CORRECTED_DATA_DIR / f"{split}.csv", index=False, encoding="utf-8"
        )
    data[data["corrected_partition"] == "quarantined_conflict"][
        DATA_COLUMNS + ["record_id", "group_id"]
    ].to_csv(
        CORRECTED_DATA_DIR / "quarantined_records.csv",
        index=False,
        encoding="utf-8",
    )
    manifest.to_csv(REPORT_DIR / "record_manifest.csv", index=False, encoding="utf-8")
    pd.DataFrame(group_rows).to_csv(
        REPORT_DIR / "duplicate_groups.csv", index=False, encoding="utf-8"
    )

    pair_rows = []
    for (left, right), details in sorted(edges.items()):
        pair_rows.append(
            {
                "left_record_id": data.iloc[left]["record_id"],
                "left_source_partition": data.iloc[left]["source_split"],
                "left_source_row": int(data.iloc[left]["source_row"]),
                "left_label": int(data.iloc[left]["label"]),
                "right_record_id": data.iloc[right]["record_id"],
                "right_source_partition": data.iloc[right]["source_split"],
                "right_source_row": int(data.iloc[right]["source_row"]),
                "right_label": int(data.iloc[right]["label"]),
                "match_types": "|".join(sorted(details["match_types"])),
                "similarity": details["similarity"],
                "same_old_partition": (
                    data.iloc[left]["source_split"] == data.iloc[right]["source_split"]
                ),
                "corrected_partition": record_partition[
                    component_for_record[left]
                ],
            }
        )
    pd.DataFrame(pair_rows).to_csv(
        REPORT_DIR / "duplicate_pair_audit.csv", index=False, encoding="utf-8"
    )

    title_rows = []
    for (left, right), similarity in sorted(title_near.items()):
        title_rows.append(
            {
                "left_record_id": data.iloc[left]["record_id"],
                "left_label": int(data.iloc[left]["label"]),
                "right_record_id": data.iloc[right]["record_id"],
                "right_label": int(data.iloc[right]["label"]),
                "title_bigram_jaccard": similarity,
                "body_5gram_jaccard": _word_shingle_jaccard(
                    data.iloc[left]["text_clean"],
                    data.iloc[right]["text_clean"],
                ),
                "grouped_together": (
                    component_for_record[left] == component_for_record[right]
                ),
                "note": "title similarity is a candidate signal; grouping requires duplicate evidence",
            }
        )
    pd.DataFrame(title_rows).to_csv(
        REPORT_DIR / "title_similarity_candidates.csv",
        index=False,
        encoding="utf-8",
    )

    source_unchanged = all(
        _file_sha256(ROOT / relative_path) == digest
        for relative_path, digest in source_hashes.items()
    )
    if not source_unchanged:
        raise RuntimeError("An original split changed during preparation.")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "source_label_mapping": {"0": "Real", "1": "Fake"},
        "label_mapping": {"0": "Fake", "1": "Real"},
        "source_row_count": len(data),
        "retained_count": int((manifest["status"] == "retained").sum()),
        "quarantined_count": int((manifest["status"] == "quarantined").sum()),
        "quarantined_record_ids": sorted(QUARANTINED_RECORDS),
        "similarity": {
            "near_body_method": "5-word-shingle Jaccard on HashingVectorizer features",
            "near_title_method": "2-word-shingle Jaccard candidate report only",
            "jaccard_threshold": NEAR_DUPLICATE_JACCARD,
            "body_minimum_words": 20,
            "title_minimum_words": 4,
            "lsh_permutations": 64,
            "lsh_bands": 16,
            "lsh_rows_per_band": 4,
        },
        "source_file_sha256": source_hashes,
        "source_files_unchanged": source_unchanged,
        "group_count": len(groups),
        "multi_record_group_count": sum(group["size"] > 1 for group in groups),
        "edge_count": len(edges),
        "body_near_edge_count": len(body_near),
        "title_near_candidate_count": len(title_near),
        "validation": "pending corrected-split verification",
    }
    summary["validation"] = _verify_corrected_splits(source_hashes)
    (REPORT_DIR / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def _verify_corrected_splits(source_hashes: dict[str, str] | None = None) -> dict[str, Any]:
    if not CORRECTED_DATA_DIR.is_dir():
        raise FileNotFoundError(
            f"Corrected partitions not found: {CORRECTED_DATA_DIR}. Run prepare first."
        )
    frames = []
    counts = {}
    for split in SPLIT_RATIOS:
        frame = pd.read_csv(
            CORRECTED_DATA_DIR / f"{split}.csv", keep_default_na=False
        )
        frame["split"] = split
        frame["row"] = np.arange(1, len(frame) + 1)
        counts[split] = {
            "records": len(frame),
            "labels": {
                str(int(label)): int(count)
                for label, count in frame["label"].value_counts().sort_index().items()
            },
        }
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if len(data) != 38825:
        raise ValueError(f"Expected 38,825 retained rows; got {len(data)}.")
    if set(data["label"].astype(int).unique()) != {0, 1}:
        raise ValueError("Corrected partitions must contain labels 0=Fake and 1=Real.")

    exact_overlap = {}
    for field in ("title_clean", "text_clean", "combined_clean"):
        seen: dict[str, set[str]] = defaultdict(set)
        for _, row in data.iterrows():
            value = str(row[field])
            if not value.strip():
                continue
            seen[hashlib.sha256(value.encode("utf-8")).hexdigest()].add(row["split"])
        exact_overlap[field] = sum(len(partitions) > 1 for partitions in seen.values())

    body_near = _near_edges(
        data, "text_clean", ngram_size=5, minimum_tokens=20, seed=47
    )
    body_near_cross = sum(
        data.iloc[left]["split"] != data.iloc[right]["split"]
        for left, right in body_near
    )
    mixed_label_groups = 0
    manifest_path = REPORT_DIR / "record_manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path, keep_default_na=False)
        retained = manifest[manifest["status"] == "retained"]
        mixed_label_groups = int(
            (retained.groupby("group_id")["label"].nunique() > 1).sum()
        )
    title_near = _near_edges(
        data, "title_clean", ngram_size=2, minimum_tokens=4, seed=44
    )
    title_near_cross = sum(
        data.iloc[left]["split"] != data.iloc[right]["split"]
        for left, right in title_near
    )
    cross_partition_group_count = int(
        (data.groupby("group_id")["split"].nunique() > 1).sum()
    )
    if (
        any(exact_overlap.values())
        or body_near_cross
        or mixed_label_groups
        or cross_partition_group_count
    ):
        raise ValueError(
            "Corrected split verification failed: "
            f"exact_overlap={exact_overlap}, body_near_cross={body_near_cross}, "
            f"mixed_label_groups={mixed_label_groups}, "
            f"cross_partition_group_count={cross_partition_group_count}"
        )

    quarantine_path = CORRECTED_DATA_DIR / "quarantined_records.csv"
    quarantine = pd.read_csv(quarantine_path, keep_default_na=False)
    quarantined_ids = {
        f"{row.source_split}:{int(row.source_row):06d}"
        for row in pd.read_csv(REPORT_DIR / "record_manifest.csv").itertuples()
        if row.status == "quarantined"
    }
    if quarantined_ids != QUARANTINED_RECORDS or len(quarantine) != 2:
        raise ValueError("Quarantine verification did not match approved record IDs.")
    if set(quarantine["label"].astype(int)) != {0, 1}:
        raise ValueError("The approved conflicting-label records must remain quarantined.")

    unchanged = True
    if source_hashes is not None:
        unchanged = all(
            _file_sha256(ROOT / path) == digest
            for path, digest in source_hashes.items()
        )
    result = {
        "label_mapping": {"0": "Fake", "1": "Real"},
        "corrected_record_count": len(data),
        "quarantined_record_count": len(quarantine),
        "partition_counts": counts,
        "exact_cross_partition_groups": exact_overlap,
        "near_body_cross_partition_pairs_at_0.80": int(body_near_cross),
        "near_title_candidate_cross_partition_pairs_at_0.80": int(title_near_cross),
        "mixed_label_retained_groups": mixed_label_groups,
        "cross_partition_duplicate_groups": cross_partition_group_count,
        "original_source_splits_unchanged": unchanged,
        "status": "PASS" if unchanged else "WARNING",
    }
    (REPORT_DIR / "split_verification.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def _build_pipeline(classifier: Any) -> Pipeline:
    vectorizer = TfidfVectorizer(
        preprocessor=clean_news_text,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=50000,
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
    )
    return Pipeline([("tfidf", vectorizer), ("clf", classifier)])


def _evaluate(
    pipeline: Pipeline,
    features: pd.Series,
    labels: pd.Series,
    model_name: str,
    output_dir: Path,
    record_ids: pd.Series | None = None,
) -> dict[str, Any]:
    predictions = pipeline.predict(features)
    classes = pipeline.named_steps["clf"].classes_.tolist()
    fake_column = classes.index(0)
    probabilities = pipeline.predict_proba(features)[:, fake_column]
    fake_truth = (labels.to_numpy() == 0).astype(int)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1]).tolist()
    report = classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=["Fake", "Real"],
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "model_name": model_name,
        "accuracy": float(accuracy_score(labels, predictions)),
        "roc_auc_fake_positive": float(roc_auc_score(fake_truth, probabilities)),
        "precision_macro": float(
            precision_score(labels, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(labels, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "confusion_matrix_labels": ["Fake", "Real"],
        "confusion_matrix": matrix,
        "classification_report": report,
        "support": int(len(labels)),
    }
    (output_dir / f"{model_name}_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    if record_ids is not None:
        pd.DataFrame(
            {
                "record_id": record_ids.reset_index(drop=True),
                "y_true": labels.reset_index(drop=True),
                "y_pred": predictions,
                "prob_fake": probabilities,
                "prob_real": 1.0 - probabilities,
            }
        ).to_csv(
            output_dir / f"{model_name}_predictions.csv",
            index=False,
            encoding="utf-8",
        )
    fig, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["Fake", "Real"])
    axis.set_yticks([0, 1], labels=["Fake", "Real"])
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("True Label")
    axis.set_title(f"Confusion Matrix: {model_name}")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{matrix[row][column]:,}", ha="center", va="center")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_dir / f"{model_name}_confusion_matrix.png", dpi=180)
    plt.close(fig)
    return metrics


def _train() -> None:
    verification = _verify_corrected_splits()
    if verification["status"] != "PASS":
        raise RuntimeError("Corrected data failed pre-training verification.")
    if MODEL_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing model output: {MODEL_DIR}")
    MODEL_DIR.mkdir(parents=True)

    frames = {
        split: pd.read_csv(CORRECTED_DATA_DIR / f"{split}.csv", keep_default_na=False)
        for split in SPLIT_RATIOS
    }
    x_train, y_train = frames["train"]["combined_clean"], frames["train"]["label"].astype(int)
    x_val, y_val = frames["validation"]["combined_clean"], frames["validation"]["label"].astype(int)
    x_test, y_test = frames["test"]["combined_clean"], frames["test"]["label"].astype(int)
    candidates = {
        "logistic_regression": LogisticRegression(
            C=4.0, max_iter=1000, random_state=RANDOM_STATE
        ),
        "multinomial_nb": MultinomialNB(alpha=0.1),
        "linear_svm": CalibratedClassifierCV(
            LinearSVC(C=1.0, random_state=RANDOM_STATE, max_iter=2000), cv=3
        ),
    }

    validation_results = {}
    for name, classifier in candidates.items():
        pipeline = _build_pipeline(classifier)
        pipeline.fit(x_train, y_train)
        joblib.dump(pipeline, MODEL_DIR / f"{name}.joblib")
        validation_results[name] = _evaluate(
            pipeline, x_val, y_val, f"{name}_validation", REPORT_DIR
        )

    best_name = max(
        validation_results, key=lambda name: validation_results[name]["f1_macro"]
    )
    best_pipeline = joblib.load(MODEL_DIR / f"{best_name}.joblib")
    joblib.dump(best_pipeline, MODEL_DIR / "best_model.joblib")

    # This is the only corrected held-out-test evaluation in this script.
    final_test = _evaluate(
        best_pipeline,
        x_test,
        y_test,
        "final_test_best_model",
        REPORT_DIR,
        frames["test"]["record_id"],
    )
    comparison = {
        "best_model": best_name,
        "feature_column_used": "combined_clean",
        "selection_metric": "Validation Macro F1-Score",
        "validation_results": validation_results,
        "final_test_results": final_test,
        "corrected_data_dir": str(CORRECTED_DATA_DIR.relative_to(ROOT)),
        "random_state": RANDOM_STATE,
        "label_mapping": {"0": "Fake", "1": "Real"},
    }
    (REPORT_DIR / "model_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    model_config = {
        "best_model_name": best_name,
        "artifact_directory": "models/corrected_v5",
        "feature_column": "combined_clean",
        "target_mapping": {"0": "Fake", "1": "Real"},
        "random_state": RANDOM_STATE,
        "training_data": str(CORRECTED_DATA_DIR.relative_to(ROOT)),
        "vectorizer": {
            "type": "TfidfVectorizer",
            "ngram_range": [1, 2],
            "max_features": 50000,
            "min_df": 3,
            "max_df": 0.95,
            "sublinear_tf": True,
            "fit_partition": "train",
        },
        "classifier_type": str(type(best_pipeline.named_steps["clf"])),
        "validation_macro_f1": validation_results[best_name]["f1_macro"],
        "test_metrics_file": "reports/corrected_v5/final_test_best_model_metrics.json",
    }
    (MODEL_DIR / "model_config.json").write_text(
        json.dumps(model_config, indent=2), encoding="utf-8"
    )
    active_config_path = ROOT / "models" / "model_config.json"
    historical_config_path = ROOT / "models" / "historical_v1" / "model_config.json"
    if active_config_path.exists() and not historical_config_path.exists():
        historical_config_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(active_config_path, historical_config_path)
    active_config_path.write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    summary = {
        "best_model": best_name,
        "label_mapping": {"0": "Fake", "1": "Real"},
        "train": len(frames["train"]),
        "validation": len(frames["validation"]),
        "test": len(frames["test"]),
        "validation_results": validation_results,
        "final_test_results": final_test,
        "test_evaluated_once_by_this_run": True,
    }
    (REPORT_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    report_lines = [
        "# Corrected Phase 3 Training and Evaluation",
        "",
        f"**Selected model:** `{best_name}`",
        "**Selection criterion:** validation macro F1",
        "**Label mapping:** Fake = 0, Real = 1",
        "**Test set:** corrected group-held-out partition; evaluated once by this run",
        "",
        "## Corrected partition sizes",
        "",
        f"- Train: {len(frames['train']):,}",
        f"- Validation: {len(frames['validation']):,}",
        f"- Test: {len(frames['test']):,}",
        "",
        "## Validation model comparison",
        "",
        "| Model | Accuracy | Macro F1 | Macro Precision | Macro Recall | ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in validation_results.items():
        report_lines.append(
            f"| {name} | {result['accuracy']:.4f} | {result['f1_macro']:.4f} | "
            f"{result['precision_macro']:.4f} | {result['recall_macro']:.4f} | "
            f"{result['roc_auc_fake_positive']:.4f} |"
        )
    report_lines.extend(
        [
            "",
            "## Corrected held-out test results",
            "",
            f"- Accuracy: {final_test['accuracy']:.4f}",
            f"- Macro F1: {final_test['f1_macro']:.4f}",
            f"- Macro precision: {final_test['precision_macro']:.4f}",
            f"- Macro recall: {final_test['recall_macro']:.4f}",
            f"- ROC-AUC (Fake positive): {final_test['roc_auc_fake_positive']:.4f}",
            f"- Confusion matrix (Fake, Real): `{final_test['confusion_matrix']}`",
            "",
            "Per-class precision, recall, F1, and support are in "
            "`final_test_best_model_metrics.json`.",
        ]
    )
    (REPORT_DIR / "training_summary.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "verify"))
    args = parser.parse_args()
    if args.command == "prepare":
        _prepare()
    elif args.command == "verify":
        print(json.dumps(_verify_corrected_splits(), indent=2))
    else:
        _train()


if __name__ == "__main__":
    main()
