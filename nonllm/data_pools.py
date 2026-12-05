"""Các tập input khớp protocol SlaTriage.

Curated (`labels_v1.jsonl`): bài thi chính — F1 chỉ trên hold-out 34 file.
SolidiFI (`labels_solidifi.jsonl`): tập phụ giống SFT LoRA — không vào F1 chính.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from slatriage.io_utils import read_jsonl
from slatriage.split import read_holdout

SLATRIAGE = Path(__file__).resolve().parent.parent / "slatriage"
DEFAULT_CURATED = SLATRIAGE / "data" / "labels" / "labels_v1.jsonl"
DEFAULT_SOLIDIFI = SLATRIAGE / "data" / "labels" / "labels_solidifi.jsonl"
DEFAULT_HOLDOUT = SLATRIAGE / "data" / "labels" / "holdout_sources.json"


def labeled_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("label") in ("keep", "drop")]


def tag_origin(rows: list[dict[str, Any]], origin: str) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        x = dict(r)
        x["_origin"] = origin
        out.append(x)
    return out


def load_pools(
    *,
    curated_path: Path = DEFAULT_CURATED,
    solidifi_path: Path = DEFAULT_SOLIDIFI,
    holdout_path: Path = DEFAULT_HOLDOUT,
) -> dict[str, Any]:
    curated_all = tag_origin(read_jsonl(curated_path), "curated")
    solidifi_all = tag_origin(read_jsonl(solidifi_path), "solidifi")
    held = set(read_holdout(holdout_path))

    curated_kd = labeled_only(curated_all)
    solidifi_kd = labeled_only(solidifi_all)

    curated_train = [r for r in curated_kd if str(r.get("source") or "") not in held]
    curated_holdout = [r for r in curated_kd if str(r.get("source") or "") in held]

    # Train pools (giống cách LoRA dùng dữ liệu)
    pools = {
        "curated": curated_train,
        "solidifi": solidifi_kd,
        "mixed": curated_train + solidifi_kd,  # Curated ngoài HO + SolidiFI phụ
    }

    eval_sets = {
        "curated_holdout": curated_holdout,  # F1 CHÍNH
        "curated_full": curated_kd,  # tham khảo (có file đã học nếu train có curated)
        "curated_train": curated_train,  # in-sample sanity
        "solidifi_all": solidifi_kd,  # chuyển giao — không phải F1 chính
    }

    meta = {
        "n_curated_all": len(curated_all),
        "n_curated_kd": len(curated_kd),
        "n_curated_train": len(curated_train),
        "n_curated_holdout": len(curated_holdout),
        "n_solidifi_kd": len(solidifi_kd),
        "n_holdout_files": len(held),
        "holdout_sources": sorted(held),
        "train_pool_sizes": {k: len(v) for k, v in pools.items()},
        "paths": {
            "curated": str(curated_path),
            "solidifi": str(solidifi_path),
            "holdout": str(holdout_path),
        },
    }
    return {
        "curated_all": curated_all,
        "solidifi_all": solidifi_all,
        "held": held,
        "pools": pools,
        "eval_sets": eval_sets,
        "meta": meta,
    }


def describe_pool(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from collections import Counter

    return {
        "n": len(rows),
        "label": dict(Counter(r.get("label") for r in rows)),
        "family": dict(Counter(r.get("family") for r in rows)),
        "detectors": len({r.get("detector") for r in rows}),
        "sources": len({r.get("source") for r in rows}),
        "origin": dict(Counter(r.get("_origin") for r in rows)),
    }


def write_meta(path: Path, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
