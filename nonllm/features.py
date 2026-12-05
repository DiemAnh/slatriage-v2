"""Feature builders for Non-LLM alert triage (keep/drop).

Groups:
  G1 — detector one-hot
  G2 — G1 + confidence + impact + family + n_lines
  G3 — G2 + file-level aggregate stats (trên mọi alert của file)
  G4 — G2 + light lexical features từ snippet/description
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

import numpy as np

IMPACT_ORD = {"Informational": 0, "Low": 1, "Medium": 2, "High": 3}
CONF_ORD = {"Low": 0, "Medium": 1, "High": 2}
FAMILIES = ("R", "A", "C")

_SNIPPET_PATTERNS = [
    ("call_value", re.compile(r"\.call\.value\s*\(|\.call\s*\{[^}]*value", re.I)),
    ("send", re.compile(r"\.send\s*\(", re.I)),
    ("transfer", re.compile(r"\.transfer\s*\(", re.I)),
    ("delegatecall", re.compile(r"delegatecall", re.I)),
    ("tx_origin", re.compile(r"tx\.origin", re.I)),
    ("selfdestruct", re.compile(r"selfdestruct|suicide", re.I)),
    ("require", re.compile(r"\brequire\s*\(", re.I)),
    ("assert_", re.compile(r"\bassert\s*\(", re.I)),
    ("onlyowner", re.compile(r"onlyOwner|onlyowner|msg\.sender\s*==\s*owner", re.I)),
    ("msg_sender", re.compile(r"msg\.sender", re.I)),
    ("external_call", re.compile(r"\.call\s*\(|\.call\s*\{", re.I)),
]


def _impact(row: dict[str, Any]) -> int:
    return IMPACT_ORD.get(str(row.get("impact") or ""), -1)


def _conf(row: dict[str, Any]) -> int:
    return CONF_ORD.get(str(row.get("confidence") or ""), -1)


def snippet_feats(row: dict[str, Any]) -> np.ndarray:
    text = f"{row.get('snippet') or ''}\n{row.get('description') or ''}"
    vals = [float(len(re.findall(pat, text))) for _, pat in _SNIPPET_PATTERNS]
    vals.append(float(len(text)))
    vals.append(float(text.count("\n")))
    return np.array(vals, dtype=np.float64)


def snippet_feat_names() -> list[str]:
    return [f"snip_{n}" for n, _ in _SNIPPET_PATTERNS] + ["snip_chars", "snip_lines"]


def file_aggregates(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per-source stats on ALL alerts of that file (incl. unknown)."""
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get("source") or "")].append(r)
    out: dict[str, dict[str, float]] = {}
    for src, items in by_src.items():
        dets = [str(x.get("detector") or "") for x in items]
        impacts = [_impact(x) for x in items]
        confs = [_conf(x) for x in items]
        fams = Counter(str(x.get("family") or "") for x in items)
        out[src] = {
            "n_alerts": float(len(items)),
            "n_detectors": float(len(set(dets))),
            "mean_impact": float(np.mean(impacts)) if impacts else -1.0,
            "mean_conf": float(np.mean(confs)) if confs else -1.0,
            "n_high_impact": float(sum(1 for v in impacts if v >= 3)),
            "n_high_conf": float(sum(1 for v in confs if v >= 2)),
            "n_R": float(fams.get("R", 0)),
            "n_A": float(fams.get("A", 0)),
            "n_C": float(fams.get("C", 0)),
            "mean_n_lines": float(np.mean([len(x.get("lines") or []) for x in items])),
        }
    return out


class FeatureBuilder:
    def __init__(self, group: str = "G2"):
        if group not in ("G1", "G2", "G3", "G4"):
            raise ValueError(f"unknown feature group: {group}")
        self.group = group
        self.detectors_: list[str] = []
        self.agg_keys_: list[str] = []
        self._fitted = False

    def fit(self, rows: list[dict[str, Any]]) -> "FeatureBuilder":
        self.detectors_ = sorted({str(r.get("detector") or "") for r in rows if r.get("detector")})
        sample_agg = file_aggregates(rows)
        self.agg_keys_ = sorted(next(iter(sample_agg.values())).keys()) if sample_agg else []
        self._fitted = True
        return self

    def transform(
        self,
        rows: list[dict[str, Any]],
        all_rows_for_agg: list[dict[str, Any]] | None = None,
    ) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("call fit() first")
        det_index = {d: i for i, d in enumerate(self.detectors_)}
        n_det = len(self.detectors_)
        aggs = file_aggregates(all_rows_for_agg if all_rows_for_agg is not None else rows)

        vecs: list[np.ndarray] = []
        for r in rows:
            parts: list[np.ndarray] = []
            onehot = np.zeros(n_det, dtype=np.float64)
            d = str(r.get("detector") or "")
            if d in det_index:
                onehot[det_index[d]] = 1.0
            parts.append(onehot)

            if self.group in ("G2", "G3", "G4"):
                fam = str(r.get("family") or "")
                fam_oh = np.array([1.0 if fam == f else 0.0 for f in FAMILIES], dtype=np.float64)
                meta = np.array(
                    [float(_impact(r)), float(_conf(r)), float(len(r.get("lines") or []))],
                    dtype=np.float64,
                )
                parts.extend([fam_oh, meta])

            if self.group == "G3":
                src = str(r.get("source") or "")
                a = aggs.get(src, {})
                parts.append(np.array([float(a.get(k, -1.0)) for k in self.agg_keys_], dtype=np.float64))

            if self.group == "G4":
                parts.append(snippet_feats(r))

            vecs.append(np.concatenate(parts))
        return np.vstack(vecs) if vecs else np.zeros((0, 1), dtype=np.float64)

    def fit_transform(
        self,
        rows: list[dict[str, Any]],
        all_rows_for_agg: list[dict[str, Any]] | None = None,
    ) -> np.ndarray:
        self.fit(rows)
        return self.transform(rows, all_rows_for_agg=all_rows_for_agg)

    def feature_names(self) -> list[str]:
        names = [f"det={d}" for d in self.detectors_]
        if self.group in ("G2", "G3", "G4"):
            names += [f"fam={f}" for f in FAMILIES]
            names += ["impact_ord", "conf_ord", "n_lines"]
        if self.group == "G3":
            names += [f"agg_{k}" for k in self.agg_keys_]
        if self.group == "G4":
            names += snippet_feat_names()
        return names
