"""Hướng 1 — Non-LLM baseline: LR / HistGradientBoosting trên metadata Slither.

Protocol (khớp SlaTriage):
  - Gold: slatriage/data/labels/labels_v1.jsonl (chỉ keep/drop)
  - Hold-out: 34 file trong holdout_sources.json — CẤM dùng để học
  - F1 chính = hold-out; full-set chỉ tham khảo
  - Missing pred = drop (score_aligned)
  - Không bịa số: mọi F1 ghi từ lần chạy này

Feature groups:
  G1 detector-only | G2 detector+confidence+impact+family | G3 + aggregate file stats

Usage:
  python run_nonllm.py
  python run_nonllm.py --groups G1 G2 G3 --models lr hgb
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Windows consoles often use cp1252 — force UTF-8 for prints/paths with Vietnamese.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
SLATRIAGE = ROOT.parent / "slatriage"
sys.path.insert(0, str(SLATRIAGE / "src"))

from slatriage.io_utils import read_jsonl, write_jsonl  # noqa: E402
from slatriage.metrics import filter_by_sources, score_aligned  # noqa: E402
from slatriage.split import read_holdout  # noqa: E402

from features import FeatureBuilder  # noqa: E402

DEFAULT_GOLD = SLATRIAGE / "data" / "labels" / "labels_v1.jsonl"
DEFAULT_HOLDOUT = SLATRIAGE / "data" / "labels" / "holdout_sources.json"
OUT_DIR = ROOT / "reports"


def labeled_only(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r.get("label") in ("keep", "drop")]


def y_of(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.array([1 if r["label"] == "keep" else 0 for r in rows], dtype=np.int64)


def make_model(name: str, seed: int = 0):
    if name == "lr":
        # sparse-ish one-hots; scale continuous-ish cols via StandardScaler on dense matrix
        return Pipeline(
            [
                ("scaler", StandardScaler(with_mean=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=seed,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.08,
            max_iter=200,
            random_state=seed,
            class_weight="balanced",
        )
    raise ValueError(name)


def fp_red(score: dict[str, Any]) -> float:
    tn = int(score.get("tn") or 0)
    fp = int(score.get("fp") or 0)
    return tn / (tn + fp) if (tn + fp) else 0.0


def pack_score(tag: str, s: dict[str, Any]) -> dict[str, Any]:
    return {
        "split": tag,
        "n": s.get("n_scored", s.get("n")),
        "precision": round(float(s.get("precision") or 0), 4),
        "recall": round(float(s.get("recall") or 0), 4),
        "f1": round(float(s.get("f1") or 0), 4),
        "f1_ci": s.get("f1_ci"),
        "fp_red": round(fp_red(s), 4),
        "tp": s.get("tp"),
        "fp": s.get("fp"),
        "fn": s.get("fn"),
        "tn": s.get("tn"),
        "n_missing": s.get("n_missing"),
        "by_family": {
            fam: {
                "n": sub.get("n_scored", sub.get("n")),
                "precision": round(float(sub.get("precision") or 0), 4),
                "recall": round(float(sub.get("recall") or 0), 4),
                "f1": round(float(sub.get("f1") or 0), 4),
                "tp": sub.get("tp"),
                "fp": sub.get("fp"),
                "fn": sub.get("fn"),
                "tn": sub.get("tn"),
            }
            for fam, sub in (s.get("by_family") or {}).items()
            if isinstance(sub, dict) and "f1" in sub
        },
    }


def train_one(
    *,
    group: str,
    model_name: str,
    gold_all: list[dict[str, Any]],
    held: set[str] | list[str],
    seed: int,
) -> dict[str, Any]:
    held_set = set(held)
    gold_kd = labeled_only(gold_all)
    train_rows = [r for r in gold_kd if str(r.get("source") or "") not in held_set]
    if not train_rows:
        raise RuntimeError("empty train set — check holdout overlap")

    fb = FeatureBuilder(group)
    # Fit vocabulary on train only (no hold-out leakage into detector one-hot)
    X_train = fb.fit_transform(train_rows, all_rows_for_agg=gold_all)
    y_train = y_of(train_rows)

    clf = make_model(model_name, seed=seed)
    clf.fit(X_train, y_train)

    # Predict every keep/drop alert (incl. hold-out)
    X_all = fb.transform(gold_kd, all_rows_for_agg=gold_all)
    pred_bin = clf.predict(X_all)

    preds: list[dict[str, Any]] = []
    for r, p in zip(gold_kd, pred_bin):
        preds.append(
            {
                "alert_id": r.get("alert_id"),
                "source": r.get("source"),
                "family": r.get("family"),
                "decision": "keep" if int(p) == 1 else "drop",
                "reason": f"nonllm_{model_name}_{group}",
                "line": (r.get("lines") or [None])[0],
            }
        )

    gold_ho = filter_by_sources(gold_kd, held_set)
    pred_ho = filter_by_sources(preds, held_set)
    s_ho = score_aligned(gold_ho, pred_ho)
    s_full = score_aligned(gold_kd, preds)

    run_id = f"{model_name}_{group}"
    pred_path = OUT_DIR / f"pred_{run_id}.jsonl"
    model_path = OUT_DIR / f"model_{run_id}.joblib"
    write_jsonl(pred_path, preds)
    joblib.dump({"model": clf, "features": fb, "group": group, "model_name": model_name}, model_path)

    report = {
        "run_id": run_id,
        "model": model_name,
        "feature_group": group,
        "seed": seed,
        "n_train": len(train_rows),
        "n_pred": len(preds),
        "n_features": int(X_train.shape[1]),
        "feature_names": fb.feature_names(),
        "holdout": pack_score("holdout", s_ho),
        "full": pack_score("full", s_full),
        "pred_path": str(pred_path),
        "model_path": str(model_path),
    }
    (OUT_DIR / f"report_{run_id}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def print_report(rep: dict[str, Any]) -> None:
    ho, full = rep["holdout"], rep["full"]
    print(
        f"{rep['run_id']:12s}  holdout F1={ho['f1']:.4f} P={ho['precision']:.4f} R={ho['recall']:.4f} "
        f"FP_Red={ho['fp_red']:.4f}  TP/FP/FN={ho['tp']}/{ho['fp']}/{ho['fn']}  CI={ho['f1_ci']}"
    )
    print(
        f"{'':12s}  full    F1={full['f1']:.4f} P={full['precision']:.4f} R={full['recall']:.4f} "
        f"FP_Red={full['fp_red']:.4f}  TP/FP/FN={full['tp']}/{full['fp']}/{full['fn']}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-LLM LR/HGB alert triage")
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    ap.add_argument("--holdout", type=Path, default=DEFAULT_HOLDOUT)
    ap.add_argument("--groups", nargs="+", default=["G1", "G2", "G3"], choices=["G1", "G2", "G3"])
    ap.add_argument("--models", nargs="+", default=["lr", "hgb"], choices=["lr", "hgb"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gold_all = read_jsonl(args.gold)
    held = read_holdout(args.holdout)
    print(f"gold={args.gold}  n={len(gold_all)}  keep/drop={len(labeled_only(gold_all))}  holdout_files={len(held)}")

    summary: list[dict[str, Any]] = []
    for group in args.groups:
        for model in args.models:
            rep = train_one(group=group, model_name=model, gold_all=gold_all, held=held, seed=args.seed)
            print_report(rep)
            summary.append(
                {
                    "run_id": rep["run_id"],
                    "model": rep["model"],
                    "feature_group": rep["feature_group"],
                    "n_features": rep["n_features"],
                    "n_train": rep["n_train"],
                    "holdout_f1": rep["holdout"]["f1"],
                    "holdout_p": rep["holdout"]["precision"],
                    "holdout_r": rep["holdout"]["recall"],
                    "holdout_fp_red": rep["holdout"]["fp_red"],
                    "holdout_tp_fp_fn": f"{rep['holdout']['tp']}/{rep['holdout']['fp']}/{rep['holdout']['fn']}",
                    "holdout_f1_ci": rep["holdout"]["f1_ci"],
                    "full_f1": rep["full"]["f1"],
                    "full_fp_red": rep["full"]["fp_red"],
                    "by_family_holdout": rep["holdout"]["by_family"],
                }
            )

    summary.sort(key=lambda x: (-float(x["holdout_f1"]), x["run_id"]))
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown table for deck / báo cáo
    lines = [
        "# Non-LLM — kết quả đo thật",
        "",
        f"Gold: `{args.gold}` · Hold-out: `{args.holdout}` (seed=0, 34 file) · seed model={args.seed}",
        "",
        "Train **chỉ** trên keep/drop ngoài 34 file hold-out. F1 chính = hold-out.",
        "",
        "| Run | Features | Hold-out F1 | P | R | FP_Red | TP/FP/FN | F1 CI | Full F1 |",
        "|-----|----------|-------------|---|---|--------|----------|-------|---------|",
    ]
    for s in summary:
        lines.append(
            f"| {s['run_id']} | {s['feature_group']} (n_feat={s['n_features']}) | "
            f"**{s['holdout_f1']:.3f}** | {s['holdout_p']:.3f} | {s['holdout_r']:.3f} | "
            f"{s['holdout_fp_red']:.3f} | {s['holdout_tp_fp_fn']} | {s['holdout_f1_ci']} | {s['full_f1']:.3f} |"
        )
    lines += [
        "",
        "## Theo họ (hold-out) — run tốt nhất",
        "",
    ]
    best = summary[0]
    lines.append(f"Best: **{best['run_id']}** (hold-out F1={best['holdout_f1']:.3f})")
    lines.append("")
    lines.append("| Family | P | R | F1 | TP/FP/FN | n |")
    lines.append("|--------|---|---|----|----------|---|")
    for fam in ("R", "A", "C"):
        sub = (best.get("by_family_holdout") or {}).get(fam) or {}
        lines.append(
            f"| {fam} | {sub.get('precision', 0):.3f} | {sub.get('recall', 0):.3f} | "
            f"{sub.get('f1', 0):.3f} | {sub.get('tp')}/{sub.get('fp')}/{sub.get('fn')} | {sub.get('n')} |"
        )
    lines += [
        "",
        "## Ghi chú",
        "",
        "- G1 = detector one-hot; G2 = + impact/confidence/family/n_lines; G3 = + aggregate theo file.",
        "- `lr` = LogisticRegression (balanced); `hgb` = HistGradientBoosting (balanced).",
        "- Không nhận SOTA / zero miss. Hold-out chỉ 108 alert → đọc kèm CI.",
        "",
    ]
    md_path = OUT_DIR / "RESULTS.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {summary_path}")
    print(f"Wrote {md_path}")
    print(f"Best hold-out: {best['run_id']} F1={best['holdout_f1']:.4f}")


if __name__ == "__main__":
    main()
