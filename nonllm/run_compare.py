"""So sánh Non-LLM theo các tập input đang dùng trong SlaTriage.

Train pools (khớp LoRA):
  curated  — Curated keep/drop ngoài 34 file hold-out
  solidifi — chỉ SolidiFI (tập phụ)
  mixed    — curated train + SolidiFI (giống SFT gộp)

Eval:
  curated_holdout — F1 CHÍNH
  curated_full    — tham khảo
  curated_train   — in-sample
  solidifi_all    — chuyển giao (không phải F1 chính)

Feature: G1..G4 · Model: lr / hgb

  python run_compare.py
  python run_compare.py --pools curated mixed --groups G1 G2 G3 G4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
SLATRIAGE = ROOT.parent / "slatriage"
sys.path.insert(0, str(SLATRIAGE / "src"))

from slatriage.io_utils import write_jsonl  # noqa: E402
from slatriage.metrics import binary_prf, bootstrap_f1_ci, score_aligned  # noqa: E402

from data_pools import describe_pool, load_pools, write_meta  # noqa: E402
from features import FeatureBuilder  # noqa: E402

OUT = ROOT / "reports"
FIG = OUT / "figures"

# Mốc tham chiếu (đã đo trước — không phải Non-LLM)
REF_HOLDOUT = {
    "Slither raw (A)": 0.490,
    "Qwen single (B)": 0.515,
    "Few-shot FB": 0.765,
    "Config D": 0.757,
    "Claude Haiku": 0.778,
    "Gemini+FP hints": 0.783,
    "Config E": 0.861,
}


def y_of(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.array([1 if r["label"] == "keep" else 0 for r in rows], dtype=np.int64)


def make_model(name: str, seed: int = 0):
    if name == "lr":
        return Pipeline(
            [
                ("scaler", StandardScaler(with_mean=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=4000,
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
            max_iter=250,
            random_state=seed,
            class_weight="balanced",
        )
    raise ValueError(name)


def fp_red(s: dict[str, Any]) -> float:
    tn, fp = int(s.get("tn") or 0), int(s.get("fp") or 0)
    return tn / (tn + fp) if (tn + fp) else 0.0


def pack(tag: str, s: dict[str, Any]) -> dict[str, Any]:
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


def score_fast(gold_rows: list[dict[str, Any]], pred_rows: list[dict[str, Any]], *, with_ci: bool) -> dict[str, Any]:
    """Giống score_aligned nhưng tắt bootstrap trên tập lớn (SolidiFI 7k × 1000 boot rất chậm)."""
    if with_ci and len(gold_rows) <= 400:
        return score_aligned(gold_rows, pred_rows)

    pred_by = {(str(p.get("source") or ""), str(p.get("alert_id") or "")): p for p in pred_rows}
    pairs = []
    for g in gold_rows:
        if g.get("label") not in ("keep", "drop"):
            continue
        p = pred_by.get((str(g.get("source") or ""), str(g.get("alert_id") or "")))
        pairs.append((g, p))

    def _dec(p: dict[str, Any] | None) -> str:
        if p is None:
            return "drop"
        return p.get("decision") or p.get("label") or "drop"

    def _one(items: list[tuple[dict[str, Any], dict[str, Any] | None]]) -> dict[str, Any]:
        if not items:
            return {"error": "no overlap", "n": 0}
        yt = [g["label"] for g, _ in items]
        yp = [_dec(p) for _, p in items]
        out = binary_prf(yt, yp)
        out["f1_ci"] = bootstrap_f1_ci(yt, yp) if with_ci and len(items) <= 400 else None
        out["n_missing"] = sum(1 for _, p in items if p is None)
        out["n_scored"] = len(items)
        return out

    out = _one(pairs)
    by_fam: dict[str, Any] = {}
    for fam in ("R", "A", "C"):
        sub = [(g, p) for g, p in pairs if g.get("family") == fam]
        by_fam[fam] = _one(sub)
    out["by_family"] = by_fam
    return out


def agg_universe(data: dict[str, Any], train_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Universe để tính aggregate theo file: curated_all + (solidifi nếu train có solidifi)."""
    origins = {r.get("_origin") for r in train_rows}
    rows = list(data["curated_all"])
    if "solidifi" in origins:
        rows = rows + list(data["solidifi_all"])
    return rows


def lr_top_weights(clf, names: list[str], k: int = 12) -> list[dict[str, Any]]:
    pipe = clf
    model = pipe.named_steps["clf"] if hasattr(pipe, "named_steps") else pipe
    if not hasattr(model, "coef_"):
        return []
    coef = model.coef_.ravel()
    # StandardScaler changes scale — still useful as ranking within run
    order = np.argsort(np.abs(coef))[::-1][:k]
    return [{"feature": names[i] if i < len(names) else str(i), "coef": round(float(coef[i]), 4)} for i in order]


def train_eval_one(
    *,
    pool_name: str,
    group: str,
    model_name: str,
    data: dict[str, Any],
    seed: int,
    save_artifacts: bool,
) -> dict[str, Any]:
    train_rows = data["pools"][pool_name]
    if not train_rows:
        raise RuntimeError(f"empty pool {pool_name}")

    fb = FeatureBuilder(group)
    uni = agg_universe(data, train_rows)
    X_train = fb.fit_transform(train_rows, all_rows_for_agg=uni)
    y_train = y_of(train_rows)
    clf = make_model(model_name, seed=seed)
    clf.fit(X_train, y_train)

    run_id = f"{model_name}_{group}__{pool_name}"
    evals: dict[str, Any] = {}
    preds_by_eval: dict[str, list[dict[str, Any]]] = {}

    for eval_name, eval_rows in data["eval_sets"].items():
        if not eval_rows:
            continue
        X = fb.transform(eval_rows, all_rows_for_agg=uni)
        pred_bin = clf.predict(X)
        preds = []
        for r, p in zip(eval_rows, pred_bin):
            preds.append(
                {
                    "alert_id": r.get("alert_id"),
                    "source": r.get("source"),
                    "family": r.get("family"),
                    "decision": "keep" if int(p) == 1 else "drop",
                    "reason": f"nonllm_{run_id}",
                    "line": (r.get("lines") or [None])[0],
                }
            )
        preds_by_eval[eval_name] = preds
        # CI chỉ cho curated hold-out / train / full (≤300); SolidiFI bỏ bootstrap
        with_ci = eval_name.startswith("curated")
        evals[eval_name] = pack(eval_name, score_fast(eval_rows, preds, with_ci=with_ci))

    report: dict[str, Any] = {
        "run_id": run_id,
        "train_pool": pool_name,
        "n_train": len(train_rows),
        "train_desc": describe_pool(train_rows),
        "model": model_name,
        "feature_group": group,
        "n_features": int(X_train.shape[1]),
        "seed": seed,
        "evals": evals,
        "holdout_f1": evals.get("curated_holdout", {}).get("f1"),
        "holdout": evals.get("curated_holdout"),
        "lr_top_weights": lr_top_weights(clf, fb.feature_names()) if model_name == "lr" else [],
    }

    if save_artifacts:
        OUT.mkdir(parents=True, exist_ok=True)
        # Pred chính: curated_full → score_preds so được hold-out + full
        full_preds = preds_by_eval.get("curated_full") or []
        write_jsonl(OUT / f"pred_{run_id}.jsonl", full_preds)
        (OUT / f"report_{run_id}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # Chỉ lưu model cho run curated (nhỏ); mixed/solidifi bỏ qua để khỏi phình đĩa
        if pool_name == "curated":
            joblib.dump(
                {"model": clf, "features": fb, "pool": pool_name, "group": group, "model_name": model_name},
                OUT / f"model_{run_id}.joblib",
            )
    return report


def chart_holdout_by_pool(rows: list[dict[str, Any]], path: Path) -> None:
    """Best F1 hold-out per train pool (across models/groups), plus reference lines."""
    best: dict[str, float] = {}
    for r in rows:
        p = r["train_pool"]
        f1 = float(r.get("holdout_f1") or 0)
        best[p] = max(best.get(p, 0.0), f1)

    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=160)
    labels = list(best.keys())
    vals = [best[k] for k in labels]
    colors = {"curated": "#C25E00", "solidifi": "#6D3AB5", "mixed": "#0E7C7B"}
    bars = ax.bar(labels, vals, color=[colors.get(k, "#1D5B9B") for k in labels])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=10, fontweight="bold")
    for name, y in (("Gemini 0.783", 0.783), ("Config E 0.861", 0.861), ("Slither 0.490", 0.490)):
        ax.axhline(y, ls="--", lw=1, alpha=0.7)
        ax.text(len(labels) - 0.5, y + 0.008, name, fontsize=8, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Best F1 trên curated hold-out")
    ax.set_title("Non-LLM: ảnh hưởng tập train (best trong mỗi pool)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def chart_heatmap(rows: list[dict[str, Any]], path: Path) -> None:
    """Heatmap F1 hold-out: rows=pool, cols=model_group."""
    keys = sorted({f"{r['model']}_{r['feature_group']}" for r in rows})
    pools = ["curated", "solidifi", "mixed"]
    pools = [p for p in pools if any(r["train_pool"] == p for r in rows)]
    mat = np.full((len(pools), len(keys)), np.nan)
    for r in rows:
        i = pools.index(r["train_pool"])
        j = keys.index(f"{r['model']}_{r['feature_group']}")
        mat[i, j] = float(r.get("holdout_f1") or 0)

    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(keys)), 3.2 + 0.4 * len(pools)), dpi=160)
    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.4, vmax=0.9, aspect="auto")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(pools)))
    ax.set_yticklabels(pools)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", fontsize=8)
    ax.set_title("F1 curated hold-out — pool × (model+feature)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def chart_eval_radar_like(best_row: dict[str, Any], path: Path) -> None:
    """Bar: F1 trên 4 eval set của run tốt nhất hold-out."""
    evals = best_row.get("evals") or {}
    order = ["curated_holdout", "curated_train", "curated_full", "solidifi_all"]
    labels = ["HO (chính)", "Curated train", "Curated full", "SolidiFI all*"]
    vals = [float((evals.get(k) or {}).get("f1") or 0) for k in order]
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=160)
    cols = ["#C25E00", "#9CA3AF", "#1D5B9B", "#6D3AB5"]
    ax.bar(labels, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title(f"Run tốt nhất hold-out: {best_row['run_id']}")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def write_markdown(summary: list[dict[str, Any]], meta: dict[str, Any], path: Path) -> None:
    by_ho = sorted(summary, key=lambda x: (-float(x.get("holdout_f1") or 0), x["run_id"]))
    best = by_ho[0]

    lines = [
        "# Non-LLM — so sánh theo tập input (đo thật)",
        "",
        "Protocol khớp SlaTriage: **F1 chính = curated hold-out** (34 file). SolidiFI chỉ là tập phụ / chuyển giao.",
        "",
        "## 1. Các tập đang dùng",
        "",
        f"| Tập | Vai trò | n keep/drop |",
        f"|-----|---------|-------------|",
        f"| Curated train (ngoài HO) | Học chính / mixed | {meta['n_curated_train']} |",
        f"| Curated hold-out | **F1 chính** | {meta['n_curated_holdout']} |",
        f"| Curated full | Tham khảo | {meta['n_curated_kd']} |",
        f"| SolidiFI | Tập phụ (như SFT LoRA) | {meta['n_solidifi_kd']} |",
        "",
        "Train pools:",
        "",
        "| Pool | Thành phần | n_train |",
        "|------|------------|---------|",
    ]
    for k, n in meta["train_pool_sizes"].items():
        lines.append(f"| `{k}` | xem mô tả dưới | {n} |")
    lines += [
        "",
        "- `curated`: chỉ Curated ngoài hold-out (baseline Non-LLM thuần).",
        "- `solidifi`: chỉ SolidiFI — đo chuyển giao sang Curated HO.",
        "- `mixed`: Curated train + SolidiFI — cùng tinh thần SFT LoRA (Curated + phụ).",
        "",
        "## 2. Bảng xếp hạng theo F1 hold-out",
        "",
        "| Rank | Run | Pool | Model | Feat | n_train | F1 HO | P | R | FP_Red | TP/FP/FN | F1 train | F1 full | F1 SolidiFI* |",
        "|------|-----|------|-------|------|---------|-------|---|---|--------|----------|----------|---------|--------------|",
    ]
    for i, r in enumerate(by_ho, 1):
        ho = r.get("holdout") or {}
        ev = r.get("evals") or {}
        lines.append(
            f"| {i} | `{r['run_id']}` | {r['train_pool']} | {r['model']} | {r['feature_group']} | {r['n_train']} | "
            f"**{ho.get('f1', 0):.3f}** | {ho.get('precision', 0):.3f} | {ho.get('recall', 0):.3f} | "
            f"{ho.get('fp_red', 0):.3f} | {ho.get('tp')}/{ho.get('fp')}/{ho.get('fn')} | "
            f"{(ev.get('curated_train') or {}).get('f1', 0):.3f} | "
            f"{(ev.get('curated_full') or {}).get('f1', 0):.3f} | "
            f"{(ev.get('solidifi_all') or {}).get('f1', 0):.3f} |"
        )

    lines += [
        "",
        "## 3. Best theo từng train pool",
        "",
        "| Pool | Best run | F1 HO | So Gemini (0,783) | So Config E (0,861) |",
        "|------|----------|-------|-------------------|---------------------|",
    ]
    for pool in ("curated", "solidifi", "mixed"):
        cand = [r for r in by_ho if r["train_pool"] == pool]
        if not cand:
            continue
        b = cand[0]
        f1 = float(b.get("holdout_f1") or 0)
        lines.append(
            f"| `{pool}` | `{b['run_id']}` | **{f1:.3f}** | {f1 - 0.783:+.3f} | {f1 - 0.861:+.3f} |"
        )

    lines += [
        "",
        "## 4. Theo họ lỗi — run tốt nhất hold-out",
        "",
        f"Best overall: **`{best['run_id']}`** (F1 HO = {best.get('holdout_f1')})",
        "",
        "| Family | P | R | F1 | TP/FP/FN | n |",
        "|--------|---|---|----|----------|---|",
    ]
    for fam in ("R", "A", "C"):
        sub = ((best.get("holdout") or {}).get("by_family") or {}).get(fam) or {}
        lines.append(
            f"| {fam} | {sub.get('precision', 0):.3f} | {sub.get('recall', 0):.3f} | "
            f"{sub.get('f1', 0):.3f} | {sub.get('tp')}/{sub.get('fp')}/{sub.get('fn')} | {sub.get('n')} |"
        )

    # Feature ablation within curated pool
    lines += [
        "",
        "## 5. Ablation feature (pool = curated, model = hgb)",
        "",
        "| Group | Ý nghĩa | F1 HO |",
        "|-------|---------|-------|",
    ]
    for g, meaning in (
        ("G1", "detector one-hot"),
        ("G2", "+ impact/confidence/family"),
        ("G3", "+ aggregate theo file"),
        ("G4", "+ lexical snippet nhẹ"),
    ):
        hit = next((r for r in by_ho if r["train_pool"] == "curated" and r["model"] == "hgb" and r["feature_group"] == g), None)
        if hit:
            lines.append(f"| {g} | {meaning} | **{float(hit['holdout_f1']):.3f}** |")

    lines += [
        "",
        "## 6. Mốc tham chiếu (đã đo trước, không phải Non-LLM)",
        "",
        "| Hệ | F1 hold-out |",
        "|----|-------------|",
    ]
    for k, v in REF_HOLDOUT.items():
        lines.append(f"| {k} | {v:.3f} |")

    lines += [
        "",
        "## 7. Ghi chú phương pháp",
        "",
        "- Không train trên 34 file hold-out. Vocabulary detector fit trên train pool.",
        "- Aggregate file (G3) tính trên universe tương ứng (Curated ± SolidiFI), theo từng `source` — không trộn alert hold-out vào mẫu train.",
        "- F1 trên `solidifi_all` chỉ là chuyển giao; SolidiFI là bug bơm, **không** thay F1 chính.",
        "- Full Curated có file đã học khi pool ∈ {curated, mixed} → chỉ tham khảo.",
        "- Không nhận SOTA / zero miss. Hold-out n=108 → đọc kèm CI trong `report_*.json`.",
        "",
        "Hình: `reports/figures/holdout_by_pool.png`, `heatmap_holdout.png`, `best_run_evals.png`.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=["curated", "solidifi", "mixed"], choices=["curated", "solidifi", "mixed"])
    ap.add_argument("--groups", nargs="+", default=["G1", "G2", "G3", "G4"], choices=["G1", "G2", "G3", "G4"])
    ap.add_argument("--models", nargs="+", default=["lr", "hgb"], choices=["lr", "hgb"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-save-models", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    data = load_pools()
    write_meta(OUT / "data_meta.json", {**data["meta"], "pool_desc": {k: describe_pool(v) for k, v in data["pools"].items()}})
    print("meta", json.dumps(data["meta"]["train_pool_sizes"], ensure_ascii=False), flush=True)
    print("eval sizes", {k: len(v) for k, v in data["eval_sets"].items()}, flush=True)

    summary: list[dict[str, Any]] = []
    jobs = [(p, g, m) for p in args.pools for g in args.groups for m in args.models]
    print(f"jobs={len(jobs)}", flush=True)
    for i, (pool, group, model) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {model}_{group}__{pool} ...", flush=True)
        rep = train_eval_one(
            pool_name=pool,
            group=group,
            model_name=model,
            data=data,
            seed=args.seed,
            save_artifacts=not args.no_save_models,
        )
        ho = rep.get("holdout") or {}
        print(
            f"  HO F1={ho.get('f1', 0):.4f} P={ho.get('precision', 0):.3f} R={ho.get('recall', 0):.3f} "
            f"full={rep['evals'].get('curated_full', {}).get('f1', 0):.3f} "
            f"soli={rep['evals'].get('solidifi_all', {}).get('f1', 0):.3f}",
            flush=True,
        )
        summary.append(rep)

    summary.sort(key=lambda x: (-float(x.get("holdout_f1") or 0), x["run_id"]))
    (OUT / "compare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(summary, data["meta"], OUT / "COMPARE_RESULTS.md")

    chart_holdout_by_pool(summary, FIG / "holdout_by_pool.png")
    chart_heatmap(summary, FIG / "heatmap_holdout.png")
    chart_eval_radar_like(summary[0], FIG / "best_run_evals.png")

    best = summary[0]
    print(f"\nBest hold-out: {best['run_id']} F1={best.get('holdout_f1')}")
    print(f"Wrote {OUT / 'COMPARE_RESULTS.md'}")


if __name__ == "__main__":
    main()
