# Non-LLM — kết quả đo thật

Gold: `C:\code\2025_2026\quản trị an ninh mạng\slatriage\data\labels\labels_v1.jsonl` · Hold-out: `C:\code\2025_2026\quản trị an ninh mạng\slatriage\data\labels\holdout_sources.json` (seed=0, 34 file) · seed model=0

Train **chỉ** trên keep/drop ngoài 34 file hold-out. F1 chính = hold-out.

| Run | Features | Hold-out F1 | P | R | FP_Red | TP/FP/FN | F1 CI | Full F1 |
|-----|----------|-------------|---|---|--------|----------|-------|---------|
| hgb_G3 | G3 (n_feat=29) | **0.812** | 0.897 | 0.743 | 0.959 | 26/3/9 | [0.6984, 0.9123] | 0.944 |
| hgb_G2 | G2 (n_feat=19) | **0.788** | 0.839 | 0.743 | 0.931 | 26/5/9 | [0.6667, 0.8814] | 0.869 |
| lr_G1 | G1 (n_feat=13) | **0.765** | 0.788 | 0.743 | 0.904 | 26/7/9 | [0.6296, 0.8615] | 0.829 |
| lr_G2 | G2 (n_feat=19) | **0.765** | 0.788 | 0.743 | 0.904 | 26/7/9 | [0.6296, 0.8615] | 0.829 |
| lr_G3 | G3 (n_feat=29) | **0.765** | 0.788 | 0.743 | 0.904 | 26/7/9 | [0.6429, 0.8611] | 0.868 |
| hgb_G1 | G1 (n_feat=13) | **0.643** | 0.857 | 0.514 | 0.959 | 18/3/17 | [0.4706, 0.7742] | 0.741 |

## Theo họ (hold-out) — run tốt nhất

Best: **hgb_G3** (hold-out F1=0.812)

| Family | P | R | F1 | TP/FP/FN | n |
|--------|---|---|----|----------|---|
| R | 0.900 | 0.818 | 0.857 | 9/1/2 | 62 |
| A | 0.800 | 0.571 | 0.667 | 4/1/3 | 23 |
| C | 0.929 | 0.765 | 0.839 | 13/1/4 | 23 |

## Ghi chú

- G1 = detector one-hot; G2 = + impact/confidence/family/n_lines; G3 = + aggregate theo file.
- `lr` = LogisticRegression (balanced); `hgb` = HistGradientBoosting (balanced).
- Không nhận SOTA / zero miss. Hold-out chỉ 108 alert → đọc kèm CI.
