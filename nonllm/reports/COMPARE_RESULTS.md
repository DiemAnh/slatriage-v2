# Non-LLM — so sánh theo tập input (đo thật)

Protocol khớp SlaTriage: **F1 chính = curated hold-out** (34 file). SolidiFI chỉ là tập phụ / chuyển giao.

## 1. Các tập đang dùng

| Tập | Vai trò | n keep/drop |
|-----|---------|-------------|
| Curated train (ngoài HO) | Học chính / mixed | 192 |
| Curated hold-out | **F1 chính** | 108 |
| Curated full | Tham khảo | 300 |
| SolidiFI | Tập phụ (như SFT LoRA) | 6955 |

Train pools:

| Pool | Thành phần | n_train |
|------|------------|---------|
| `curated` | xem mô tả dưới | 192 |
| `solidifi` | xem mô tả dưới | 6955 |
| `mixed` | xem mô tả dưới | 7147 |

- `curated`: chỉ Curated ngoài hold-out (baseline Non-LLM thuần).
- `solidifi`: chỉ SolidiFI — đo chuyển giao sang Curated HO.
- `mixed`: Curated train + SolidiFI — cùng tinh thần SFT LoRA (Curated + phụ).

## 2. Bảng xếp hạng theo F1 hold-out

| Rank | Run | Pool | Model | Feat | n_train | F1 HO | P | R | FP_Red | TP/FP/FN | F1 train | F1 full | F1 SolidiFI* |
|------|-----|------|-------|------|---------|-------|---|---|--------|----------|----------|---------|--------------|
| 1 | `hgb_G3__curated` | curated | hgb | G3 | 192 | **0.812** | 0.897 | 0.743 | 0.959 | 26/3/9 | 1.000 | 0.944 | 0.696 |
| 2 | `hgb_G4__mixed` | mixed | hgb | G4 | 7147 | **0.806** | 0.784 | 0.829 | 0.890 | 29/8/6 | 1.000 | 0.938 | 1.000 |
| 3 | `lr_G4__mixed` | mixed | lr | G4 | 7147 | **0.789** | 0.778 | 0.800 | 0.890 | 28/8/7 | 0.830 | 0.817 | 0.982 |
| 4 | `hgb_G2__curated` | curated | hgb | G2 | 192 | **0.788** | 0.839 | 0.743 | 0.931 | 26/5/9 | 0.917 | 0.879 | 0.697 |
| 5 | `lr_G4__curated` | curated | lr | G4 | 192 | **0.788** | 0.839 | 0.743 | 0.931 | 26/5/9 | 0.904 | 0.870 | 0.894 |
| 6 | `hgb_G2__mixed` | mixed | hgb | G2 | 7147 | **0.771** | 0.771 | 0.771 | 0.890 | 27/8/8 | 0.886 | 0.851 | 0.977 |
| 7 | `lr_G1__curated` | curated | lr | G1 | 192 | **0.765** | 0.788 | 0.743 | 0.904 | 26/7/9 | 0.857 | 0.829 | 0.767 |
| 8 | `lr_G2__curated` | curated | lr | G2 | 192 | **0.765** | 0.788 | 0.743 | 0.904 | 26/7/9 | 0.857 | 0.829 | 0.767 |
| 9 | `lr_G3__curated` | curated | lr | G3 | 192 | **0.765** | 0.788 | 0.743 | 0.904 | 26/7/9 | 0.914 | 0.868 | 0.758 |
| 10 | `lr_G4__solidifi` | solidifi | lr | G4 | 6955 | **0.750** | 0.730 | 0.771 | 0.863 | 27/10/8 | 0.771 | 0.765 | 0.986 |
| 11 | `hgb_G2__solidifi` | solidifi | hgb | G2 | 6955 | **0.740** | 0.711 | 0.771 | 0.849 | 27/11/8 | 0.838 | 0.807 | 0.977 |
| 12 | `lr_G2__mixed` | mixed | lr | G2 | 7147 | **0.734** | 0.659 | 0.829 | 0.794 | 29/15/6 | 0.771 | 0.760 | 0.895 |
| 13 | `hgb_G4__curated` | curated | hgb | G4 | 192 | **0.716** | 0.750 | 0.686 | 0.890 | 24/8/11 | 0.994 | 0.909 | 0.621 |
| 14 | `hgb_G1__mixed` | mixed | hgb | G1 | 7147 | **0.716** | 0.630 | 0.829 | 0.767 | 29/17/6 | 0.746 | 0.737 | 0.895 |
| 15 | `hgb_G1__solidifi` | solidifi | hgb | G1 | 6955 | **0.716** | 0.630 | 0.829 | 0.767 | 29/17/6 | 0.746 | 0.737 | 0.895 |
| 16 | `lr_G1__mixed` | mixed | lr | G1 | 7147 | **0.716** | 0.630 | 0.829 | 0.767 | 29/17/6 | 0.755 | 0.744 | 0.895 |
| 17 | `lr_G1__solidifi` | solidifi | lr | G1 | 6955 | **0.716** | 0.630 | 0.829 | 0.767 | 29/17/6 | 0.744 | 0.735 | 0.895 |
| 18 | `lr_G3__mixed` | mixed | lr | G3 | 7147 | **0.707** | 0.617 | 0.829 | 0.753 | 29/18/6 | 0.842 | 0.797 | 0.986 |
| 19 | `lr_G2__solidifi` | solidifi | lr | G2 | 6955 | **0.697** | 0.574 | 0.886 | 0.685 | 31/23/4 | 0.702 | 0.700 | 0.895 |
| 20 | `hgb_G4__solidifi` | solidifi | hgb | G4 | 6955 | **0.682** | 0.580 | 0.829 | 0.712 | 29/21/6 | 0.674 | 0.676 | 1.000 |
| 21 | `lr_G3__solidifi` | solidifi | lr | G3 | 6955 | **0.660** | 0.516 | 0.914 | 0.589 | 32/30/3 | 0.703 | 0.689 | 0.987 |
| 22 | `hgb_G1__curated` | curated | hgb | G1 | 192 | **0.643** | 0.857 | 0.514 | 0.959 | 18/3/17 | 0.780 | 0.741 | 0.203 |
| 23 | `hgb_G3__mixed` | mixed | hgb | G3 | 7147 | **0.509** | 0.367 | 0.829 | 0.315 | 29/50/6 | 1.000 | 0.789 | 1.000 |
| 24 | `hgb_G3__solidifi` | solidifi | hgb | G3 | 6955 | **0.404** | 0.291 | 0.657 | 0.233 | 23/56/12 | 0.581 | 0.512 | 1.000 |

## 3. Best theo từng train pool

| Pool | Best run | F1 HO | So Gemini (0,783) | So Config E (0,861) |
|------|----------|-------|-------------------|---------------------|
| `curated` | `hgb_G3__curated` | **0.812** | +0.029 | -0.048 |
| `solidifi` | `lr_G4__solidifi` | **0.750** | -0.033 | -0.111 |
| `mixed` | `hgb_G4__mixed` | **0.806** | +0.023 | -0.055 |

## 4. Theo họ lỗi — run tốt nhất hold-out

Best overall: **`hgb_G3__curated`** (F1 HO = 0.8125)

| Family | P | R | F1 | TP/FP/FN | n |
|--------|---|---|----|----------|---|
| R | 0.900 | 0.818 | 0.857 | 9/1/2 | 62 |
| A | 0.800 | 0.571 | 0.667 | 4/1/3 | 23 |
| C | 0.929 | 0.765 | 0.839 | 13/1/4 | 23 |

## 5. Ablation feature (pool = curated, model = hgb)

| Group | Ý nghĩa | F1 HO |
|-------|---------|-------|
| G1 | detector one-hot | **0.643** |
| G2 | + impact/confidence/family | **0.788** |
| G3 | + aggregate theo file | **0.812** |
| G4 | + lexical snippet nhẹ | **0.716** |

## 6. Mốc tham chiếu (đã đo trước, không phải Non-LLM)

| Hệ | F1 hold-out |
|----|-------------|
| Slither raw (A) | 0.490 |
| Qwen single (B) | 0.515 |
| Few-shot FB | 0.765 |
| Config D | 0.757 |
| Claude Haiku | 0.778 |
| Gemini+FP hints | 0.783 |
| Config E | 0.861 |

## 7. Ghi chú phương pháp

- Không train trên 34 file hold-out. Vocabulary detector fit trên train pool.
- Aggregate file (G3) tính trên universe tương ứng (Curated ± SolidiFI), theo từng `source` — không trộn alert hold-out vào mẫu train.
- F1 trên `solidifi_all` chỉ là chuyển giao; SolidiFI là bug bơm, **không** thay F1 chính.
- Full Curated có file đã học khi pool ∈ {curated, mixed} → chỉ tham khảo.
- Không nhận SOTA / zero miss. Hold-out n=108 → đọc kèm CI trong `report_*.json`.

Hình: `reports/figures/holdout_by_pool.png`, `heatmap_holdout.png`, `best_run_evals.png`.
