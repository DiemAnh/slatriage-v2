# Non-LLM baseline (Hướng 1)

Lọc FP cảnh báo Slither bằng **Logistic Regression** / **HistGradientBoosting** — không LLM.

## Tập input (khớp SlaTriage)

| Tập | File | Vai trò |
|-----|------|---------|
| Curated | `slatriage/data/labels/labels_v1.jsonl` | Bài thi chính |
| Hold-out 34 file | `holdout_sources.json` | **Cấm học** · F1 chính |
| SolidiFI | `labels_solidifi.jsonl` | Tập phụ (như SFT LoRA) |

### Train pools

| Pool | Thành phần |
|------|------------|
| `curated` | Curated keep/drop ngoài hold-out |
| `solidifi` | Chỉ SolidiFI |
| `mixed` | Curated train + SolidiFI |

### Feature groups

- **G1** detector one-hot  
- **G2** + impact / confidence / family / n_lines  
- **G3** + aggregate theo file  
- **G4** + lexical nhẹ từ snippet/description  

## Chạy so sánh đầy đủ

```bash
cd nonllm
python -m pip install -r requirements.txt
python run_compare.py
```

Kết quả chính:

- `reports/COMPARE_RESULTS.md` — bảng xếp hạng theo pool / feature / model  
- `reports/compare_summary.json`  
- `reports/figures/*.png`  
- `reports/pred_*.jsonl` — pred trên Curated full (để `score_preds.py`)

Chạy gọn (chỉ curated, G1–G3):

```bash
python run_nonllm.py
```

Đối chiếu scorer gốc:

```bash
cd ../slatriage
python scripts/score_preds.py ../nonllm/reports/pred_hgb_G3__curated.jsonl
```

## Không làm

- Không bịa F1 / không nhận SOTA / zero miss  
- Không lấy F1 SolidiFI làm số chính  
- Không train trên 34 file hold-out  
