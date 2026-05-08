# 📊 Data Science Internship Tasks — SoftNexis

This repository contains all task submissions for the SoftNexis Data Science Internship.

## Tasks

| Task | Topic | Status |
|------|-------|--------|
| Task 1 | Data Cleaning & Preprocessing | ✅ Done |

---

## Task 1 — Data Cleaning & Preprocessing

**Dataset:** Retail Sales Data (Intermediate, 1 050 rows × 7 columns)

### Steps Covered
1. Data Ingestion
2. Deduplication (removed 50 duplicate rows)
3. Column Management (rename, reorder)
4. Missing Value Handling (mode/median imputation)
5. Data Type Correction (dates, numeric, categorical)
6. Format Standardisation (store/item/region normalisation)

### Files
| File | Description |
|------|-------------|
| `retail_sales_raw.csv` | Raw messy dataset |
| `data_cleaning_preprocessing.py` | Python script |
| `data_cleaning_preprocessing.ipynb` | Jupyter Notebook |
| `outputs/cleaned_retail_sales.csv` | Final clean dataset |
| `outputs/01_missingness_before.png` | Missingness heatmap |
| `outputs/02_eda_charts.png` | Post-cleaning EDA charts |

### Key Results
- Rows: 1 050 → **993** (after dedup + invalid removal)
- Missing values: **0** remaining
- All assertions passed ✅
