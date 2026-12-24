# TruthLens label mapping and artifact versions

The active v5 pipeline uses **Fake = 0** and **Real = 1**. The Streamlit model loader resolves models only from `models/corrected_v5/`, and the active `models/model_config.json` points to that directory.

The root `dataset/cleaned_dataset.csv`, `dataset/train.csv`, `dataset/validation.csv`, and `dataset/test.csv` are preserved source partitions from the earlier **Real = 0, Fake = 1** mapping. `phase3_corrected.py` records that source mapping and inverts labels when creating the v5 outputs. The original raw `Fake.csv` and `True.csv` remain unchanged.

Root-level historical reports and the versioned `models/corrected_v3/`, `models/corrected_v4/`, and corresponding reports retain their original mapping and results. They are not used by the active app. The original root model configuration is preserved at `models/historical_v1/model_config.json`.

Use the v5 files for current results:

- Data: `dataset/cleaned_dataset_v5.csv` and `dataset/corrected_v5/`
- Models/configuration: `models/corrected_v5/` and `models/model_config.json`
- Evaluation and duplicate-audit reports: `reports/corrected_v5/`
