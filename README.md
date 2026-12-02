# DATA230 Spotify Presentation — Can a Song's Sound Tell Us Its Era?

## Repo layout
```
data/         tracks_clean.csv (input), model_data.parquet, split.csv   (Jason)   — not in git
outputs/      predictions.csv, cv_scores.csv, model.joblib, tsne_coords.csv,
              pca_scores.csv, importance.csv, shap_values.npy
src/style.py  LOCKED: SEED, FEATURES, ERA_LABELS, ERA_COLORS, make_model_table, make_split
notebooks/    01_data_split (Jason), 02_models (Ashritha), 03_explain (Peter)
dashboards/   dash_app.py (Jason), streamlit_app.py (Ashritha)
```

## Day-1 setup (everyone)
1. `pip install -r requirements.txt`
2. Run the cleaning section of `analysis.ipynb` (needs Kaggle `tracks.csv` + `artists.csv`); it writes `data/tracks_clean.csv`.
   Or download the shared `tracks_clean.csv` into `data/`.
3. From the repo root: `python -m src.check_setup`
4. Post your counts and `test hash` in the group chat. They must match exactly; if not, you have a different cleaned file or different package versions.

In a notebook: `from src.style import *` (the stubs in `notebooks/` find the repo root and add it to the path, wherever Jupyter was started).

Change anything in `src/style.py` only with the whole group.

## Dashboards
- **Explore the Sound Map (Dash, Jason):** `python dashboards/dash_app.py` → http://127.0.0.1:8050
  Needs `outputs/tsne_coords.csv` and the `data/` files. Uses `outputs/predictions.csv` when it covers the
  shared test set; until then it trains a stand-in LightGBM once (~30 s) and says so in a yellow banner.

midterm/      mid-presentation deck, Tableau dashboards, EDA notebook and figures
