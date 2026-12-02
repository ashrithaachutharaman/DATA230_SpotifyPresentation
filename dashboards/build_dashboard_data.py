"""Builds the small result files that the Streamlit app (streamlit_app.py) reads, from the team's final files.

Run it once after notebook 02 (and again whenever the model changes), from the repo root:

    python dashboards/build_dashboard_data.py

Inputs : data/model_data.parquet + data/split.csv (Jason), outputs/model.joblib, predictions.csv,
         cv_scores.csv and test_scores.csv (Ashritha, notebook 02)
Outputs: outputs/dashboard/*.json and trend.csv (small, safe to commit; the app needs only these)
Takes about 15 minutes on a laptop (it refits the model five times to repeat the test).
"""
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import PredefinedSplit
from sklearn.utils.class_weight import compute_sample_weight

from src.plots import importance_table, shap_values
from src.style import *  # noqa: F401,F403  (FEATURES, ERA_LABELS, SEED, paths, split_hash ...)

warnings.filterwarnings("ignore")
T0 = time.time()
OUT = OUT_DIR / "dashboard"
OUT.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{(time.time() - T0) / 60:4.1f} min] {msg}", flush=True)


def clean(o):
    """Makes numpy and pandas values JSON-friendly."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if np.isnan(o) else float(o)
    if hasattr(o, "tolist"):
        return clean(o.tolist())
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def dump(obj, name):
    (OUT / name).write_text(json.dumps(clean(obj), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


# ---------------------------------------------------------------- the team's data, split and final model
FEATS = list(FEATURES)
CONT = [f for f in FEATS if f not in ("key", "mode", "time_signature")]
NICE = {"danceability": "Danceability", "energy": "Energy", "loudness": "Loudness", "speechiness": "Spoken words",
        "acousticness": "Acoustic sound", "instrumentalness": "No vocals", "liveness": "Live sound",
        "valence": "Positive mood (valence)", "tempo": "Tempo (speed)", "duration_ms": "Song length",
        "key": "Musical key", "mode": "Major or minor key", "time_signature": "Beats per bar"}
UNIT_SCALE = {"duration_ms": 60000.0}

raw = pd.read_parquet(MODEL_DATA_PATH).merge(pd.read_csv(SPLIT_PATH), on="id", validate="one_to_one")
assert split_hash(raw) == "0aed86d2", "this is not the team's split"
model = joblib.load(OUT_DIR / "model.joblib")
cv_scores = pd.read_csv(OUT_DIR / "cv_scores.csv")
test_scores = pd.read_csv(OUT_DIR / "test_scores.csv").set_index("model")

ERA_IDS = list(ERA_ORDER)
ERA = dict(zip(ERA_IDS, ERA_LABELS))
K, F = len(ERA_IDS), len(FEATS)
y = raw["era"].astype(int).values
is_test = (raw["split"] == "test").values
idx_test = np.where(is_test)[0]
idx_fit = np.where(~is_test)[0]                      # every training row (folds 0-4)
idx_val = np.where(~is_test & (raw["fold"] == 0).values)[0]
idx_train = np.where(~is_test & (raw["fold"] != 0).values)[0]
Xdf = raw[FEATS]                                     # float64, exactly what the model was trained on
X_test, y_test = Xdf.iloc[idx_test], y[idx_test]
yr = raw["year"].values[idx_test]
log(f"{len(raw):,} tracks | train {len(idx_fit):,} | test {len(idx_test):,} | test hash {split_hash(raw)}")

# the final model's answers come from predictions.csv; the saved model must reproduce them
pr = pd.read_csv(OUT_DIR / "predictions.csv").set_index("id").loc[raw["id"].values[idx_test]]
p_best = pr[[f"p{k}" for k in range(K)]].values
pred = pr["pred"].values
assert (pr["era"].values == y_test).all()
assert np.abs(model.predict_proba(X_test.iloc[:2000]) - p_best[:2000]).max() < 1e-6, "model.joblib and predictions.csv disagree"
correct = pred == y_test
acc = accuracy_score(y_test, pred)
macro_f1 = f1_score(y_test, pred, average="macro")
log(f"final model: accuracy {acc:.3f}, macro-F1 {macro_f1:.3f}")

era_tbl = raw.groupby("era")["year"].agg(first_year="min", last_year="max", tracks="size")

# ---------------------------------------------------------------- models table (test scores) and cross-validation spread
NAMES = {"Baseline": "Random guessing", "LogReg": "Logistic regression", "Random forest": "Random forest", "LightGBM": "LightGBM"}
model_rows = [{"name": NAMES[m], "accuracy": float(r["accuracy"]), "macro_f1": float(r["macro_f1"]), "within_one": float(r["within_one_era"])}
              for m, r in test_scores.iterrows()]
cv_stats = {NAMES[m]: {"mean": float(g.f1_macro.mean()), "std": float(g.f1_macro.std()), "folds": g.sort_values("fold").f1_macro.tolist()}
            for m, g in cv_scores.groupby("model")}
base_acc = float(test_scores.loc["Baseline", "accuracy"])

# ---------------------------------------------------------------- per-era accuracy and how far off
cm = confusion_matrix(y_test, pred, labels=ERA_IDS)
recall = cm.diagonal() / cm.sum(axis=1)
confused = []
for i, e in enumerate(ERA_IDS):
    off = cm[i].copy(); off[i] = 0
    j = int(off.argmax())
    confused.append({"era": ERA[e], "recall": recall[i], "confused_with": ERA[ERA_IDS[j]],
                     "confused_share": off[j] / cm[i].sum(), "test_songs": int(cm[i].sum())})


def gap_shares(p, yt):
    d = np.abs(p - yt)
    return [(d == 0).mean(), (d == 1).mean(), (d >= 2).mean()]


g_model = gap_shares(pred, y_test)
class_share = np.bincount(y[idx_fit], minlength=K) / len(idx_fit)
g_base = gap_shares(np.random.RandomState(SEED).choice(K, size=len(y_test), p=class_share), y_test)   # random guessing

# ---------------------------------------------------------------- permutation importance (same function and metric as Peter's chart #5)
imp = importance_table(model, X_test, raw["era"].iloc[idx_test], n=50_000, n_repeats=5)
perm = [{"feature": r.feature, "mean": r.importance, "std": r["std"]} for _, r in imp.iterrows()]
log("permutation importance done")

# ---------------------------------------------------------------- SHAP (Peter's shap_values, with its additivity check)
N_SHAP = 10_000
s_idx = np.random.RandomState(SEED + 1).choice(len(X_test), size=N_SHAP, replace=False)
Xs = X_test.iloc[s_idx]
sv = shap_values(model, Xs).values                     # (songs, features, eras)
sv = sv.transpose(0, 2, 1)                             # (songs, eras, features)
mean_abs = np.abs(sv).mean(axis=0)                     # eras x features
overall = pd.Series(mean_abs.mean(axis=0), index=FEATS).sort_values(ascending=False)
log("SHAP done")


def shap_curve(f, n_bins=25):
    j = FEATS.index(f)
    v = Xs.iloc[:, j].values
    ok = ~np.isnan(v)
    codes = pd.qcut(v[ok], n_bins, labels=False, duplicates="drop")
    xs_ = pd.Series(v[ok]).groupby(codes).mean().values
    ys_ = np.vstack([pd.Series(sv[ok, c, j]).groupby(codes).mean().values for c in range(K)])
    return xs_, ys_


effects = {}
for f in CONT:
    xs_, ys_ = shap_curve(f)
    k = max(2, len(xs_) // 5)
    change = ys_[:, -k:].mean(axis=1) - ys_[:, :k].mean(axis=1)
    effects[f] = {"x": xs_ / UNIT_SCALE.get(f, 1.0), "y": {ERA[e]: ys_[c] for c, e in enumerate(ERA_IDS)},
                  "toward": ERA[ERA_IDS[int(change.argmax())]], "away": ERA[ERA_IDS[int(change.argmin())]]}
dump(effects, "effects.json")

# ---------------------------------------------------------------- confidence, estimated year
feats_r = list(overall.index[:6])
ranks = Xdf.iloc[idx_fit][feats_r].rank(pct=True)
radar = {"features": feats_r, "profile": {ERA[e]: ranks[y[idx_fit] == e].mean().values for e in ERA_IDS}}
conf = p_best.max(axis=1)


def box_stats(d):
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    iqr = q3 - q1
    return {"q1": q1, "median": med, "q3": q3, "lower": d[d >= q1 - 1.5 * iqr].min(), "upper": d[d <= q3 + 1.5 * iqr].max(), "n": len(d)}


conf_stats = {"right": box_stats(conf[correct]), "wrong": box_stats(conf[~correct]), "share_right": correct.mean()}
era_year = raw.iloc[idx_fit].groupby("era")["year"].mean()
est_year = p_best @ np.array([era_year[e] for e in ERA_IDS])
rs = np.random.RandomState(SEED + 5)
violin = {}
for e in ERA_IDS:
    d = est_year[y_test == e]
    violin[ERA[e]] = {"median": float(np.median(d)), "sample": rs.choice(d, size=min(5000, len(d)), replace=False)}
p_true = p_best[np.arange(len(y_test)), y_test]
hist_counts, hist_edges = np.histogram(p_true, bins=np.linspace(0, 1, 21))

# ---------------------------------------------------------------- accuracy by release year
by_year = pd.DataFrame({"year": yr, "ok": correct.astype(float)}).groupby("year")["ok"].agg(["mean", "size"])
by_year = by_year[by_year["size"] >= 100]
by_year["smooth"] = by_year["mean"].rolling(3, center=True, min_periods=1).mean()
bounds = [int(era_tbl.loc[e, "first_year"]) for e in ERA_IDS[1:]]
dist_b = np.min([np.abs(yr - (b_ - 0.5)) for b_ in bounds], axis=0)
near = dist_b <= 3
by_year_out = {"year": by_year.index.tolist(), "accuracy": by_year["smooth"].values, "songs": by_year["size"].values,
               "near_boundary_accuracy": float(correct[near].mean()), "other_accuracy": float(correct[~near].mean()), "boundaries": bounds}

# ---------------------------------------------------------------- learning curve (same settings, fewer training songs)
rng_lc = np.random.RandomState(SEED + 2)
lc = []
for s in [0.05, 0.10, 0.25, 0.50, 1.0]:
    if s == 1.0:
        m = model; ii = rng_lc.choice(idx_fit, size=30_000, replace=False); n_tr = len(idx_fit)
    else:
        sel = rng_lc.choice(idx_fit, size=int(len(idx_fit) * s), replace=False)
        m = clone(model).fit(Xdf.iloc[sel], y[sel]); ii = sel[:30_000]; n_tr = len(sel)
    lc.append({"tracks": int(n_tr), "test": accuracy_score(y_test, m.predict(X_test)), "train": accuracy_score(y[ii], m.predict(Xdf.iloc[ii]))})
log("learning curve done")

# ---------------------------------------------------------------- method checks: the five folds again, and a careless random split
cv = PredefinedSplit(raw["fold"].values[idx_fit])
cv_acc, cv_f1 = [], []
for tr_, te_ in cv.split():
    m = clone(model).fit(Xdf.iloc[idx_fit[tr_]], y[idx_fit[tr_]])
    pp = m.predict(Xdf.iloc[idx_fit[te_]])
    cv_acc.append(accuracy_score(y[idx_fit[te_]], pp)); cv_f1.append(f1_score(y[idx_fit[te_]], pp, average="macro"))
cv_acc = np.array(cv_acc)
lgbm_cv = np.array(cv_stats["LightGBM"]["folds"])
assert np.abs(np.array(cv_f1) - lgbm_cv).max() < 1e-6, "fold scores differ from cv_scores.csv"
perm_ix = np.random.RandomState(SEED + 4).permutation(len(raw))
r_test, r_train = perm_ix[:len(idx_test)], perm_ix[len(idx_test):len(idx_test) + len(idx_fit)]
m = clone(model).fit(Xdf.iloc[r_train], y[r_train])
random_split_acc = accuracy_score(y[r_test], m.predict(Xdf.iloc[r_test]))
log(f"checks done: folds {cv_acc.mean():.3f} +/- {cv_acc.std():.3f}, random split {random_split_acc:.3f}")

# ---------------------------------------------------------------- how the sound changed over time (all songs)
allr = raw[CONT].rank(pct=True)
trend = pd.DataFrame({"year": raw["year"].values})
for f in CONT:
    trend[f + "_rank"] = allr[f].values * 100
    trend[f + "_value"] = raw[f].values / UNIT_SCALE.get(f, 1.0)
trend = trend.groupby("year").mean()
trend["songs"] = raw.groupby("year").size()
trend.reset_index().round(3).to_csv(OUT / "trend.csv", index=False)

# ---------------------------------------------------------------- distributions by era (histograms), ROC, year estimates, calibration, training curve
dist = {}
for f in CONT:
    d = raw[[f, "era"]].dropna()
    v, era_v = d[f].values / UNIT_SCALE.get(f, 1.0), d["era"].values
    lo, hi = np.percentile(v, [0.5, 99.5])
    if f == "loudness":
        hi = min(hi, 0.0)
    edges = np.linspace(lo, hi, 41)
    share, med = {}, {}
    for c, e in enumerate(ERA_IDS):
        ve = v[era_v == e]
        share[ERA[e]] = np.histogram(ve, bins=edges)[0] / len(ve)
        med[ERA[e]] = float(np.median(ve))
    dist[f] = {"edges": edges, "share": share, "median": med}

grid = np.linspace(0, 1, 101)
roc = {}
for c, e in enumerate(ERA_IDS):
    t = (y_test == e).astype(int)
    fpr, tpr, _ = roc_curve(t, p_best[:, c])
    roc[ERA[e]] = {"fpr": grid, "tpr": np.interp(grid, fpr, tpr), "auc": roc_auc_score(t, p_best[:, c])}

flows = {"counts": cm, "shares": cm / cm.sum(axis=1, keepdims=True)}

era_year_arr = np.array([era_year[e] for e in ERA_IDS])
est = p_best @ era_year_arr
g = pd.DataFrame({"year": yr, "est": est}).groupby("year")["est"]
band = pd.DataFrame({"median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75), "songs": g.size()})
band = band[band["songs"] >= 100]
year_band = {"year": band.index, "median": band["median"], "q25": band["q25"], "q75": band["q75"], "songs": band["songs"]}
err = np.abs(est - yr)
hist = np.histogram(np.minimum(err, 44.99), bins=np.arange(0, 46, 1.0))[0] / len(err)
year_error = {"edges": np.arange(0, 46, 1.0), "share": hist, "median": float(np.median(err)), "p80": float(np.percentile(err, 80)),
              "within5": float((err <= 5).mean()), "within10": float((err <= 10).mean()), "over_range": float((err >= 45).mean())}

edges_c = np.arange(0.2, 1.0001, 0.1)
which = np.digitize(conf, edges_c) - 1
cal = []
for k in range(len(edges_c) - 1):
    mk = which == k
    if mk.sum() >= 200:
        cal.append({"low": edges_c[k], "high": edges_c[k + 1], "songs": int(mk.sum()), "confidence": float(conf[mk].mean()), "accuracy": float(correct[mk].mean())})
ece = float(sum(c["songs"] * abs(c["accuracy"] - c["confidence"]) for c in cal) / sum(c["songs"] for c in cal))
calibration = {"bins": cal, "ece": ece}

# training curve: same settings, error after each tree on songs it learned from and on the tuning fold (same balanced weights)
final = model[-1]
imp_pre = model[0]
Xtr_i, Xva_i = np.asarray(imp_pre.transform(Xdf.iloc[idx_train])), np.asarray(imp_pre.transform(Xdf.iloc[idx_val]))   # plain arrays (shap_values switches the imputer to DataFrame output)
sub = np.random.RandomState(SEED + 7).choice(len(idx_train), size=40_000, replace=False)
ytr, yva = y[idx_train], y[idx_val]
tc = LGBMClassifier(**{**final.get_params(), "n_estimators": int(final.n_estimators) + 100})   # run past the chosen tree count so the curve shows where it flattens
tc.fit(Xtr_i, ytr, eval_set=[(Xtr_i[sub], ytr[sub]), (Xva_i, yva)],
       eval_sample_weight=[compute_sample_weight("balanced", ytr[sub]), compute_sample_weight("balanced", yva)], eval_metric="multi_logloss")
ev = tc.evals_result_
train_ll, val_ll = np.array(ev["valid_0"]["multi_logloss"]), np.array(ev["valid_1"]["multi_logloss"])
training = {"trees": np.arange(1, len(val_ll) + 1), "train": train_ll, "validation": val_ll,
            "best_tree": int(val_ll.argmin()) + 1, "chosen_trees": int(final.n_estimators)}
log("extra charts done")

dump(dist, "distributions.json")
dump({"roc": roc, "flows": flows, "year_band": year_band, "year_error": year_error, "calibration": calibration,
      "training": training, "eras": ERA_LABELS}, "extra.json")

# ---------------------------------------------------------------- class weights (chapter 2): how many training songs each era has
tr_rows = raw.iloc[idx_fit]
by_year_train = tr_rows.groupby("year").size()
era_n = tr_rows["era"].value_counts().sort_index()
train_by_year = {"years": [int(v) for v in by_year_train.index], "counts": [int(v) for v in by_year_train.values],
                 "era_share": [float(era_n.loc[e] / len(tr_rows)) for e in ERA_IDS],
                 "era_weight": [float(len(tr_rows) / (K * era_n.loc[e])) for e in ERA_IDS]}      # sklearn's "balanced" weight

# ---------------------------------------------------------------- tuning: the six settings tried for each model (notebook 02, section 2.3)
tuning_trials = pd.read_csv(OUT_DIR / "tuning_trials.csv")
tuning = {}
for _name, _g in tuning_trials.groupby("model", sort=False):
    _g = _g.sort_values("val macro-F1", ascending=False)
    _cols = ["min_samples_leaf", "max_features"] if _name == "Random forest" else ["num_leaves", "learning_rate", "min_child_samples", "colsample_bytree", "reg_lambda"]
    _rows = []
    for _, _r in _g.iterrows():
        _set = {}
        for _c in _cols:
            _v = _r[_c]
            _set[_c] = _v if isinstance(_v, str) else (int(_v) if float(_v).is_integer() and _c != "learning_rate" and _c != "colsample_bytree" else float(_v))
        _rows.append({"score": float(_r["val macro-F1"]), "settings": _set})
    tuning[_name] = _rows

# ---------------------------------------------------------------- final test, in more detail: right-era rate per era for every model,
# and where LightGBM's songs land (rows = true era, columns = the era it chose)
_recall_cols = [f"recall_{ERA[e]}" for e in ERA_IDS]
final_detail = {"recall": {NAMES[m]: [float(r[c]) for c in _recall_cols] for m, r in test_scores.iterrows()},
                "confusion": [[int(v) for v in row] for row in cm]}

# ---------------------------------------------------------------- example songs for the "Try a song" view
# Eight test songs picked by hand to show how the models work: LightGBM places five correctly and puts three one era off; for none of the three
# models is any of the eight more than one era away. They are NOT a random sample.
# The data has artist ids, not names; each artist name below was added by hand after checking the other song titles under that id.
EXAMPLE_SONGS = [("6xNwKNYZcvgV3XTIwsgNio", "Elvis Presley"), ("0W35nxtHtFlseSojmygEsf", "Black Sabbath"), ("2374M0fQpWi3dLnB54qaLX", "Toto"),
                 ("1ZPlNanZsJSPK5h9YZZFbZ", "Madonna"), ("6dr6QeqH62tYUiPezRbinq", "BTS"), ("4UDmDIqJIbrW0hMBQMFOsM", "Bee Gees"),
                 ("54X78diSLoUDI3joC2bjMz", "Prince"), ("1qPbGZqppFwLwcBC1JQ6Vr", "Oasis")]

# Only LightGBM was saved, so the other two models are refit exactly as in notebook 02 (same rows, same settings) to get their answers for these songs.
# The assertions below check that the refits reproduce the saved final-test accuracy of each model.
_trial = pd.read_csv(OUT_DIR / "tuning_trials.csv")
_trial = _trial[_trial["model"] == "Random forest"].iloc[0]
_rf_best = {"min_samples_leaf": int(_trial["min_samples_leaf"]),
            "max_features": _trial["max_features"] if _trial["max_features"] in ("sqrt", "log2") else float(_trial["max_features"])}
_others = {"LogReg": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
           "Random forest": make_pipeline(SimpleImputer(strategy="median"),
                                          RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=SEED, **_rf_best))}
other_probs = {}
for _key, _m in _others.items():
    _m.fit(Xdf.iloc[idx_fit], y[idx_fit])
    other_probs[NAMES[_key]] = _m.predict_proba(X_test)
    _acc = accuracy_score(y_test, _m.classes_[other_probs[NAMES[_key]].argmax(1)])
    assert abs(_acc - float(test_scores.loc[_key, "accuracy"])) < 1e-9, f"{_key}: refit accuracy {_acc} does not match the saved test score"
    log(f"refit {_key} for the example songs: accuracy {_acc:.4f} matches the saved final test")
other_probs["LightGBM"] = p_best

test_ids = raw["id"].values[idx_test]
examples = []
for _id, _artist in EXAMPLE_SONGS:
    _i = int(np.where(raw["id"].values == _id)[0][0])
    assert is_test[_i], f"{_id} is not a test song"
    _k = int(np.where(test_ids == _id)[0][0])
    _models = {}
    for _name in ("LightGBM", "Random forest", "Logistic regression"):
        _pm = [float(v) for v in other_probs[_name][_k]]
        assert abs(int(np.argmax(_pm)) - int(y[_i])) <= 1, f"{_id}: {_name} is more than one era away"
        _models[_name] = {"probs": _pm, "pred": ERA[int(np.argmax(_pm))]}
    _p = [float(pr.loc[_id, f"p{k}"]) for k in range(K)]
    assert np.allclose(_p, _models["LightGBM"]["probs"])
    _v = {c: float(raw[c].iat[_i]) for c in CONT}
    _pct = {c: float((raw[c] < _v[c]).mean() + 0.5 * (raw[c] == _v[c]).mean()) for c in CONT}      # share of all songs this song is higher than
    examples.append({"id": _id, "title": str(raw["name"].iat[_i]), "artist": _artist, "year": int(raw["year"].iat[_i]), "era": ERA[int(y[_i])],
                     "pred": ERA[int(pr.loc[_id, "pred"])], "probs": _p, "models": _models, "values": _v, "pct": _pct})

# ---------------------------------------------------------------- everything else
params = {k: v for k, v in final.get_params().items() if k in ("num_leaves", "learning_rate", "min_child_samples", "colsample_bytree", "reg_lambda")}
results = {
    "n_tracks": len(raw), "n_artists": raw["artist_id"].nunique(), "n_train": len(idx_fit), "n_val": len(idx_val), "n_test": len(idx_test),
    "years": [int(raw["year"].min()), int(raw["year"].max())],
    "eras": [{"label": ERA[e], "first_year": int(era_tbl.loc[e, "first_year"]), "last_year": int(era_tbl.loc[e, "last_year"]),
              "tracks": int(era_tbl.loc[e, "tracks"]), "share": float(era_tbl.loc[e, "tracks"] / len(raw))} for e in ERA_IDS],
    "features": FEATS, "nice": NICE, "best_name": "LightGBM", "accuracy": acc, "baseline_accuracy": base_acc, "macro_f1": macro_f1,
    "within_one": g_model[0] + g_model[1], "models": model_rows, "cv": cv_stats, "per_era": confused,
    "gap_model": g_model, "gap_baseline": g_base,
    "permutation": perm,
    "shap_mean_abs": {ERA[e]: {f: mean_abs[c, j] for j, f in enumerate(FEATS)} for c, e in enumerate(ERA_IDS)},
    "shap_overall": overall.to_dict(), "n_shap": N_SHAP,
    "radar": radar, "confidence": conf_stats, "violin": violin,
    "histogram": {"counts": hist_counts, "edges": hist_edges},
    "by_year": by_year_out, "learning_curve": lc, "train_by_year": train_by_year, "tuning": tuning,
    "final_detail": final_detail, "examples": examples,
    "checks": {"cv_mean": cv_acc.mean(), "cv_std": cv_acc.std(), "cv_min": cv_acc.min(), "cv_max": cv_acc.max(), "cv_folds": cv_acc,
               "cv_f1_mean": float(lgbm_cv.mean()), "cv_f1_std": float(lgbm_cv.std(ddof=1)), "random_split_accuracy": random_split_acc},
    "best_params": params, "trees": int(final.n_estimators),
}
dump(results, "results.json")
log(f"done. Wrote results.json, effects.json, distributions.json, extra.json and trend.csv to {OUT}")
