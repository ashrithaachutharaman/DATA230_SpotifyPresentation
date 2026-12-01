# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Spotify Project: Machine Learning
# ## Can the sound of a song tell us which era it comes from?
#
# **Project question:** *A Visual History of Popular Music: How Has the Sound of Music Changed Over Time?*
#
# **Machine learning question:** Using only how a track sounds (13 audio features), can a model predict which of four eras the track was released in, and which sound features make the difference? If music changed in consistent ways, a model should be able to tell the eras apart. The features it relies on then show **what** changed.
#
# **Type of model:** multi-class classification. The label is `era` (four groups of release years). The features are the audio measurements. The release year, track name and artist are **not** given to the model.
#
# > The data file used here has no popularity column, so a hit vs. not-hit model is not possible with it. The `era` column is the label that is available.
#
# ### How the model is tested
#
# - **Artist-separated test set.** Tracks by the same artist sound alike and come from the same period. If an artist appeared in both the training and the test data, the model could score well by recognising the artist instead of the sound of the era. Every artist is therefore placed in exactly one of three groups: training (70%), validation (10%) and test (20%). Validation is used to tune the model. The test set is used only once, for the final results.
# - **A baseline to beat:** always guessing the biggest era.
# - **Three models compared:** logistic regression, random forest and gradient boosting (LightGBM).
#
# ### Charts in this notebook
#
# | Figure | Chart type | Question it answers |
# |---|---|---|
# | 1 | Bar chart | Which model is best, and how much better than guessing? |
# | 2 | Bar chart | Which eras does the model recognise well? |
# | 3 | Bar chart | When it is wrong, how far off is it? |
# | 4 | Bar chart | Which sound features does the model rely on most? (feature importance) |
# | 5 | Bar chart | Which features push the model toward which era? (explainability, SHAP) |
# | 6, 7, 8 | Line charts | How does a feature's value change which era the model picks? (explainability, SHAP) |
# | 9, 10 | Bar charts | Why did the model place one older and one newer song in its era? (explainability, SHAP) |
# | 11 | Box plot | Is the model more confident when it is right? |
# | 12 | Line chart | Would more training data help? |
# | 13 | Violin plot | How well does the model's estimated release year separate the eras? |
# | 14 | Histogram | How much probability does the model give to the correct era? |
# | 15 | Area chart | In which years does the model make the most mistakes? |
# | 16 | Radar chart | What does the average sound of each era look like on the features the model relies on most? |
#
# This notebook **writes no files**. Charts are only shown on screen. To also save them as PNG images for slides, set `SAVE_FIGURES = True` in the first code cell.
#
# **To run it:** `pip install pandas pyarrow scikit-learn lightgbm matplotlib`, put `model_data.parquet` next to the notebook (or set `DATA_PATH`), then choose Run All. It takes about 10 minutes.

# %% [markdown]
# ## 1. Setup and chart style

# %%
import os, textwrap, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, ParameterSampler
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, log_loss, confusion_matrix
try:
    from IPython.display import display
except ImportError:
    display = print
warnings.filterwarnings('ignore')
T0 = time.time()

SEED = 42
DATA_PATH = None         # None = look for model_data.parquet next to this notebook, then in data/. Or give the full path.
SAVE_FIGURES = False     # True = also save each chart as a PNG in the folder below (the environment variable SAVE_FIGURES=1 does the same)
FIG_DIR = 'figures'
EXPLAIN_TRACK = None     # Optional: a song title from the test set to explain in Figure 10, e.g. 'Hey Ya!'. None = pick one automatically.
SAVE_FIGURES = SAVE_FIGURES or os.environ.get('SAVE_FIGURES') == '1'

# %%
# Chart style: colour-blind-safe colours, plain-language labels
INK, INK2, GRID, AXIS, GREY = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#9a9a9a'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
ERA_COLORS = ['#84b9f3', '#338ced', '#1b64be', '#0e3d7e']      # one blue ramp: lightest = oldest era, darkest = newest era
BASE = 'Always guess the biggest era'
MODEL_COLORS = {BASE: GREY, 'Logistic regression': AQUA, 'Random forest': ORANGE, 'Gradient boosting': BLUE}

plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 200, 'font.size': 11, 'text.color': INK,
    'axes.titlesize': 11.5, 'axes.titleweight': 'normal', 'axes.titlelocation': 'left', 'axes.titlecolor': INK,
    'axes.labelcolor': INK2, 'axes.edgecolor': AXIS, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'lines.linewidth': 2.4, 'legend.frameon': False,
})

NICE = {'danceability': 'Danceability', 'energy': 'Energy', 'loudness': 'Loudness', 'speechiness': 'Spoken words',
        'acousticness': 'Acoustic sound', 'instrumentalness': 'No vocals', 'liveness': 'Live sound',
        'valence': 'Positive mood (valence)', 'tempo': 'Tempo (speed)', 'duration_ms': 'Song length',
        'key': 'Musical key', 'mode': 'Major or minor key', 'time_signature': 'Beats per bar'}
AXIS_LABEL = {'loudness': 'Loudness in dB (closer to 0 = louder)', 'tempo': 'Tempo in beats per minute',
              'duration_ms': 'Song length in minutes'}

pct = PercentFormatter(1.0, decimals=0)
fig_count = 0

def finish(fig, title, subtitle, name):
    """Adds a plain-language headline and a short explanation above the chart, then shows (and optionally saves) it."""
    global fig_count
    fig_count += 1
    W, H = fig.get_size_inches()
    t = textwrap.fill(title, int(W * 7.4))
    s = textwrap.fill(subtitle, int(W * 11.5))
    t_in, s_in = 0.29 * (t.count('\n') + 1), 0.205 * (s.count('\n') + 1)
    top_in = 0.15 + t_in + 0.07 + s_in + 0.15
    fig.tight_layout(rect=(0, 0, 1, 1 - top_in / H))
    fig.text(0.008, 1 - 0.15 / H, t, ha='left', va='top', fontsize=15, fontweight='bold', color=INK, linespacing=1.15)
    fig.text(0.008, 1 - (0.15 + t_in + 0.07) / H, s, ha='left', va='top', fontsize=10.5, color=INK2, linespacing=1.3)
    if SAVE_FIGURES:
        os.makedirs(FIG_DIR, exist_ok=True)
        fig.savefig(f'{FIG_DIR}/figure_{fig_count:02d}_{name}.png', bbox_inches='tight', facecolor='white')
    plt.show()


# %% [markdown]
# ## 2. Data

# %%
def find_data():
    for p in (DATA_PATH, os.environ.get('DATA_PATH'), 'model_data.parquet', 'data/model_data.parquet'):
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError('Could not find model_data.parquet. Put it next to this notebook or set DATA_PATH in the setup cell.')

raw = pd.read_parquet(find_data())
FEATS = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness',
         'valence', 'tempo', 'duration_ms', 'key', 'mode', 'time_signature']
absent = [c for c in FEATS + ['era', 'year', 'artist_id', 'name'] if c not in raw.columns]
assert not absent, f'These columns are missing from the file: {absent}'
print(f'{len(raw):,} tracks, {raw["artist_id"].nunique():,} artists, {len(FEATS)} sound features')

era_tbl = raw.groupby('era')['year'].agg(first_year='min', last_year='max', tracks='size')
era_tbl['share of tracks'] = (era_tbl['tracks'] / len(raw) * 100).round(1).astype(str) + '%'
ERA_IDS = sorted(era_tbl.index)
ERA = {e: f'{r.first_year}–{str(r.last_year)[-2:]}' for e, r in era_tbl.iterrows()}   # e.g. 1960-79
ERA_LIST = [ERA[e] for e in ERA_IDS]
display(era_tbl)

miss = raw[FEATS].isna().sum()
print('\nMissing values:', ', '.join(f'{c} ({n})' for c, n in miss[miss > 0].items()) or 'none',
      '→ handled inside each model (gradient boosting reads them directly, the other two fill in the median).')

X = raw[FEATS].astype('float32')
y = raw['era'].astype(int).values
groups = raw['artist_id'].values

# %% [markdown]
# The label `era` is made from the release year, so `year` is **not** used as a feature. Using it would let the model read the answer.

# %% [markdown]
# ## 3. Split the artists into training, validation and test groups

# %%
idx_fit, idx_test = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED).split(X, y, groups))
a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED).split(X.iloc[idx_fit], y[idx_fit], groups[idx_fit]))
idx_train, idx_val = idx_fit[a], idx_fit[b]

X_train, y_train = X.iloc[idx_train], y[idx_train]
X_val,   y_val   = X.iloc[idx_val],   y[idx_val]
X_test,  y_test  = X.iloc[idx_test],  y[idx_test]

overlap = (set(groups[idx_train]) & set(groups[idx_test])) | (set(groups[idx_train]) & set(groups[idx_val])) | (set(groups[idx_val]) & set(groups[idx_test]))
assert not overlap, 'An artist appears in more than one group'
print(f'Training: {len(idx_train):,} tracks | Validation: {len(idx_val):,} | Test: {len(idx_test):,} | artists shared between groups: {len(overlap)}')
print('Share of each era in the test set:', {ERA[e]: f'{(y_test == e).mean():.0%}' for e in ERA_IDS})

# %% [markdown]
# ## 4. Train the models
#
# | Model | What it does |
# |---|---|
# | **Always guess the biggest era** | Ignores the sound and always answers with the era that has the most training tracks. Any useful model must beat it. |
# | **Logistic regression** | Gives each feature one weight per era and adds them up. It can only capture straight-line effects. |
# | **Random forest** | Builds many decision trees on random parts of the data and lets them vote. It can capture curved effects and combinations of features. |
# | **Gradient boosting (LightGBM)** | Builds decision trees one after another, where each new tree corrects the mistakes of the trees before it. It is usually the most accurate on this kind of table data. |
#
# The gradient boosting model is tuned on the validation set: six random settings are tried, and the one with the lowest validation log loss is kept. Log loss measures how much probability the model gave to the correct era, so it rewards confident correct answers and penalises confident wrong ones. The number of trees is chosen automatically by stopping when the validation score stops improving.

# %%
class_share = np.bincount(y_train, minlength=len(ERA_IDS)) / len(y_train)
biggest_era = int(class_share.argmax())

def make_lgb(params, n_estimators=2000):
    return lgb.LGBMClassifier(objective='multiclass', n_estimators=n_estimators, subsample=0.8, subsample_freq=1,
                              random_state=SEED, n_jobs=-1, verbose=-1, **params)

def fit_lgb(params, Xa, ya):
    m = make_lgb(params)
    m.fit(Xa, ya, eval_set=[(X_val, y_val)], eval_metric='multi_logloss', callbacks=[lgb.early_stopping(30, verbose=False)])
    return m

t = time.time()
lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=500)).fit(X_train, y_train)
print(f'Logistic regression trained in {time.time() - t:.0f}s')

t = time.time()
rf = make_pipeline(SimpleImputer(strategy='median'),
                   RandomForestClassifier(n_estimators=100, min_samples_leaf=10, max_features='sqrt', n_jobs=-1, random_state=SEED)).fit(X_train, y_train)
print(f'Random forest trained in {time.time() - t:.0f}s')

# Tune the gradient boosting model: 6 random settings on a 120,000-track sample of the training data, scored on the validation set
t = time.time()
rng = np.random.RandomState(SEED)
sub = rng.choice(len(X_train), size=min(120_000, len(X_train)), replace=False)
space = {'num_leaves': [31, 63, 127, 255], 'learning_rate': [0.08, 0.12], 'min_child_samples': [20, 50, 100, 200],
         'colsample_bytree': [0.6, 0.8, 1.0], 'reg_lambda': [0, 1, 5, 10]}
trials = []
for params in ParameterSampler(space, n_iter=6, random_state=SEED):
    m = fit_lgb(params, X_train.iloc[sub], y_train[sub])
    trials.append({**params, 'trees': m.best_iteration_, 'validation log loss': m.best_score_['valid_0']['multi_logloss']})
trials = pd.DataFrame(trials).sort_values('validation log loss').reset_index(drop=True)
display(trials.round(4))
best_params = {k: (int(trials.loc[0, k]) if k in ('num_leaves', 'min_child_samples') else float(trials.loc[0, k])) for k in space}

gb = fit_lgb(best_params, X_train, y_train)      # final model: all training tracks, trees chosen on the validation set
ROUNDS = gb.best_iteration_
print(f'Gradient boosting tuned and trained in {time.time() - t:.0f}s, using {ROUNDS} trees. Settings: {best_params}')


# %%
def score_row(name, proba, y_true):
    pred = proba.argmax(axis=1)
    return {'Model': name, 'Accuracy': accuracy_score(y_true, pred), 'Macro F1': f1_score(y_true, pred, average='macro'),
            'Within one era': float((np.abs(pred - y_true) <= 1).mean()), 'Log loss': log_loss(y_true, proba, labels=ERA_IDS)}

models = {'Logistic regression': lr, 'Random forest': rf, 'Gradient boosting': gb}
probs_val = {BASE: np.tile(class_share, (len(y_val), 1))}
probs_test = {BASE: np.tile(class_share, (len(y_test), 1))}
for name, m in models.items():
    probs_val[name] = m.predict_proba(X_val)
    probs_test[name] = m.predict_proba(X_test)

val_ll = pd.Series({n: score_row(n, p, y_val)['Log loss'] for n, p in probs_val.items()})
best_name = val_ll.drop(BASE).idxmin()                # chosen on the validation set, not on the test set

res = pd.DataFrame([score_row(n, p, y_test) for n, p in probs_test.items()]).set_index('Model')
res.insert(0, 'Chosen on validation?', ['best' if n == best_name else '' for n in res.index])
display(res.round(3))
print(f'Best model (lowest validation log loss): {best_name}')

best = models[best_name]
p_best = probs_test[best_name]
pred = p_best.argmax(axis=1)
acc = res.loc[best_name, 'Accuracy']
base_acc = res.loc[BASE, 'Accuracy']

# %% [markdown]
# ## 5. Figure 1: Which model is best, and how much better than guessing?
#
# Accuracy is the share of test songs that the model places in the correct era. The grey bar is what always answering with the biggest era achieves. All numbers come from the test set, which contains only artists the model never saw during training or tuning.

# %%
order = [BASE, 'Logistic regression', 'Random forest', 'Gradient boosting']
vals = [res.loc[n, 'Accuracy'] for n in order]
fig, ax = plt.subplots(figsize=(9.5, 5.6))
bars = ax.bar(range(len(order)), vals, color=[MODEL_COLORS[n] for n in order], width=0.55)
for i, v in enumerate(vals):
    ax.text(i, v + 0.012, f'{v:.0%}', ha='center', va='bottom', fontsize=13, fontweight='bold', color=INK)
ax.set_xticks(range(len(order)))
ax.set_xticklabels([textwrap.fill(n, 16) for n in order])
ax.set(ylim=(0, max(vals) + 0.12), ylabel='Songs placed in the correct era')
ax.yaxis.set_major_formatter(pct); ax.grid(axis='x', visible=False)
finish(fig, f'The best model places {acc:.0%} of new songs in the right era; always guessing the biggest era gets {base_acc:.0%}',
       'Each bar is the share of test songs given the correct era. Test songs come only from artists the model never saw while learning.',
       'model_comparison')

# %% [markdown]
# ## 6. Figure 2: Which eras does the model recognise well?
#
# Each bar is one era. It shows the share of that era's test songs that the model placed in the correct era. Under each era is the wrong era the model chose most often for those songs.

# %%
cm = confusion_matrix(y_test, pred, labels=ERA_IDS)
recall = cm.diagonal() / cm.sum(axis=1)
labels = []
for i, e in enumerate(ERA_IDS):
    off = cm[i].copy(); off[i] = 0
    j = int(off.argmax())
    labels.append(f'{ERA[e]}\nmost often mistaken\nfor {ERA[ERA_IDS[j]]} ({off[j] / cm[i].sum():.0%})')
fig, ax = plt.subplots(figsize=(9.5, 5.8))
ax.bar(range(len(ERA_IDS)), recall, color=ERA_COLORS, width=0.55)
for i, v in enumerate(recall):
    ax.text(i, v + 0.012, f'{v:.0%}', ha='center', va='bottom', fontsize=13, fontweight='bold', color=INK,
            bbox=dict(facecolor='white', edgecolor='none', pad=1.5), zorder=5)
ax.axhline(acc, ls='--', lw=1.6, color=GREY)
ax.text(1, acc + 0.012, f'All eras together: {acc:.0%}', ha='center', va='bottom', fontsize=10.5, color=INK2)
ax.set_xticks(range(len(ERA_IDS))); ax.set_xticklabels(labels)
ax.set(ylim=(0, 1.05), ylabel='Songs of this era placed in the correct era')
ax.yaxis.set_major_formatter(pct); ax.grid(axis='x', visible=False)
best_e, worst_e = int(recall.argmax()), int(recall.argmin())
finish(fig, f'{ERA[ERA_IDS[best_e]]} songs are the easiest to recognise ({recall[best_e]:.0%} correct); {ERA[ERA_IDS[worst_e]]} songs are the hardest ({recall[worst_e]:.0%})',
       'The dashed line is the overall accuracy. A lower bar means the sound of that era overlaps more with the sound of its neighbouring eras.',
       'accuracy_by_era')


# %% [markdown]
# ## 7. Figure 3: When the model is wrong, how far off is it?
#
# The eras are in time order, so a wrong answer can be one era away (the next one over) or further. Each group of bars shows the share of test songs in that situation, for the model and for always guessing the biggest era.

# %%
def gap_shares(p, yt):
    d = np.abs(p - yt)
    return [(d == 0).mean(), (d == 1).mean(), (d >= 2).mean()]

g_model = gap_shares(pred, y_test)
g_base = gap_shares(np.full_like(y_test, biggest_era), y_test)
cats = ['Right era', 'One era away', 'Two or more\neras away']
x = np.arange(3); w = 0.36
fig, ax = plt.subplots(figsize=(9.5, 5.4))
ax.bar(x - w / 2 - 0.01, g_model, w, color=BLUE, label=f'{best_name} model')
ax.bar(x + w / 2 + 0.01, g_base, w, color=GREY, label=BASE)
for i in range(3):
    ax.text(x[i] - w / 2 - 0.01, g_model[i] + 0.01, f'{g_model[i]:.0%}', ha='center', va='bottom', fontsize=12, fontweight='bold', color=INK)
    ax.text(x[i] + w / 2 + 0.01, g_base[i] + 0.01, f'{g_base[i]:.0%}', ha='center', va='bottom', fontsize=12, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(cats)
ax.set(ylim=(0, max(g_model + g_base) + 0.1), ylabel='Share of test songs')
ax.yaxis.set_major_formatter(pct); ax.grid(axis='x', visible=False)
ax.legend(loc='upper right')
finish(fig, f'The model puts {g_model[0]:.0%} of songs in the right era and {g_model[0] + g_model[1]:.0%} within one era of the right one',
       'Eras are in time order, so a mistake of one era means the song was placed in the era just before or just after the true one.',
       'how_far_off')

# %% [markdown]
# ## 8. Figure 4: Which sound features does the model rely on most? (feature importance)
#
# This uses **permutation importance**. For one feature at a time, its values are shuffled randomly among the test songs, which breaks the link between that feature and the era. The model's accuracy is then measured again. If accuracy falls a lot, the model depends on that feature. If it barely changes, the model does not need it.
#
# Features that are related to each other (for example loudness and energy) can share credit, so a related feature can look less important than it would on its own.

# %%
t = time.time()
N_REPEATS = 3
samp = np.random.RandomState(SEED).choice(len(X_test), size=min(15_000, len(X_test)), replace=False)
pi = permutation_importance(best, X_test.iloc[samp], y_test[samp], scoring='accuracy', n_repeats=N_REPEATS, random_state=SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False)
imp_sd = pd.Series(pi.importances_std, index=FEATS)[imp.index]
print(f'Permutation importance computed in {time.time() - t:.0f}s')

fig, ax = plt.subplots(figsize=(9.5, 6.4))
pos = np.arange(len(imp))[::-1]
ax.barh(pos, imp.values * 100, xerr=imp_sd.values * 100, color=BLUE, height=0.62, error_kw={'ecolor': INK2, 'elinewidth': 1.2, 'capsize': 3})
for p_, f_, v in zip(pos, imp.index, imp.values):
    shown = round(v * 100, 1) or 0.0          # avoids a '-0.0' label
    ax.text(max(v, 0) * 100 + imp_sd[f_] * 100 + 0.25, p_, f'{shown:.1f}', va='center', fontsize=11, color=INK)
ax.set_yticks(pos); ax.set_yticklabels([NICE[f] for f in imp.index])
ax.set(xlabel='Drop in accuracy when the feature is shuffled (percentage points)', xlim=(-0.2, (imp.values + imp_sd.values).max() * 100 * 1.12))
ax.grid(axis='y', visible=False); ax.grid(axis='x')
top_f = imp.index[0]
finish(fig, f'{NICE[top_f]} matters most: shuffling it lowers accuracy by {imp.iloc[0] * 100:.1f} percentage points',
       f'The three features the model relies on most are {NICE[imp.index[0]].lower()}, {NICE[imp.index[1]].lower()} and {NICE[imp.index[2]].lower()}. '
       f'Thin lines show the variation across {N_REPEATS} repeats.', 'permutation_importance')

# %% [markdown]
# ## 9. Explainability with SHAP
#
# **SHAP** splits one prediction into the contribution of each feature. For every song, the model gives each era a score. SHAP says how much each feature added to or subtracted from the score of each era. A positive value means the feature pushed the model **toward** that era. A negative value means it pushed **away** from it. Adding all contributions to the model's starting score gives exactly the model's final score.
#
# The SHAP values below come from LightGBM's built-in exact calculation for tree models. They are calculated for 10,000 randomly chosen test songs.

# %%
t = time.time()
N_SHAP = min(10_000, len(X_test))
s_idx = np.random.RandomState(SEED + 1).choice(len(X_test), size=N_SHAP, replace=False)
Xs = X_test.iloc[s_idx]
K, F = len(ERA_IDS), len(FEATS)
contrib = best.booster_.predict(Xs, pred_contrib=True).reshape(N_SHAP, K, F + 1)
sv = contrib[:, :, :F]                       # SHAP values: songs x eras x features
raw_scores = best.booster_.predict(Xs, raw_score=True)
gap = np.abs(contrib.sum(axis=2) - raw_scores).max()
print(f'SHAP computed in {time.time() - t:.0f}s. Check: contributions add up to the model scores (largest difference {gap:.1e}).')
assert gap < 1e-3

mean_abs = np.abs(sv).mean(axis=0)           # eras x features
overall = pd.Series(mean_abs.mean(axis=0), index=FEATS).sort_values(ascending=False)

# %% [markdown]
# ### Figure 5: Which features push the model toward which era?
#
# Each bar is the average size of a feature's push toward one era, across 10,000 test songs. A longer bar means the feature has more influence on that era's score. The chart shows the eight most influential features.

# %%
top8 = list(overall.index[:8])
fig, ax = plt.subplots(figsize=(9.5, 7.2))
h = 0.19
for c, e in enumerate(ERA_IDS):
    ys = np.arange(len(top8))[::-1] + (c - (K - 1) / 2) * h * -1
    ax.barh(ys, [mean_abs[c, FEATS.index(f)] for f in top8], height=h * 0.88, color=ERA_COLORS[c], label=ERA[e])
ax.set_yticks(np.arange(len(top8))[::-1]); ax.set_yticklabels([NICE[f] for f in top8])
ax.set(xlabel='Average size of the push toward the era (SHAP value)')
ax.grid(axis='y', visible=False); ax.grid(axis='x')
ax.legend(title='Pushes toward the era', loc='lower right')
finish(fig, f'{NICE[overall.index[0]]} and {NICE[overall.index[1]].lower()} have the biggest influence on which era the model picks',
       f'Average size of each feature\'s push toward each era (SHAP), over {N_SHAP:,} test songs. Features are ordered by their influence across all four eras.',
       'shap_by_era')


# %% [markdown]
# ### Figures 6, 7 and 8: How does the value of a feature change which era the model picks?
#
# Each chart takes one of the three most influential features that vary continuously. Test songs are sorted by that feature and split into 25 equal groups. For each group, the line shows the average SHAP push toward each era. Where a line is **above zero**, songs with those values are pushed toward that era. Where it is **below zero**, they are pushed away from it.
#
# Read each chart as a description of what the model learned. It does not prove that changing a feature would change a song's era.

# %%
def shap_curve(f, n_bins=25):
    j = FEATS.index(f)
    v = Xs.iloc[:, j].values
    ok = ~np.isnan(v)
    codes = pd.qcut(v[ok], n_bins, labels=False, duplicates='drop')
    xs_ = pd.Series(v[ok]).groupby(codes).mean().values
    ys_ = np.vstack([pd.Series(sv[ok, c, j]).groupby(codes).mean().values for c in range(K)])
    return xs_, ys_

continuous = [f for f in overall.index if f not in ('key', 'mode', 'time_signature')]
effects = {}
def effect_chart(f):
    xs_, ys_ = shap_curve(f)
    scale = 60000 if f == 'duration_ms' else 1
    k = max(2, len(xs_) // 5)
    change = ys_[:, -k:].mean(axis=1) - ys_[:, :k].mean(axis=1)      # how each era's push changes from low to high values
    gain_e, lose_e = int(change.argmax()), int(change.argmin())
    effects[f] = (ERA[ERA_IDS[gain_e]], ERA[ERA_IDS[lose_e]])
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for c, e in enumerate(ERA_IDS):
        ax.plot(xs_ / scale, ys_[c], color=ERA_COLORS[c], label=ERA[e])
    ax.axhline(0, color=INK2, lw=1.2)
    ax.set(xlabel=AXIS_LABEL.get(f, f'{NICE[f]} (scale 0 to 1)'), ylabel='Push toward the era (SHAP value)')
    ax.grid(axis='x', visible=False)
    ax.legend(title='Pushes toward the era', loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=4)
    n = NICE[f].lower()
    head = f'Higher {n} pushes the model toward {ERA[ERA_IDS[gain_e]]} and away from {ERA[ERA_IDS[lose_e]]}'
    finish(fig, head, 'Average push toward each era (SHAP) for 25 equal-sized groups of test songs, sorted by the feature. '
                      'Above zero = pushed toward that era, below zero = pushed away.', f'effect_{f}')

effect_chart(continuous[0])

# %%
effect_chart(continuous[1])

# %%
effect_chart(continuous[2])


# %% [markdown]
# ### Figures 9 and 10: Why did the model place these two songs in their era?
#
# The same method can explain a single song. Each bar is one feature of the song. Blue bars push the model **toward** the song's true era, orange bars push **away** from it. The label shows the song's value for the feature. The last bar adds up all the features not shown. Figure 9 explains an older song and Figure 10 a newer one.
#
# The songs are picked automatically from well-known titles that are in the test set and that the model placed correctly. To explain a different song, set `EXPLAIN_TRACK` in the first code cell to its title.

# %%
def fmt_value(f, v):
    if np.isnan(v): return 'missing'
    if f == 'loudness': return f'{v:.1f} dB'
    if f == 'tempo': return f'{v:.0f} BPM'
    if f == 'duration_ms': return f'{v / 60000:.1f} min'
    if f in ('key', 'time_signature'): return f'{v:.0f}'
    if f == 'mode': return 'major' if v == 1 else 'minor'
    return f'{v:.2f}'

test_meta = raw.iloc[idx_test][['name', 'year']].reset_index(drop=True)
correct = pred == y_test
conf_true = p_best[np.arange(len(y_test)), y_test]
CANDIDATES = [('Take Five', 1959), ('Johnny B. Goode', 1958), ('Great Balls of Fire', 1957), ('Love Me Tender', 1956), ('Long Tall Sally', 1956),
              ('Billie Jean', 1982), ('Smells Like Teen Spirit', 1991), ('Hey Jude', 1968), ('Like a Rolling Stone', 1965),
              ('Take On Me', 1985), ('Hey Ya!', 2003), ('Rolling in the Deep', 2010), ('Blinding Lights', 2020),
              ('Purple Rain', 1984), ('Creep', 1992), ('Respect', 1967), ('Johnny B. Goode', 1958), ('Crazy in Love', 2003),
              ('Mr. Brightside', 2004), ('Imagine', 1971), ('Shape of You', 2017), ('Lose Yourself', 2002), ('Come Together', 1969)]

def pick_example(era_id):
    """A well-known song of this era that is in the test set and was placed correctly; otherwise a typical correct song."""
    for title, yr in CANDIDATES:
        mask = ((test_meta['name'].str.lower() == title.lower()) & test_meta['year'].between(yr - 1, yr + 1)).values & (y_test == era_id) & correct
        hit = np.where(mask)[0]
        if len(hit): return int(hit[0])
    ok = np.where((y_test == era_id) & correct)[0]
    return int(ok[np.argsort(np.abs(conf_true[ok] - np.median(conf_true[ok])))[0]])

def explain_song(i, name, n_show=8):
    e = int(y_test[i]); c = ERA_IDS.index(e)
    row = best.booster_.predict(X_test.iloc[[i]], pred_contrib=True).reshape(K, F + 1)[c, :F]
    order_ = np.argsort(-np.abs(row))
    show, rest = order_[:n_show], order_[n_show:]
    labels = [f'{NICE[FEATS[j]]} = {fmt_value(FEATS[j], X_test.iloc[i, j])}' for j in show] + ['All other features']
    vals = list(row[show]) + [row[rest].sum()]
    pos = np.arange(len(vals))[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    ax.barh(pos, vals, color=[BLUE if v >= 0 else ORANGE for v in vals], height=0.62)
    span = max(abs(v) for v in vals)
    for p_, v in zip(pos, vals):
        ax.text(v + (0.03 * span if v >= 0 else -0.03 * span), p_, f'{v:+.2f}', va='center', ha='left' if v >= 0 else 'right', fontsize=10.5, color=INK)
    ax.axvline(0, color=INK2, lw=1.2)
    ax.set_yticks(pos); ax.set_yticklabels(labels)
    ax.set_xlim(-span * 1.3, span * 1.3)
    ax.set(xlabel=f'Push toward {ERA[e]} (SHAP value)')
    ax.grid(axis='y', visible=False); ax.grid(axis='x')
    top_up = [NICE[FEATS[j]].lower() for j in order_ if row[j] > 0][:2]
    finish(fig, f'Why the model placed “{test_meta.loc[i, "name"]}” ({test_meta.loc[i, "year"]}) in {ERA[e]}',
           f'The model gave this era {conf_true[i]:.0%} probability. Blue bars pushed toward {ERA[e]}, orange bars pushed away. '
           f'The strongest push toward this era came from {" and ".join(top_up)}.', name)

if EXPLAIN_TRACK:
    ids = test_meta.index[test_meta['name'].str.lower() == EXPLAIN_TRACK.lower()]
    assert len(ids), f'"{EXPLAIN_TRACK}" is not in the test set (the test set holds a random 20% of artists)'
    explain_song(int(ids[0]), 'explain_song')
else:
    explain_song(pick_example(ERA_IDS[0]), 'older_song')

# %%
if not EXPLAIN_TRACK:
    explain_song(pick_example(ERA_IDS[-1]), 'newer_song')

# %% [markdown]
# ## 10. Figure 11: Is the model more confident when it is right?
#
# For every test song the model gives a probability to each era. Its confidence is the probability of the era it picks. If the model is useful, its confidence should be higher on songs it gets right than on songs it gets wrong. The box covers the middle half of the songs, the line inside is the median, and the whiskers show the typical range.

# %%
conf = p_best.max(axis=1)
data = [conf[correct], conf[~correct]]
fig, ax = plt.subplots(figsize=(9.5, 5.4))
bp = ax.boxplot(data, widths=0.45, patch_artist=True, showfliers=False,
                medianprops={'color': INK, 'linewidth': 2.2}, whiskerprops={'color': INK2}, capprops={'color': INK2})
for patch, col in zip(bp['boxes'], (BLUE, ORANGE)):
    patch.set_facecolor(col); patch.set_edgecolor(col); patch.set_alpha(0.85)
for i, d_ in enumerate(data, start=1):
    m_ = np.median(d_)
    ax.text(i + 0.3, m_, f'median {m_:.0%}', va='center', fontsize=11.5, color=INK)
ax.set_xticks([1, 2]); ax.set_xticklabels([f'Songs placed in the right era\n({correct.mean():.0%} of songs)', f'Songs placed in the wrong era\n({(~correct).mean():.0%} of songs)'])
ax.set(ylim=(0, 1.02), xlim=(0.4, 2.8), ylabel='Model\'s confidence in its answer')
ax.yaxis.set_major_formatter(pct); ax.grid(axis='x', visible=False)
finish(fig, f'The model is more confident when it is right: median {np.median(data[0]):.0%} compared with {np.median(data[1]):.0%} when it is wrong',
       'Confidence is the probability the model gives to the era it picked. A gap between the two boxes means the model\'s confidence is a useful warning sign.',
       'confidence')

# %% [markdown]
# ## 11. Figure 12: Would more training data help?
#
# The gradient boosting model is trained again on 5%, 10%, 25%, 50% and 100% of the training tracks. For each size, accuracy is measured on the training tracks and on the test set. If the test line is still rising at 100%, more data would likely help. If it has flattened, the limit is in the features, not the amount of data. A large gap between the two lines means the model is memorising training songs.

# %%
t = time.time()
rng_lc = np.random.RandomState(SEED + 2)
lc = []
for s in [0.05, 0.10, 0.25, 0.50, 1.0]:
    if s == 1.0:
        m = gb; ii = rng_lc.choice(len(X_train), size=30_000, replace=False)
    else:
        ii = rng_lc.choice(len(X_train), size=int(len(X_train) * s), replace=False)
        m = fit_lgb(best_params, X_train.iloc[ii], y_train[ii])
        ii = ii[:30_000]
    lc.append({'tracks': int(len(X_train) * s), 'Test songs': accuracy_score(y_test, m.predict(X_test)),
               'Training songs': accuracy_score(y_train[ii], m.predict(X_train.iloc[ii]))})
lc = pd.DataFrame(lc)
print(f'Learning curve computed in {time.time() - t:.0f}s')
display(lc.round(3))

fig, ax = plt.subplots(figsize=(9.5, 5.6))
ax.plot(lc['tracks'], lc['Test songs'], color=BLUE, label='Test songs (new artists)')
ax.plot(lc['tracks'], lc['Training songs'], color=GREY, ls='--', label='Training songs')
ax.annotate(f'{lc["Test songs"].iloc[-1]:.0%}', (lc['tracks'].iloc[-1], lc['Test songs'].iloc[-1]), xytext=(8, 0), textcoords='offset points', fontsize=11, color=BLUE, va='center')
ax.annotate(f'{lc["Training songs"].iloc[-1]:.0%}', (lc['tracks'].iloc[-1], lc['Training songs'].iloc[-1]), xytext=(8, 0), textcoords='offset points', fontsize=11, color=INK2, va='center')
ax.annotate(f'{lc["Test songs"].iloc[0]:.0%}', (lc['tracks'].iloc[0], lc['Test songs'].iloc[0]), xytext=(0, -18), textcoords='offset points', ha='center', fontsize=11, color=BLUE)
ax.set_xscale('log')
ax.set_xticks(lc['tracks']); ax.set_xticklabels([f'{n / 1000:.0f}K' for n in lc['tracks']]); ax.minorticks_off()
ax.set(xlabel='Number of training songs', ylabel='Accuracy')
ax.yaxis.set_major_formatter(pct); ax.grid(axis='x', visible=False)
ax.set_ylim(min(lc['Test songs']) - 0.08, max(lc['Training songs']) + 0.05)
ax.set_xlim(lc['tracks'].iloc[0] * 0.8, lc['tracks'].iloc[-1] * 1.35)
ax.legend(loc='lower right')
gain_last = lc['Test songs'].iloc[-1] - lc['Test songs'].iloc[-3]
finish(fig, f'Going from {lc["tracks"].iloc[-3] / 1000:.0f}K to {lc["tracks"].iloc[-1] / 1000:.0f}K training songs {"raises" if gain_last >= 0 else "lowers"} test accuracy by {abs(gain_last) * 100:.1f} percentage points',
       f'Accuracy on new artists is measured at five training sizes. The gap to training accuracy ({(lc["Training songs"].iloc[-1] - lc["Test songs"].iloc[-1]) * 100:.0f} points at the largest size) shows the model fits its training songs more closely than new ones. A flatter test line means more data adds less.',
       'learning_curve')

# %% [markdown]
# ## 12. More views of the model's results
#
# ### Figure 13: How well does the model's estimated release year separate the eras?
#
# The model gives a probability to each of the four eras. Weighting the typical year of each era by those probabilities gives an **estimated release year** for every test song. A violin plot shows, for each true era, how the estimated years of its songs are spread: the shape is wider where more songs fall, and the line inside is the median. If the model separates the eras well, the shapes should sit at clearly different heights, in time order.

# %%
era_year = raw.iloc[idx_train].groupby('era')['year'].mean()
est_year = p_best @ np.array([era_year[e] for e in ERA_IDS])
parts = [est_year[y_test == e] for e in ERA_IDS]
meds = [float(np.median(p_)) for p_ in parts]

fig, ax = plt.subplots(figsize=(9.5, 5.8))
vp = ax.violinplot(parts, positions=range(K), widths=0.85, showmedians=True, showextrema=False)
for body, col in zip(vp['bodies'], ERA_COLORS):
    body.set_facecolor(col); body.set_edgecolor(col); body.set_alpha(0.92)
vp['cmedians'].set_color(INK); vp['cmedians'].set_linewidth(2.4)
ax.set_xticks(range(K))
ax.set_xticklabels([f'{ERA[e]}\nmedian estimate: {m_:.0f}' for e, m_ in zip(ERA_IDS, meds)])
ax.set(ylabel="Model's estimated release year", xlabel='True era of the song')
ax.grid(axis='x', visible=False)
finish(fig, f'The model\'s estimated release year rises from {meds[0]:.0f} for {ERA[ERA_IDS[0]]} songs to {meds[-1]:.0f} for {ERA[ERA_IDS[-1]]} songs',
       'Each shape shows the estimated release years of the test songs from one era (wider = more songs). The estimate averages the typical year of each era, '
       'weighted by the probability the model gives that era. The black line is the median.', 'estimated_year')

# %% [markdown]
# ### Figure 14: How much probability does the model give to the correct era?
#
# For every test song, the model's probability for the **true** era is recorded. The histogram shows how many songs fall in each probability range. Songs on the right are ones where the model was confident and correct. Songs on the far left are ones where the model considered the true era very unlikely.

# %%
from matplotlib.patches import Patch
p_true = p_best[np.arange(len(y_test)), y_test]
hi, lo = float((p_true >= 0.5).mean()), float((p_true < 0.25).mean())
fig, ax = plt.subplots(figsize=(9.5, 5.4))
n_, edges_, patches_ = ax.hist(p_true, bins=np.linspace(0, 1, 21), weights=np.full(len(p_true), 1 / len(p_true)), edgecolor='white', linewidth=1.5)
for left, patch in zip(edges_[:-1], patches_):
    patch.set_facecolor(BLUE if left >= 0.5 - 1e-9 else GREY)
ax.set(xlabel='Probability the model gives to the correct era', ylabel='Share of test songs')
ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct); ax.grid(axis='x', visible=False)
ax.legend(handles=[Patch(color=BLUE, label=f'Correct era given 50% or more ({hi:.0%} of songs)'),
                   Patch(color=GREY, label=f'Correct era given less than 50% ({1 - hi:.0%} of songs)')],
          loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, columnspacing=2.0)
finish(fig, f'For {hi:.0%} of songs the model gives the correct era a probability of 50% or more; for {lo:.0%} it gives less than 25%',
       'Each bar is the share of test songs for which the model gave the true era a probability in that range. '
       'Bars on the right are confident and correct. Bars on the far left are songs where the model ruled out the true era.', 'probability_histogram')

# %% [markdown]
# ### Figure 15: In which years does the model make the most mistakes?
#
# The eras are cut at fixed years, so a song released just before or after a cut is hard to place by definition: its sound is very close to songs on the other side. The area chart shows the share of test songs placed in the correct era for each release year. Dashed lines mark where one era ends and the next begins.

# %%
yr = raw.iloc[idx_test]['year'].values
by_year = pd.DataFrame({'year': yr, 'ok': correct.astype(float)}).groupby('year')['ok'].agg(['mean', 'size'])
by_year = by_year[by_year['size'] >= 100]
smooth = by_year['mean'].rolling(3, center=True, min_periods=1).mean()
bounds = [int(era_tbl.loc[e, 'first_year']) for e in ERA_IDS[1:]]

fig, ax = plt.subplots(figsize=(10.5, 5.6))
ax.fill_between(smooth.index, smooth.values, color=BLUE, alpha=0.22, lw=0)
ax.plot(smooth.index, smooth.values, color=BLUE)
for b_ in bounds:
    ax.axvline(b_ - 0.5, color=INK2, ls='--', lw=1.3)
edges_y = [smooth.index.min()] + [b_ - 0.5 for b_ in bounds] + [smooth.index.max()]
for i, e in enumerate(ERA_IDS):
    ax.text((edges_y[i] + edges_y[i + 1]) / 2, 1.025, ERA[e], ha='center', va='bottom', fontsize=10.5, color=INK2)
ax.set(ylim=(0, 1.0), xlim=(smooth.index.min(), smooth.index.max()), xlabel='Release year', ylabel='Songs placed in the correct era')
ax.yaxis.set_major_formatter(pct); ax.grid(axis='x', visible=False)

dist = np.min([np.abs(yr - (b_ - 0.5)) for b_ in bounds], axis=0)
near = dist <= 3
near_acc, far_acc = float(correct[near].mean()), float(correct[~near].mean())
if near_acc < far_acc:
    head = f'Songs released within 3 years of an era boundary are placed correctly {near_acc:.0%} of the time, against {far_acc:.0%} for the rest'
else:
    head = f'Accuracy is similar near era boundaries ({near_acc:.0%}) and elsewhere ({far_acc:.0%})'
finish(fig, head, f'Share of test songs placed in the correct era for each release year (3-year moving average; years with fewer than 100 test songs are left out, so the chart starts in {smooth.index.min()}). '
                  'Dashed lines mark where one era ends and the next begins.', 'accuracy_by_year')

# %% [markdown]
# ### Figure 16: What does the average sound of each era look like?
#
# The six features the model relies on most (by SHAP) are placed around a radar chart. For each feature, every training song is ranked from lowest (0%) to highest (100%) among all songs. Each shape shows the **average rank** of one era's songs. The 50% ring is a typical song. A shape that reaches further out on a corner means that era's songs have higher values of that feature than most songs, and a shape that stays near the centre means lower values.

# %%
feats_r = list(overall.index[:6])
ranks = X_train[feats_r].rank(pct=True)
prof = np.vstack([ranks[y_train == e].mean().values for e in ERA_IDS])        # eras x features
angles = np.linspace(0, 2 * np.pi, len(feats_r), endpoint=False)
ang = np.r_[angles, angles[:1]]

fig = plt.figure(figsize=(9, 8.6))
ax = fig.add_subplot(111, polar=True)
for c, e in enumerate(ERA_IDS):
    v = np.r_[prof[c], prof[c][:1]]
    ax.plot(ang, v, color=ERA_COLORS[c], label=ERA[e])
    ax.fill(ang, v, color=ERA_COLORS[c], alpha=0.10)
ax.set_xticks(angles); ax.set_xticklabels([NICE[f] for f in feats_r], fontsize=11.5, color=INK)
ax.set_ylim(0, 1); ax.set_yticks([0.25, 0.5, 0.75]); ax.set_yticklabels(['25%', '50%', '75%'], fontsize=9, color=INK2)
ax.set_rlabel_position(30)
ax.grid(True, color=GRID); ax.spines['polar'].set_color(AXIS)
ax.legend(title='Era', loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=4)

d_ = prof[-1] - prof[0]
up_i, down_i = int(d_.argmax()), int(d_.argmin())
if d_[up_i] > 0 and d_[down_i] < 0:
    head = f'From {ERA[ERA_IDS[0]]} to {ERA[ERA_IDS[-1]]}, {NICE[feats_r[up_i]].lower()} rose the most and {NICE[feats_r[down_i]].lower()} fell the most'
else:
    head = f'From {ERA[ERA_IDS[0]]} to {ERA[ERA_IDS[-1]]}, {NICE[feats_r[int(np.abs(d_).argmax())]].lower()} changed the most'
finish(fig, head, 'Each corner is one of the six features the model relies on most. Distance from the centre is the average rank of the era\'s songs on that feature '
                  '(0% = lowest of all songs, 100% = highest). The 50% ring is a typical song.', 'sound_profile_radar')

# %% [markdown]
# ## 13. Checks on the method

# %%
t = time.time()
# (a) How stable is the result? 5-fold cross-validation, with each artist kept in one fold only, on a 150,000-track sample
cv_idx = np.random.RandomState(SEED + 3).choice(idx_fit, size=min(150_000, len(idx_fit)), replace=False)
Xc, yc, gc = X.iloc[cv_idx], y[cv_idx], groups[cv_idx]
cv_acc = []
for tr_, te_ in GroupKFold(n_splits=5).split(Xc, yc, gc):
    m = make_lgb(best_params, n_estimators=ROUNDS).fit(Xc.iloc[tr_], yc[tr_])
    cv_acc.append(accuracy_score(yc[te_], m.predict(Xc.iloc[te_])))
cv_acc = np.array(cv_acc)

# (b) What would a random split (artists in both training and test data) have reported?
perm = np.random.RandomState(SEED + 4).permutation(len(X))
r_test, r_train = perm[:len(idx_test)], perm[len(idx_test):len(idx_test) + len(idx_train)]
m = make_lgb(best_params, n_estimators=ROUNDS).fit(X.iloc[r_train], y[r_train])
random_split_acc = accuracy_score(y[r_test], m.predict(X.iloc[r_test]))
print(f'(a) 5-fold artist-separated cross-validation on {len(cv_idx):,} tracks: accuracy {cv_acc.mean():.1%} ± {cv_acc.std():.1%} (range {cv_acc.min():.1%} to {cv_acc.max():.1%})')
print(f'(b) Same model with a random split: {random_split_acc:.1%} vs {acc:.1%} with the artist-separated split. '
      f'Mixing artists across training and test data would overstate accuracy by {(random_split_acc - acc) * 100:.1f} points.')
print(f'Done in {time.time() - t:.0f}s')

# %% [markdown]
# ## 14. Key results (calculated from the numbers above)

# %%
print(f'1. Sound alone identifies the era. The {best_name.lower()} model places {acc:.0%} of songs from unseen artists in the right era, '
      f'compared with {base_acc:.0%} for always guessing the biggest era. Within one era: {g_model[0] + g_model[1]:.0%}.')
print(f'2. The eras blend into each other. {ERA[ERA_IDS[best_e]]} songs are recognised best ({recall[best_e]:.0%}) and {ERA[ERA_IDS[worst_e]]} songs worst ({recall[worst_e]:.0%}). '
      f'Only {g_model[2]:.0%} of songs are placed two or more eras away, which fits a gradual change in sound.')
print(f'3. What changed most: {NICE[overall.index[0]].lower()}, {NICE[overall.index[1]].lower()} and {NICE[overall.index[2]].lower()} have the biggest influence in SHAP, '
      f'and {NICE[imp.index[0]].lower()}, {NICE[imp.index[1]].lower()} and {NICE[imp.index[2]].lower()} cause the biggest accuracy drops when shuffled.')
for f in list(effects)[:3]:
    gain, lose = effects[f]
    print(f'   - {NICE[f]}: higher values push toward {gain} and away from {lose}.')
print(f'4. The result is stable. Across 5 artist-separated folds accuracy was {cv_acc.mean():.0%} ± {cv_acc.std():.1%}. '
      f'A random split would have reported {random_split_acc:.0%}, an overstatement of {(random_split_acc - acc) * 100:.1f} points that the artist-separated test avoids.')
print(f'5. The model knows when it is unsure: median confidence is {np.median(data[0]):.0%} on songs it gets right and {np.median(data[1]):.0%} on songs it gets wrong.')
print(f'6. {"More data would add little" if gain_last < 0.015 else "More data would still help"}: going from {lc["tracks"].iloc[-3] / 1000:.0f}K to {lc["tracks"].iloc[-1] / 1000:.0f}K training songs changes test accuracy by {gain_last * 100:+.1f} points. '
      + ('Better features (genre, instruments, lyrics) would be needed to go much further.' if gain_last < 0.015 else 'Collecting more tracks is worth trying.'))
print(f'7. ' + (f'Mistakes cluster at era boundaries: songs released within 3 years of a boundary are placed correctly {near_acc:.0%} of the time, against {far_acc:.0%} for other songs.' if near_acc < far_acc else f'Accuracy is similar near era boundaries ({near_acc:.0%}) and elsewhere ({far_acc:.0%}).'))
print(f'8. Average sound by era (six most influential features): {NICE[feats_r[up_i]].lower()} rose most ({prof[0][up_i]:.0%} to {prof[-1][up_i]:.0%} average rank) and '
      f'{NICE[feats_r[down_i]].lower()} fell most ({prof[0][down_i]:.0%} to {prof[-1][down_i]:.0%}) from {ERA[ERA_IDS[0]]} to {ERA[ERA_IDS[-1]]}.')
print(f'\nTotal run time: {(time.time() - T0) / 60:.1f} minutes')

# %% [markdown]
# ## 15. How this answers the project question, and its limits
#
# **What the model tells us about how music changed.** If sound had stayed the same across the decades, a model could not tell the eras apart. The model does much better than guessing, so the sound of music did change in consistent ways. The permutation importance chart (Figure 4) shows which features carry that signal. The SHAP charts (Figures 5 to 8) show the direction of each change: which values of each feature belong to which era. Figures 9 and 10 show the same logic for two individual songs. Figures 13 to 16 show how the model's estimated year, its probabilities, its mistakes around era boundaries and the average sound of each era fit together.
#
# **Limits**
#
# - **The eras are defined by release year.** Boundaries between eras are arbitrary, so songs near a boundary are inherently hard to place. This is one reason the neighbouring eras are confused with each other.
# - **The features are Spotify's own estimates.** Measures such as danceability, energy and valence are calculated by an algorithm, not by listeners.
# - **Release year is not always recording year.** Reissues and remastered albums can place an old recording in a later era. This adds noise the model cannot remove.
# - **Importance and SHAP describe the model, not cause and effect.** Related features, such as loudness and energy, share credit, so one can look less important than it is.
# - **Only sound is used.** Genre, instruments, lyrics and production style are not in the features. They would likely improve accuracy.
# - **The eras are not equal in size.** 2000–21 and 1980–99 hold most tracks, so the biggest-era baseline is above the 25% that four equal groups would give.
