"""Part 3 (Peter): PCA by hand + the four slide charts.

Every function takes data or a model as input and returns a matplotlib Figure,
so swapping the stand-in model for Ashritha's final model means changing one input.

    from src.plots import *
    pca = pca_by_hand(model_df)                      # 3.1
    fig = plot_pca(model_df, pca)                    # visual #1
    fig, stats = plot_confusion(y_test, pred)        # visual #4
    imp = importance_table(model, X_test, y_test)    # 3.3
    fig = plot_importance(imp)                       # visual #5
    sv  = shap_values(model, X_test_sample)          # 3.4
    fig = plot_shap(sv, era=3)                       # visual #6
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.style import FEATURES, PCA_FEATURES, ERA_LABELS, ERA_COLORS, ERA_BINS, SEED

# ---- Shared look -----------------------------------------------------------------
INK = "#1f1f1f"          # primary text
INK_2 = "#6b6b6b"        # secondary text, axes
GRID = "#e6e6e6"
ACCENT = "#257de0"       # single-series color (one measure, no identity to encode)

NICE = {  # plain-English feature names for every label the audience sees
    "danceability": "Danceability", "energy": "Energy", "loudness": "Loudness",
    "speechiness": "Speechiness", "acousticness": "Acousticness",
    "instrumentalness": "Instrumentalness", "liveness": "Liveness", "valence": "Valence (positivity)",
    "tempo": "Tempo", "duration_ms": "Duration", "key": "Key", "mode": "Major/minor",
    "time_signature": "Time signature",
}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 13, "axes.titlesize": 17, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelcolor": INK_2, "axes.edgecolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
})


SLIDE_MODE = False   # True = leave the bold title off (the slide title carries it), keep the gray subtitle
BAR = ACCENT         # fill for single-measure bars
CELL_INK = "#1f1f1f" # text on light heatmap cells (same in every theme)

# ---- Navy slide theme ----------------------------------------------------------------
# The team deck puts charts on a navy slide with cream text. set_theme("navy") makes every
# chart below come out transparent with cream text and no bold title. set_theme("white") = report.
CREAM = "#f2f0e1"        # deck text color
NAVY = "#204f84"         # deck slide color (charts are transparent on top of it)
_THEMES = {
    "white": dict(INK="#1f1f1f", INK_2="#6b6b6b", GRID="#e6e6e6", EDGE="#6b6b6b", BAR=ACCENT),
    "navy":  dict(INK=CREAM, INK_2="#bec8ca", GRID="#3b6490", EDGE="#a2b4c8", BAR=CREAM),
}
THEME = "white"


def set_theme(name="white"):
    """'white' for report figures, 'navy' for slide figures."""
    global INK, INK_2, GRID, BAR, SLIDE_MODE, THEME
    t = _THEMES[name]
    INK, INK_2, GRID, BAR = t["INK"], t["INK_2"], t["GRID"], t["BAR"]
    SLIDE_MODE, THEME = name == "navy", name
    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK if name == "navy" else INK_2,
                         "axes.edgecolor": t["EDGE"], "xtick.color": INK if name == "navy" else INK_2,
                         "ytick.color": INK if name == "navy" else INK_2, "savefig.transparent": name == "navy"})


def _title(ax, title, subtitle=None):
    """Action title (the finding) + a small gray subtitle (what the chart shows)."""
    if SLIDE_MODE:
        if subtitle:
            ax.set_title(subtitle, color=INK_2, fontsize=12, fontweight="normal", pad=10)
        return
    ax.set_title(title, pad=28 if subtitle else 12)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=12, va="bottom")


# ---- 3.1 PCA by hand -------------------------------------------------------------
def pca_by_hand(df, features=PCA_FEATURES, orient="energy"):
    """The lecture's 5 steps. Returns scores, loadings, eigenvalues, explained share.

    1. standardize   z = (x - mu) / sigma        (else duration_ms, variance ~1e10, is PC1 alone)
    2. covariance    S = Z^T Z / (n - 1)
    3. eigen         S v = lambda v
    4. sort          largest lambda first
    5. project       PC = Z V
    """
    X = df[features].astype(float)
    X = X.fillna(X.median())                                   # 202 loudness / 301 tempo NaNs
    Z = (X - X.mean()) / X.std(ddof=1)                         # 1
    S = (Z.T @ Z) / (len(Z) - 1)                               # 2
    lam, V = np.linalg.eigh(S.values)                          # 3 (eigh: S is symmetric)
    order = np.argsort(lam)[::-1]                              # 4
    lam, V = lam[order], V[:, order]
    V = pd.DataFrame(V, index=features, columns=[f"PC{i+1}" for i in range(len(features))])
    if V.loc[orient, "PC1"] < 0:                               # sign is arbitrary: make + = more energy
        V["PC1"] *= -1
    if V.loc[orient, "PC2"] < 0:
        V["PC2"] *= -1
    scores = pd.DataFrame(Z.values @ V.values[:, :2], columns=["PC1", "PC2"], index=df.index)  # 5
    explained = pd.Series(lam / lam.sum(), index=V.columns)
    return {"scores": scores, "loadings": V, "eigenvalues": lam, "explained": explained}


def check_pca_against_sklearn(df, pca, features=PCA_FEATURES):
    """Hand PCA must match sklearn up to sign. Returns max abs difference of PC1/PC2 scores."""
    from sklearn.decomposition import PCA
    X = df[features].astype(float)
    X = X.fillna(X.median())
    Z = (X - X.mean()) / X.std(ddof=1)
    sk = PCA(n_components=2).fit_transform(Z)
    diffs = []
    for i, c in enumerate(["PC1", "PC2"]):
        a, b = pca["scores"][c].values, sk[:, i]
        diffs.append(min(np.abs(a - b).max(), np.abs(a + b).max()))
    return max(diffs)


def _axis_words(loadings, pc="PC1", n=2):
    """Plain words for each end of a PC, from its largest loadings."""
    s = loadings[pc]
    hi = [NICE[f].split(" (")[0].lower() for f in s.sort_values(ascending=False).index[:n]]
    lo = [NICE[f].split(" (")[0].lower() for f in s.sort_values().index[:n]]
    return " + ".join(lo), " + ".join(hi)


def plot_pca(df, pca, year_col="year"):
    """Visual #1: median PC1 score per release year, era bands behind it."""
    lo_words, hi_words = _axis_words(pca["loadings"])
    d = pd.DataFrame({"year": df[year_col].values, "pc1": pca["scores"]["PC1"].values})
    yearly = d.groupby("year").pc1.agg(["median", "size"])
    yearly = yearly[yearly["size"] >= 50]                      # drop thin years (noisy medians)
    smooth = yearly["median"].rolling(3, center=True, min_periods=1).median()

    fig, ax = plt.subplots(figsize=(12, 6.2))
    edges = [yearly.index.min() - 0.5, 1959.5, 1979.5, 1999.5, yearly.index.max() + 0.5]
    for i in range(4):                                         # era bands = the 4 classes the model predicts
        ax.axvspan(edges[i], edges[i + 1], color=ERA_COLORS[i], alpha=0.10, lw=0)
        ax.text((edges[i] + edges[i + 1]) / 2, 1.0, ERA_LABELS[i], transform=ax.get_xaxis_transform(),
                ha="center", va="top", color=INK_2, fontsize=12)
    ax.scatter(yearly.index, yearly["median"], s=14, color=ACCENT, alpha=0.35, lw=0, zorder=2)
    ax.plot(smooth.index, smooth.values, color=ACCENT, lw=2.5, zorder=3)
    ax.axhline(0, color=INK_2, lw=0.8, ls=(0, (3, 3)), zorder=1)
    ax.set_xlabel("Release year")
    ax.set_ylabel(f"← {lo_words}        {hi_words} →", fontsize=12)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ex = pca["explained"]["PC1"]
    _title(ax, "After the 1950s, music moved steadily from acoustic to loud and electric",
           f"Median score on the main sound axis (PC1) per release year · PC1 explains {ex:.0%} of variation "
           f"in {len(pca['loadings'])} sound features")
    return fig


def plot_pca_loadings(pca, pc="PC1"):
    """Report figure: what PC1 is made of (justifies the axis words on visual #1)."""
    s = pca["loadings"][pc].sort_values()
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.barh([NICE[f] for f in s.index], s.values, color=[ACCENT if v > 0 else "#9c9c9c" for v in s.values],
            height=0.62)
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.set_xlabel(f"Loading on {pc}")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _title(ax, f"{pc} = loud and energetic vs acoustic", f"Eigenvector weights · {pca['explained'][pc]:.0%} of variance")
    return fig


# ---- 3.2 Confusion matrix --------------------------------------------------------
def plot_confusion(y_true, y_pred):
    """Visual #4: row-normalized confusion matrix (each row = one true era, sums to 100%)."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
    pct = cm / cm.sum(axis=1, keepdims=True)                   # row % = recall for that era
    err = cm.sum() - np.trace(cm)
    off_by_one = sum(cm[i, j] for i in range(4) for j in range(4) if abs(i - j) == 1)
    share_one_off = off_by_one / err if err else 0

    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{pct[i, j]:.0%}", ha="center", va="center", fontsize=16,
                    color="white" if pct[i, j] > 0.5 else CELL_INK, fontweight="bold" if i == j else "normal")
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=2))   # outline the diagonal
    ax.set_xticks(range(4), ERA_LABELS)
    ax.set_yticks(range(4), ERA_LABELS)
    ax.set_xlabel("Predicted era")
    ax.set_ylabel("True era")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _title(ax, f"{share_one_off:.0%} of mistakes are one era off",
           "Share of each true era's songs by predicted era · test-set artists only")
    return fig, {"recall": dict(zip(ERA_LABELS, np.diag(pct).round(3))), "share_errors_one_off": share_one_off}


# ---- 3.3 Permutation importance --------------------------------------------------
def importance_table(model, X_test, y_test, n=50_000, n_repeats=5):
    """importance_j = baseline macro-F1 - macro-F1 with feature j shuffled (on unseen artists)."""
    from sklearn.inspection import permutation_importance
    Xs = X_test.sample(min(n, len(X_test)), random_state=SEED)
    ys = y_test.loc[Xs.index]
    r = permutation_importance(model, Xs, ys, scoring="f1_macro", n_repeats=n_repeats,
                               random_state=SEED, n_jobs=-1)
    return (pd.DataFrame({"feature": Xs.columns, "importance": r.importances_mean, "std": r.importances_std})
              .sort_values("importance", ascending=False).reset_index(drop=True))


def plot_importance(imp, top=8):
    """Visual #5: drop in macro-F1 when each feature is shuffled."""
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([NICE[f] for f in d.feature], d.importance, xerr=d["std"], color=BAR, height=0.6,
            error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 0})
    for y, v in enumerate(d.importance):
        ax.text(v + d["std"].max() + 0.002, y, f"{v:.3f}", va="center", color=INK_2, fontsize=12)
    ax.set_xlabel("Drop in macro-F1 when the feature is shuffled")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, (d.importance + d["std"]).max() * 1.18)
    a, b = NICE[imp.feature[0]], NICE[imp.feature[1]]
    _title(ax, f"{a} and {b.lower()} date a song most",
           f"Permutation importance, top {top} of {len(imp)} features · test-set artists only")
    return fig


# ---- 3.4 SHAP ----------------------------------------------------------------------
def _split_pipeline(model):
    """(preprocessing, booster) from a fitted sklearn Pipeline, or (None, model)."""
    if hasattr(model, "steps"):
        pre = model[:-1]
        if hasattr(pre, "set_output"):
            pre.set_output(transform="pandas")                 # keep feature names for SHAP
        return pre, model[-1]
    return None, model


def shap_values(model, X, check_additivity_rows=3):
    """SHAP Explanation of shape (n, features, 4). Also checks base + sum(SHAP) == raw model output."""
    import shap
    pre, booster = _split_pipeline(model)
    Xt = pre.transform(X) if pre is not None else X
    sv = shap.TreeExplainer(booster)(Xt)
    raw = booster.predict(Xt.iloc[:check_additivity_rows], raw_score=True)   # log-odds per era
    recon = sv.base_values[:check_additivity_rows] + sv.values[:check_additivity_rows].sum(axis=1)
    gap = np.abs(raw - recon).max()
    assert gap < 1e-3, f"SHAP additivity check failed (max gap {gap:.2e})"
    return sv


def _SHAP_NAVY_CMAP():
    """Low = light blue, high = coral: same 'blue low, red high' reading as SHAP's default, visible on navy."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("shap_navy", ["#5cc8ff", "#b48cff", "#ff5c7a"])


def _shap_to_navy(fig):
    """SHAP hard-codes dark text and gray guide lines. Switch them to the navy-slide colors."""
    from matplotlib.text import Text
    from matplotlib.lines import Line2D
    for t in fig.findobj(Text):
        t.set_color(INK)
    for ln in fig.findobj(Line2D):
        c = str(ln.get_color()).lower()
        if c in ("#cccccc", "#999999", "#333333"):           # row guides, zero line, axis
            ln.set_color(GRID if c == "#cccccc" else INK_2)
    for ax in fig.axes:
        for s in ax.spines.values():
            s.set_color(INK_2)
        ax.tick_params(colors=INK, labelcolor=INK)


def plot_shap(sv, era=3, top=8):
    """Visual #6: beeswarm for one era. Right = pushes toward that era; red = high feature value."""
    import shap
    e = sv[:, :, era]
    e.feature_names = [NICE[f] for f in e.feature_names]
    plt.figure()                                  # start a fresh figure (SHAP draws on the current one)
    kw = {"color": _SHAP_NAVY_CMAP()} if THEME == "navy" else {}
    shap.plots.beeswarm(e, max_display=top, show=False, plot_size=(11, 6.4), color_bar_label="Feature value", **kw)
    fig, ax = plt.gcf(), plt.gca()
    if THEME == "navy":
        _shap_to_navy(fig)
    ax.set_xlabel(f"Push toward {ERA_LABELS[era]}  (← less likely · more likely →)")
    _title(ax, "Louder and less acoustic = sounds modern" if era == 3 else f"What makes a song sound {ERA_LABELS[era]}",
           f"SHAP values for the {ERA_LABELS[era]} class · one dot per test song · red = high value of that feature")
    return fig


def plot_shap_grid(sv, top=6):
    """Report / Q&A backup: one beeswarm per era in a 2x2 grid (same scale, same features order per panel)."""
    import shap
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    for era, ax in enumerate(axes.flat):
        e = sv[:, :, era]
        e.feature_names = [NICE[f] for f in e.feature_names]
        plt.sca(ax)
        shap.plots.beeswarm(e, max_display=top, show=False, ax=ax, plot_size=None, color_bar=(era % 2 == 1))
        ax.set_title(ERA_LABELS[era], loc="left", fontsize=15, fontweight="bold")
        ax.set_xlabel(f"Push toward {ERA_LABELS[era]} (log-odds)", fontsize=11)
        ax.tick_params(labelsize=11)
    # one shared x-axis, so the same distance means the same push in every era
    lo = min(ax.get_xlim()[0] for ax in axes.flat)
    hi = max(ax.get_xlim()[1] for ax in axes.flat)
    for ax in axes.flat:
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(plt.MultipleLocator(1))
    fig.suptitle("Each era has its own sound signature, and the middle eras are the least clear-cut",
                 x=0.02, ha="left", fontsize=18, fontweight="bold")
    fig.text(0.02, 0.935, "SHAP values per era · one dot per test song · red = high value of that feature",
             color=INK_2, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig
