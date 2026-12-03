"""Explore the Sound Map — Plotly Dash app (Part 1, Jason).

Run from the repo root:   python dashboards/dash_app.py     ->  http://127.0.0.1:8050

Reads:
  outputs/tsne_coords.csv     15k test songs (3,750 per era), from notebooks/01_data_split.ipynb
  outputs/predictions.csv     Ashritha's final model on the locked test set (id, pred, p0-p3)
  outputs/pca_scores.csv      Peter's PCA (id, PC1, PC2)

Until predictions.csv / pca_scores.csv exist, the app builds stand-ins from data/ with the same
code Peter uses (untuned LightGBM on the locked split; src.plots.pca_by_hand), and says so on screen.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, ctx, dcc, html

from src.style import (ERA_COLORS, ERA_LABELS, ERA_ORDER, FEATURES,
                       MODEL_DATA_PATH, OUT_DIR, SEED, SPLIT_PATH)

INK, INK_2, GRID, PAPER = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#fafafa"
ERROR_COLORS = {"Right era": "#cfcfcf", "One era off": "#6b6b6b", "Two or more off": "#d62728"}
PROBS = [f"p{i}" for i in ERA_ORDER]
STANDIN_PATH = OUT_DIR / "predictions_standin.csv"


# ---- Data ------------------------------------------------------------------------
def _standin_predictions(ids):
    """Untuned LightGBM on the locked split (Peter's stand-in). Cached; rebuilt if the split changed."""
    if STANDIN_PATH.exists():
        cached = pd.read_csv(STANDIN_PATH)
        if ids.isin(cached["id"]).all():
            return cached
        print("Stand-in cache does not match the current split; rebuilding it.")
    from lightgbm import LGBMClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    print("Training the stand-in model (about 30 s, once)...")
    df = pd.read_parquet(MODEL_DATA_PATH).merge(pd.read_csv(SPLIT_PATH), on="id")
    train, test = df[df.split == "train"], df[df.split == "test"]
    model = make_pipeline(SimpleImputer(strategy="median"),
                          LGBMClassifier(class_weight="balanced", random_state=SEED, verbose=-1))
    model.fit(train[FEATURES], train.era)
    proba = model.predict_proba(test[FEATURES])
    out = test[["id"]].assign(pred=proba.argmax(1), **{p: proba[:, i] for i, p in enumerate(PROBS)})
    out.to_csv(STANDIN_PATH, index=False)
    return out


def _check_final(pred, ids):
    """Return a problem description if predictions.csv can't be used as-is, else None."""
    if not {"id", "pred"} <= set(pred.columns):
        return "outputs/predictions.csv has no id/pred columns"
    if pred["pred"].dtype == object:                       # era names instead of codes 0-3
        pred["pred"] = pred["pred"].map({l: e for e, l in zip(ERA_ORDER, ERA_LABELS)})
    if pred["pred"].isna().any() or not pred["pred"].isin(ERA_ORDER).all():
        return "outputs/predictions.csv has pred values that aren't eras 0-3"
    coverage = ids.isin(pred["id"]).mean()
    if coverage < 1:
        return (f"outputs/predictions.csv covers only {coverage:.0%} of the map songs, "
                "so it wasn't made on the shared split.csv test set")
    return None


def _predictions(ids):
    """Ashritha's predictions.csv if it covers every map song; otherwise the stand-in."""
    path = OUT_DIR / "predictions.csv"
    if path.exists():
        pred = pd.read_csv(path)
        problem = _check_final(pred, ids)
        if problem is None:
            return pred, "Final model (outputs/predictions.csv)", False
        return _standin_predictions(ids), f"{problem}. Showing the stand-in model instead.", True
    return _standin_predictions(ids), "Stand-in model (untuned LightGBM) until predictions.csv is ready", True


def _pca():
    path = OUT_DIR / "pca_scores.csv"
    if path.exists():
        return pd.read_csv(path, usecols=["id", "PC1", "PC2"])
    from src.plots import pca_by_hand                     # Peter's function, same numbers as his slide
    df = pd.read_parquet(MODEL_DATA_PATH)
    return df[["id"]].join(pca_by_hand(df)["scores"])


def load():
    songs = pd.read_csv(OUT_DIR / "tsne_coords.csv")
    pred, source, is_standin = _predictions(songs["id"])
    keep = ["id", "pred"] + [p for p in PROBS if p in pred]
    songs = songs.merge(pred[keep], on="id", how="left").merge(_pca(), on="id", how="left")
    assert songs["pred"].notna().all(), "some map songs have no prediction"   # guaranteed by the checks above
    songs["pred"] = songs["pred"].astype(int)
    songs["pred_label"] = songs["pred"].map(dict(zip(ERA_ORDER, ERA_LABELS)))
    off = (songs["pred"] - songs["era"]).abs().to_numpy()
    songs["miss"] = np.select([off == 0, off == 1], ["Right era", "One era off"], "Two or more off")
    songs["artist"] = songs["artist"].fillna("Unknown artist")
    return songs, source, is_standin


SONGS, SOURCE, IS_STANDIN = load()
GENRES = sorted(g for g in SONGS["genre_family"].unique() if g != "Unknown") + ["Unknown"]


# ---- Figures ----------------------------------------------------------------------
HOVER = ("<b>%{customdata[1]}</b><br>%{customdata[2]} · %{customdata[3]}<br>"
         "Genre: %{customdata[4]}<br>True era: %{customdata[5]}<br>"
         "Predicted: %{customdata[6]} (%{customdata[7]})<extra></extra>")


def _customdata(g):
    return np.stack([g["id"], g["name"], g["artist"], g["year"], g["genre_family"],
                     g["era_label"], g["pred_label"].fillna("n/a"), g["miss"]], axis=1)


def _full_range(col, pad=0.04):
    """Fixed axis range from every map song, so filters and searches never move the map."""
    lo, hi = SONGS[col].min(), SONGS[col].max()
    return [lo - (hi - lo) * pad, hi + (hi - lo) * pad]


def scatter(d, space, color_by, highlight, selected_id=None):
    x, y = ("x", "y") if space == "tsne" else ("PC1", "PC2")
    searching = highlight is not None and len(highlight) > 0
    fig = go.Figure()
    if color_by == "miss":                              # share in the legend, so overplotting can't mislead
        groups = [(f"{k} ({(d['miss'] == k).mean():.0%})", c, d[d["miss"] == k]) for k, c in ERROR_COLORS.items()]
        color_of = lambda g: g["miss"].map(ERROR_COLORS)
    else:
        col = "era" if color_by == "true" else "pred"
        groups = [(lab, c, d[d[col] == e]) for e, lab, c in zip(ERA_ORDER, ERA_LABELS, ERA_COLORS)]
        color_of = lambda g: g[col].map(dict(zip(ERA_ORDER, ERA_COLORS)))
    for name, color, g in groups:
        # While searching, the other songs fade into the background and can't be hovered or clicked,
        # so every click lands on a search match.
        fig.add_trace(go.Scattergl(
            x=g[x], y=g[y], mode="markers", name=name,
            marker=dict(color=color, size=4 if searching else 5, opacity=0.12 if searching else 0.75,
                        line=dict(width=0)),
            # (hovertemplate has to be dropped too: Plotly ignores hoverinfo="skip" when one is set)
            customdata=_customdata(g), hovertemplate=None if searching else HOVER,
            hoverinfo="skip" if searching else None))
    if searching:
        h = highlight
        fig.add_trace(go.Scattergl(
            x=h[x], y=h[y], mode="markers", name=f"Search matches ({len(h):,})",
            marker=dict(size=14, color=color_of(h), opacity=1, line=dict(color=INK, width=1.5)),
            customdata=_customdata(h), hovertemplate=HOVER))
        sel = h[h["id"] == selected_id]
        if len(sel):                                    # the song picked in the list gets a big ring
            fig.add_trace(go.Scattergl(
                x=sel[x], y=sel[y], mode="markers", name="Selected", hoverinfo="skip",
                marker=dict(size=26, color="rgba(0,0,0,0)", line=dict(color=INK, width=3))))
    if space == "tsne":
        xa = ya = dict(showticklabels=False, showgrid=False, zeroline=False)
    else:
        xa = dict(title="PC1:  ← acoustic, quiet   ·   loud, electric →", gridcolor=GRID, zeroline=False)
        ya = dict(title="PC2", gridcolor=GRID, zeroline=False)
    xa = {**xa, "range": _full_range(x), "autorange": False}
    ya = {**ya, "range": _full_range(y), "autorange": False}
    fig.update_layout(
        xaxis=xa, yaxis=ya, plot_bgcolor="white", paper_bgcolor="white",
        uirevision=space,                               # searching never moves the map
        margin=dict(l=10, r=10, t=10, b=10), height=640, font=dict(color=INK, size=13),
        # legend clicks would hide dots without updating the stats; the Eras checkboxes do both
        legend=dict(orientation="h", y=1.02, x=0, title=None, itemsizing="constant",
                    itemclick=False, itemdoubleclick=False),
        hoverlabel=dict(bgcolor="white", font_size=13))
    return fig


def confusion(d):
    shown = [e for e in ERA_ORDER if (d["era"] == e).any()]
    cm = pd.crosstab(d["era"], d["pred"]).reindex(index=shown, columns=ERA_ORDER, fill_value=0)
    pct = cm.div(cm.sum(axis=1), axis=0) * 100
    fig = go.Figure(go.Heatmap(
        z=pct.values, x=ERA_ORDER, y=list(range(len(shown))), zmin=0, zmax=100,
        colorscale=[[0, "#f4f8fd"], [1, "#0e3d7e"]], showscale=False, customdata=cm.values,
        hovertemplate="%{z:.1f}% of these songs (%{customdata:,})<extra></extra>"))
    for i, e in enumerate(shown):
        for j in ERA_ORDER:                             # % labels; white on dark cells
            v = pct.values[i, j]
            fig.add_annotation(x=j, y=i, text=f"{v:.0f}%", showarrow=False,
                               font=dict(size=14, color="white" if v > 55 else INK))
        fig.add_shape(type="rect", x0=e - 0.5, x1=e + 0.5, y0=i - 0.5, y1=i + 0.5,   # outline the diagonal
                      line=dict(color=INK, width=2.5))
    fig.update_layout(
        xaxis=dict(title="Predicted era", side="top", tickmode="array", tickvals=ERA_ORDER, ticktext=ERA_LABELS),
        yaxis=dict(title="True era", autorange="reversed", tickmode="array",
                   tickvals=list(range(len(shown))),
                   ticktext=[f"{ERA_LABELS[e]}<br><span style='font-size:11px'>{n:,} song{'s' if n != 1 else ''}</span>"
                             for e, n in zip(shown, cm.sum(axis=1))]),
        margin=dict(l=10, r=10, t=10, b=10), height=330, plot_bgcolor="white", font=dict(color=INK, size=13))
    return fig


def probability_bars(row):
    vals = [float(row[p]) * 100 for p in PROBS]
    fig = go.Figure(go.Bar(x=vals, y=ERA_LABELS, orientation="h", marker_color=ERA_COLORS,
                           text=[f"{v:.0f}%" for v in vals], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
    fig.update_layout(xaxis=dict(range=[0, 115], visible=False), yaxis=dict(autorange="reversed"),
                      margin=dict(l=10, r=30, t=0, b=0), height=150, plot_bgcolor="white",
                      font=dict(color=INK, size=13), showlegend=False)
    return fig


# ---- Layout -----------------------------------------------------------------------
def label(text):
    return html.Div(text, style={"fontSize": 12, "fontWeight": 600, "color": INK_2,
                                 "textTransform": "uppercase", "letterSpacing": "0.04em", "marginBottom": 6})


def stat(id_, caption):
    return html.Div([html.Div(id=id_, style={"fontSize": 26, "fontWeight": 700}),
                     html.Div(caption, style={"fontSize": 12, "color": INK_2})], style={"flex": 1})


card = {"background": "white", "border": f"1px solid {GRID}", "borderRadius": 10, "padding": 16}

app = Dash(__name__, title="Explore the Sound Map")
app.layout = html.Div(style={"fontFamily": "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif",
                             "background": PAPER, "color": INK, "padding": "20px 28px", "minHeight": "100vh"}, children=[
    html.H1("Explore the Sound Map", style={"margin": "0 0 4px", "fontSize": 30}),
    html.Div("15,000 test songs (3,750 per era) from artists the model never saw. "
             "Each dot is a song; nearby songs sound alike.", style={"color": INK_2, "marginBottom": 10}),
    html.Div(SOURCE, style={"display": "inline-block", "fontSize": 13, "padding": "4px 10px", "borderRadius": 6,
                            "marginBottom": 14, "background": "#fff4d6" if IS_STANDIN else "#e7f3ec",
                            "color": "#7a5200" if IS_STANDIN else "#1d5c38"}),

    html.Div(style={**card, "display": "flex", "gap": 28, "flexWrap": "wrap", "marginBottom": 16}, children=[
        html.Div([label("Map"), dcc.RadioItems(
            id="space", value="tsne", inline=True, inputStyle={"marginRight": 4}, labelStyle={"marginRight": 14},
            options=[{"label": "t-SNE (who sounds alike)", "value": "tsne"},
                     {"label": "PCA (acoustic → electric)", "value": "pca"}])]),
        html.Div([label("Color by"), dcc.RadioItems(
            id="color", value="true", inline=True, inputStyle={"marginRight": 4}, labelStyle={"marginRight": 14},
            options=[{"label": "True era", "value": "true"}, {"label": "Predicted era", "value": "pred"},
                     {"label": "How wrong", "value": "miss"}])]),
        html.Div([label("Eras"), dcc.Checklist(
            id="eras", value=ERA_ORDER, inline=True, inputStyle={"marginRight": 4}, labelStyle={"marginRight": 14},
            options=[{"label": l, "value": e} for e, l in zip(ERA_ORDER, ERA_LABELS)])]),
        html.Div([label("Genres (empty = all)"), dcc.Dropdown(
            id="genres", options=GENRES, value=[], multi=True, placeholder="All genres")],
            style={"minWidth": 280, "flex": 1}),
        html.Div([label("Find a song or artist"), dcc.Input(
            id="search", type="text", debounce=True, placeholder="e.g. Elvis Presley",
            style={"width": 200, "padding": "6px 8px", "border": f"1px solid {GRID}", "borderRadius": 6}),
            html.Div(id="matches", style={"fontSize": 12, "color": INK_2, "marginTop": 4, "maxWidth": 260}),
            dcc.Dropdown(id="pick", options=[], value=None, placeholder="Pick a match to show it",
                         style={"width": 260, "marginTop": 6, "fontSize": 13, "display": "none"})]),
    ]),

    html.Div(style={"display": "flex", "gap": 16, "alignItems": "flex-start"}, children=[
        html.Div(dcc.Graph(id="map", config={"displaylogo": False}), style={**card, "flex": 1.7, "minWidth": 0}),
        html.Div(style={"flex": 1, "display": "flex", "flexDirection": "column", "gap": 16, "minWidth": 380}, children=[
            html.Div(style=card, children=[
                html.Div(style={"display": "flex", "gap": 12, "marginBottom": 8},
                         children=[stat("n", "songs shown"), stat("acc", "right era"),
                                   stat("within", "right or one era off")]),
                html.Div("On the songs shown. The map has 3,750 songs per era, so these can differ by "
                         "1–2 points from the slides, which use every test song.",
                         style={"fontSize": 11, "color": INK_2, "marginBottom": 10}),
                label("When it's wrong, how wrong?"),
                html.Div("Each row: songs from that era, and where the model put them.",
                         style={"fontSize": 12, "color": INK_2}),
                dcc.Graph(id="cm", config={"displayModeBar": False}),
            ]),
            html.Div(id="detail", style=card),
        ]),
    ]),
])


# ---- Callbacks --------------------------------------------------------------------
def filtered(eras, genres):
    d = SONGS[SONGS["era"].isin(eras or [])]
    return d[d["genre_family"].isin(genres)] if genres else d


def matches(d, search):
    if not (search and search.strip()):
        return None
    q = search.strip()
    return d[d["name"].str.contains(q, case=False, regex=False, na=False)
             | d["artist"].str.contains(q, case=False, regex=False, na=False)]


@app.callback(Output("map", "figure"), Output("cm", "figure"), Output("n", "children"),
              Output("acc", "children"), Output("within", "children"), Output("matches", "children"),
              Input("space", "value"), Input("color", "value"), Input("eras", "value"),
              Input("genres", "value"), Input("search", "value"), Input("pick", "value"))
def update(space, color_by, eras, genres, search, pick):
    d = filtered(eras, genres)
    hl, msg = matches(d, search), ""
    if hl is not None:
        msg = (f"{len(hl):,} matching songs, shown large. Other songs are faded and can't be clicked."
               if len(hl) else "No match on the map. It only shows test songs, so the artist may be in training.")
    if d.empty:
        empty = go.Figure().update_layout(
            annotations=[dict(text="No songs match these filters", showarrow=False, font=dict(size=16))],
            xaxis=dict(visible=False), yaxis=dict(visible=False), plot_bgcolor="white", height=330)
        return empty, empty, "0", "–", "–", msg
    off = (d["pred"] - d["era"]).abs()
    return (scatter(d, space, color_by, hl, pick), confusion(d), f"{len(d):,}",
            f"{(off == 0).mean():.0%}", f"{(off <= 1).mean():.0%}", msg)


@app.callback(Output("pick", "options"), Output("pick", "value"), Output("pick", "style"),
              Input("eras", "value"), Input("genres", "value"), Input("search", "value"),
              Input("map", "clickData"))
def pick_list(eras, genres, search, click):
    """The search matches as a list. Clicking a matching dot also selects it here."""
    style = {"width": 260, "marginTop": 6, "fontSize": 13}
    hl = matches(filtered(eras, genres), search)
    if hl is None or hl.empty:
        return [], None, {**style, "display": "none"}
    hl = hl.sort_values(["artist", "year", "name"])
    options = [{"label": f"{r['name']} · {r['artist']} ({r['year']})", "value": r["id"]}
               for _, r in hl.head(500).iterrows()]
    value = None
    if ctx.triggered_id == "map" and click and "customdata" in click["points"][0]:
        clicked = click["points"][0]["customdata"][0]
        value = clicked if (hl["id"] == clicked).any() else None
    return options, value, style


@app.callback(Output("detail", "children"), Input("map", "clickData"), Input("pick", "value"))
def detail(click, pick):
    song_id = None
    if ctx.triggered_id == "pick" and pick:
        song_id = pick
    elif click and "customdata" in click["points"][0]:
        song_id = click["points"][0]["customdata"][0]
    if song_id is None or not (SONGS["id"] == song_id).any():
        return [label("Song details"),
                html.Div("Click a dot (or pick a search match) to see the song and how sure the model "
                         "was about each era.", style={"color": INK_2})]
    row = SONGS.loc[SONGS["id"] == song_id].iloc[0]
    verdict = {"Right era": "✓ right era", "One era off": "one era off", "Two or more off": "two or more eras off"}
    children = [label("Song details"),
                html.Div(row["name"], style={"fontSize": 18, "fontWeight": 700}),
                html.Div(f"{row['artist']} · {row['year']} · {row['genre_family']}",
                         style={"color": INK_2, "marginBottom": 8}),
                html.Div([html.Span([html.B("True: "), row["era_label"]], style={"marginRight": 16}),
                          html.B("Predicted: "), f"{row['pred_label']} ({verdict[row['miss']]})"],
                         style={"marginBottom": 6})]
    if all(p in SONGS for p in PROBS):
        children += [html.Div("Model's probability for each era", style={"fontSize": 12, "color": INK_2}),
                     dcc.Graph(figure=probability_bars(row), config={"displayModeBar": False})]
    return children


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=int(os.environ.get("PORT", 8050)))
