"""
All charts for the dashboard. Every function takes the saved results and returns (figure, table),
where `table` is a small DataFrame with the numbers behind the chart (shown when "Show the numbers" is on).

Chart rules used throughout: no stacked bars, no heatmaps, no scatter plots; the team's era colors from src/style.py
(amber, green, orange, blue = pre-1960, 1960-79, 1980-99, 2000+) and one accent blue for single measures; plain-language labels; thin marks, light solid grid.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.style import ERA_COLORS     # locked team palette: pre-1960, 1960-79, 1980-99, 2000+

# ---------------------------------------------------------------- colors (same ink, grid and accent as src/plots.py)
INK, INK2, GRID, AXIS, GREY = '#1f1f1f', '#6b6b6b', '#e6e6e6', '#c2c2c2', '#9a9a9a'
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17'
FONT = 'Source Sans Pro, Source Sans 3, -apple-system, Segoe UI, Helvetica, Arial, sans-serif'
BASE = 'Random guessing'

# one fixed color per sound feature, so a feature keeps its color whatever else is selected
FEATURE_COLORS = {'loudness': BLUE, 'energy': ORANGE, 'acousticness': AQUA, 'danceability': YELLOW,
                  'valence': MAGENTA, 'duration_ms': GREEN}
AXIS_LABEL = {'loudness': 'Loudness in dB (closer to 0 = louder)', 'tempo': 'Tempo in beats per minute',
              'duration_ms': 'Song length in minutes'}


# ---------------------------------------------------------------- helpers
def _base(fig, height=420, legend=None, l=10, r=10, t=10, b=10, entry=None, legend_title=''):
    fig.update_layout(
        height=height, margin=dict(l=l, r=r, t=t, b=b), paper_bgcolor='white', plot_bgcolor='white',
        font=dict(family=FONT, size=14, color=INK),
        hoverlabel=dict(bgcolor='white', bordercolor=AXIS, font=dict(family=FONT, size=14, color=INK)),
        showlegend=legend is not None, bargap=0.35, bargroupgap=0.06)
    if legend == 'top':
        fig.update_layout(legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='left', x=0, title_text='', font=dict(size=14)))
    elif legend == 'bottom':
        fig.update_layout(legend=dict(orientation='h', yanchor='top', y=-0.16, xanchor='center', x=0.5, title_text='', font=dict(size=14)))
    elif legend == 'inside':          # in the empty corner below a rising diagonal
        fig.update_layout(legend=dict(orientation='v', yanchor='bottom', y=0.03, xanchor='right', x=0.99, title_text='', font=dict(size=14),
                                      bgcolor='rgba(255,255,255,0.92)', bordercolor=GRID, borderwidth=1))
    elif legend == 'bottom-left':
        fig.update_layout(legend=dict(orientation='h', yanchor='top', y=-0.2, xanchor='left', x=0, title_text=legend_title, font=dict(size=14)))
    if entry and legend:
        fig.update_layout(legend=dict(entrywidthmode='pixels', entrywidth=entry))
    return fig


def _axes(fig, x_title=None, y_title=None, x_grid=False, y_grid=True, x_fmt=None, y_fmt=None, y_range=None, x_range=None):
    fig.update_xaxes(title=dict(text=x_title or '', font=dict(size=14, color=INK2), standoff=10), showgrid=x_grid, gridcolor=GRID, gridwidth=1,
                     zeroline=False, linecolor=AXIS, ticks='', tickfont=dict(size=13, color=INK2), tickformat=x_fmt, range=x_range, automargin=True)
    fig.update_yaxes(title=dict(text=y_title or '', font=dict(size=14, color=INK2), standoff=10), showgrid=y_grid, gridcolor=GRID, gridwidth=1,
                     zeroline=False, linecolor='rgba(0,0,0,0)', ticks='', tickfont=dict(size=13, color=INK2), tickformat=y_fmt, range=y_range, automargin=True)
    return fig


def _spread(values, gap):
    """Moves labels apart so that end-of-line labels do not overlap (keeps order)."""
    order = np.argsort(values)
    out = np.array(values, dtype=float)
    pos = out[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    pos += (np.mean(out[order]) - np.mean(pos))
    out[order] = pos
    return out


def _era_markers(fig, bounds, labels, x_min, x_max, y_ref='paper'):
    """Dashed lines where one era ends and the next begins, with the era name on top."""
    for b in bounds:
        fig.add_vline(x=b - 0.5, line=dict(color=INK2, width=1.2, dash='dash'))
    edges = [x_min] + [b - 0.5 for b in bounds] + [x_max]
    for i, lab in enumerate(labels):
        fig.add_annotation(x=(edges[i] + edges[i + 1]) / 2, y=1.0, yref='paper', yanchor='bottom', text=lab, showarrow=False,
                           font=dict(size=13, color=INK2))


# ---------------------------------------------------------------- chapter 1: how the sound changed
def fig_trend(trend, feats, nice, bounds, era_labels, years, smooth=3):
    d = trend.copy()
    d = d[d['songs'] >= 300].sort_values('year')
    x_min, x_max = int(d['year'].min()), int(d['year'].max())
    fig = go.Figure()
    ends = []
    for f in feats:
        y = d[f + '_rank'].rolling(smooth, center=True, min_periods=1).mean()
        raw = d[f + '_value']
        unit = {'loudness': ' dB', 'duration_ms': ' min', 'tempo': ' BPM'}.get(f, '')
        fig.add_trace(go.Scatter(x=d['year'], y=y, mode='lines', name=nice[f], line=dict(color=FEATURE_COLORS[f], width=3),
                                 customdata=np.round(raw, 2),
                                 hovertemplate=f'<b>{nice[f]}</b><br>%{{x}}: songs rank %{{y:.0f}}% on average<br>Average value: %{{customdata}}{unit}<extra></extra>'))
        ends.append(float(y.iloc[-1]))
    fig.add_hline(y=50, line=dict(color=AXIS, width=1.2))
    for f, yy in zip(feats, _spread(ends, 7.5)):
        fig.add_annotation(x=x_max, y=yy, text=nice[f].replace(' (valence)', ''), xanchor='left', xshift=8, showarrow=False, font=dict(size=13, color=INK))
    _era_markers(fig, bounds, era_labels, x_min, x_max)
    _base(fig, height=480, legend='bottom-left', r=125, t=26, b=10, entry=100)
    _axes(fig, y_title='Average rank among all songs', y_range=[0, 100], x_range=[x_min, x_max])
    fig.update_yaxes(ticksuffix='%', tickvals=[0, 25, 50, 75, 100], ticktext=['0% (lowest)', '25%', '50% (typical)', '75%', '100% (highest)'])
    tbl = d[['year'] + [f + '_rank' for f in feats]].round(1)
    tbl.columns = ['Year'] + [nice[f] + ' (average rank, %)' for f in feats]
    return fig, tbl


def _rgba(hex_color, alpha):
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f'rgba({r},{g},{b},{alpha})'


# ---------------------------------------------------------------- chapter 2: can a model tell the eras apart?
LIGHT_BLUE = '#9dc6f5'


DIM = '#dcdcdc'
MODEL_ORDER = ['LightGBM', 'Random forest', 'Logistic regression', BASE]
MODEL_LOOK = {'LightGBM': ('LightGBM (chosen)', BLUE, 4.2, 'solid'), 'Random forest': ('Random forest', INK2, 3.0, 'solid'),
              'Logistic regression': ('Logistic regression', GREY, 3.0, 'solid'), BASE: ('Random guessing', AXIS, 2.4, 'dash')}


def _pick(selected, order=MODEL_ORDER):
    """The models to draw, always in the same order, so a model keeps its place and color whatever else is selected."""
    return [m for m in order if selected is None or m in selected]


def fig_class_weights(R, highlight=None):
    """Histogram: how many training songs each release year has, colored by era. `highlight` (an era label) greys out the other eras."""
    T = R['train_by_year']
    years, counts = T['years'], T['counts']
    bounds = R['by_year']['boundaries']
    era_of = lambda y: sum(y >= b for b in bounds)
    eras = R['eras']
    hi = [e['label'] for e in eras].index(highlight) if highlight in [e['label'] for e in eras] else None
    colors = [ERA_COLORS[era_of(y)] if hi is None or era_of(y) == hi else DIM for y in years]
    fig = go.Figure(go.Bar(x=years, y=counts, width=0.92, marker=dict(color=colors, line=dict(width=0)),
                           customdata=[eras[era_of(y)]['label'] for y in years],
                           hovertemplate='<b>%{x}</b> (%{customdata})<br>%{y:,} training songs<extra></extra>'))
    mids = [1940, 1969, 1989, 2011]
    for i, e in enumerate(eras):
        on = hi is None or i == hi
        fig.add_annotation(x=mids[i], y=1.0, yref='paper', yanchor='top', showarrow=False, align='center', font=dict(size=11, color=INK if on else AXIS),
                           text=f"<b>{e['label']}</b><br>{T['era_share'][i]:.0%} of songs<br><b>counts {T['era_weight'][i]:.1f}x</b>")
    _base(fig, height=360, t=10, b=10)
    _axes(fig, x_title='Release year', y_title='Training songs per year', y_fmt=',', y_range=[0, 14500], x_range=[1920, 2023])
    fig.update_xaxes(tickvals=[1930, 1950, 1970, 1990, 2010])
    tbl = pd.DataFrame({'Era': [e['label'] for e in eras], 'Share of training songs': [f'{v:.1%}' for v in T['era_share']],
                        'Weight per song (balanced class weight)': [f'{v:.2f}' for v in T['era_weight']]})
    return fig, tbl


def fig_weighted_share(R, highlight=None):
    """Grouped bars: the share of the training each era gets without class weights (its share of songs) and with them (equal shares)."""
    T = R['train_by_year']
    labels = [e['label'] for e in R['eras']]
    before = T['era_share']
    after = [s * w for s, w in zip(T['era_share'], T['era_weight'])]
    hi = labels.index(highlight) if highlight in labels else None
    fig = go.Figure()
    for name, vals, color, bold in [('Without class weights', before, GREY, False), ('With class weights', after, BLUE, True)]:
        fig.add_trace(go.Bar(x=labels, y=vals, name=name, marker=dict(color=color, cornerradius=3, opacity=[1 if hi is None or i == hi else 0.3 for i in range(len(labels))]),
                             text=[f'<b>{v:.0%}</b>' if bold else f'{v:.0%}' for v in vals], textposition='outside', textfont=dict(size=15, color=INK), cliponaxis=False,
                             hovertemplate=f'<b>%{{x}}</b><br>{name}: %{{y:.1%}} of the training<extra></extra>'))
    _base(fig, height=360, legend='top', t=44, b=10, entry=210)
    _axes(fig, y_title="Share of the model's learning", y_fmt='.0%', y_range=[0, 0.47])
    fig.update_layout(barmode='group', bargap=0.3)
    fig.update_yaxes(tickvals=[0, 0.1, 0.2, 0.3, 0.4])
    fig.update_xaxes(tickfont=dict(size=13, color=INK))
    tbl = pd.DataFrame({'Era': labels, 'Without class weights': [f'{v:.1%}' for v in before], 'With class weights': [f'{v:.1%}' for v in after]})
    return fig, tbl


def fig_models(R, selected=None, view='fold'):
    """Score (macro-F1) of each model in each of the 5 artist-separated folds (view='fold', lines) or averaged over the folds (view='mean', bars)."""
    cv = R['cv']
    look = [(n, *MODEL_LOOK[n]) for n in _pick(selected)]
    folds = list(range(1, len(cv['LightGBM']['folds']) + 1))
    fig = go.Figure()
    if view == 'mean':
        fig.add_trace(go.Bar(x=[l for _, l, *_ in look], y=[cv[n]['mean'] for n, *_ in look], marker=dict(color=[c for _, _, c, *_ in look], cornerradius=3),
                             error_y=dict(type='data', array=[cv[n]['std'] for n, *_ in look], color=INK, thickness=1.6, width=6),
                             text=[f"<b>{cv[n]['mean']:.3f}</b>" for n, *_ in look], textposition='outside', textfont=dict(size=15, color=INK), cliponaxis=False,
                             customdata=[cv[n]['std'] for n, *_ in look],
                             hovertemplate='<b>%{x}</b><br>Average score: %{y:.3f} (±%{customdata:.3f})<extra></extra>', width=0.55))
        _base(fig, height=360, t=24, b=10)
        _axes(fig, y_title='Average score (macro-F1)', y_fmt='.1f', y_range=[0, 0.75])
        fig.update_layout(showlegend=False)
    else:
        for name, label, color, width, dash in look:
            fig.add_trace(go.Scatter(x=folds, y=cv[name]['folds'], mode='lines+markers', name=label + '    ',
                                     line=dict(color=color, width=width, dash=dash), marker=dict(size=8, color=color, line=dict(color='white', width=1.5)),
                                     hovertemplate=f'<b>{label}</b><br>Fold %{{x}}: %{{y:.3f}}<extra></extra>'))
        _base(fig, height=360, legend='top', t=44, b=10)
        _axes(fig, x_title='Fold (each one holds out different artists)', y_title='Score (macro-F1)', y_fmt='.2f', y_range=[0.2, 0.66])
        fig.update_xaxes(tickvals=folds, range=[0.8, len(folds) + 0.2])
    tbl = pd.DataFrame({'Model': [l for _, l, *_ in look], 'Average score (macro-F1)': [f"{cv[n]['mean']:.3f}" for n, *_ in look],
                        'Spread across the 5 folds (±)': [f"{cv[n]['std']:.3f}" for n, *_ in look],
                        **{f'Fold {f}': [f"{cv[n]['folds'][f - 1]:.3f}" for n, *_ in look] for f in folds}})
    return fig, tbl


def setting_text(model, s, n_features=13):
    """The settings of one tuning trial, in plain words."""
    if model == 'Random forest':
        mf = s['max_features']
        try:
            feats = f'{float(mf):.0%} of the features'
        except ValueError:
            feats = f'{max(1, int(n_features ** 0.5))} of the {n_features} features (the square root)'
        return f"Smallest leaf: {s['min_samples_leaf']} songs<br>Features tried at each split: {feats}"
    return (f"Leaves per tree: {s['num_leaves']}<br>Learning rate: {s['learning_rate']}<br>Smallest leaf: {s['min_child_samples']} songs"
            f"<br>Features used per tree: {float(s['colsample_bytree']):.0%}<br>Regularization: {s['reg_lambda']}")


def fig_tuning(R, models=None, rank=None):
    """Line chart: validation macro-F1 of the six settings tried for each model, ranked best to worst. `rank` marks one setting."""
    tune = R['tuning']
    names = [n for n in ['Random forest', 'LightGBM'] if n in tune and (models is None or n in models)]
    look = {'Random forest': (INK2, 2.8), 'LightGBM': (BLUE, 4.2)}
    nfeat = len(R['features'])
    fig = go.Figure()
    allv = []
    for n in names:
        rows = tune[n]
        v = [r['score'] for r in rows]
        allv += v
        x = list(range(1, len(v) + 1))
        color, width = look[n]
        fig.add_trace(go.Scatter(x=x, y=v, mode='lines+markers', name=n + '    ', line=dict(color=color, width=width),
                                 marker=dict(size=[15 if i == rank else 8 for i in x], color=color, line=dict(color='white', width=1.6)),
                                 customdata=[setting_text(n, r['settings'], nfeat) for r in rows],
                                 hovertemplate=f'<b>{n}</b>, setting %{{x}}<br>Score: %{{y:.3f}}<br>%{{customdata}}<extra></extra>'))
        fig.add_annotation(x=1, y=v[0], text=f'<b>Best: {v[0]:.3f}</b>', showarrow=False, yshift=16, xanchor='left', font=dict(size=13, color=INK))
        if rank and rank > 1:
            fig.add_annotation(x=rank, y=v[rank - 1], text=f'{v[rank - 1]:.3f}', showarrow=False, yshift=-20 if n == 'Random forest' else 20, font=dict(size=13, color=color))
    if rank:
        fig.add_vline(x=rank, line=dict(color=AXIS, width=1.2, dash='dot'))
    lo, hi = (min(allv), max(allv)) if allv else (0.58, 0.60)
    _base(fig, height=360, legend='top', t=44, b=10, l=72)
    _axes(fig, x_title='Setting tried (ranked best to worst)', y_title='Validation score (macro-F1)', y_fmt='.3f', y_range=[lo - 0.002, hi + 0.004])
    fig.update_xaxes(tickvals=list(range(1, 7)), range=[0.7, 6.3])
    rows = []
    for n in names:
        for i, r in enumerate(tune[n], 1):
            rows.append({'Model': n, 'Setting (ranked)': i, 'Score (macro-F1)': f"{r['score']:.4f}", 'What was set': setting_text(n, r['settings'], nfeat).replace('<br>', '; ')})
    return fig, pd.DataFrame(rows)


def fig_final_test(R, selected=None, metric='both'):
    """Share of the final test songs placed in the right era (metric='exact'), in the right era or the next one ('near'), or both (grouped bars)."""
    rows = {m['name']: m for m in R['models']}
    order = _pick(selected)
    short = {'LightGBM': 'LightGBM<br>(chosen model)', 'Random forest': 'Random<br>forest', 'Logistic regression': 'Logistic<br>regression', BASE: 'Random<br>guessing'}
    labels = [short[n] for n in order]
    exact = [rows[n]['accuracy'] for n in order]
    near = [rows[n]['within_one'] for n in order]
    fig = go.Figure()
    if metric == 'both':
        for name, vals, color, bold in [('Right era', exact, BLUE, True), ('Right or next era', near, LIGHT_BLUE, False)]:
            fig.add_trace(go.Bar(x=labels, y=vals, name=name, marker=dict(color=color, cornerradius=3),
                                 text=[f'<b>{v:.0%}</b>' if bold else f'{v:.0%}' for v in vals], textposition='outside', textfont=dict(size=15, color=INK), cliponaxis=False,
                                 hovertemplate=f'<b>%{{x}}</b><br>{name}: %{{y:.1%}} of test songs<extra></extra>'))
        _base(fig, height=360, legend='top', t=44, b=10, entry=170)
        fig.update_layout(barmode='group', bargap=0.3)
    else:
        vals, name = (exact, 'In the right era') if metric == 'exact' else (near, 'In the right era or the next one')
        fig.add_trace(go.Bar(x=labels, y=vals, name=name, marker=dict(color=[MODEL_LOOK[n][1] for n in order], cornerradius=3), width=0.55,
                             text=[f'<b>{v:.0%}</b>' for v in vals], textposition='outside', textfont=dict(size=16, color=INK), cliponaxis=False,
                             hovertemplate=f'<b>%{{x}}</b><br>{name}: %{{y:.1%}} of test songs<extra></extra>'))
        _base(fig, height=360, t=24, b=10)
    _axes(fig, y_title='Share of test songs', y_fmt='.0%', y_range=[0, 1.1])
    fig.update_yaxes(tickvals=[0, 0.25, 0.5, 0.75, 1.0])
    fig.update_xaxes(tickfont=dict(size=13, color=INK))
    tbl = pd.DataFrame({'Model': order, 'In the right era': [f'{v:.1%}' for v in exact], 'In the right era or the next one': [f'{v:.1%}' for v in near]})
    return fig, tbl


# ---------------------------------------------------------------- more views for the four steps (box plots, per-era bars, accuracy by year)
BOX_COLOR = {'LightGBM': BLUE, 'Random forest': INK2, 'Logistic regression': GREY, BASE: AXIS}


def balance_shares(R, balance):
    """Share of the model's learning each era gets when the eras are balanced `balance` of the way (0 = no class weights, 1 = full class weights).
    A song counts (1 / its era's share) ** balance, so an era's share of the learning is proportional to share ** (1 - balance)."""
    s = np.array(R['train_by_year']['era_share'], dtype=float)
    raw = s ** (1.0 - balance)
    return raw / raw.sum()


def fig_balance(R, balance, highlight=None):
    """Bars: the share of the model's learning each era gets at the chosen amount of balancing. Dashed line = an equal 25% share."""
    labels = [e['label'] for e in R['eras']]
    share = balance_shares(R, balance)
    hi = labels.index(highlight) if highlight in labels else None
    colors = [ERA_COLORS[i] if hi is None or i == hi else DIM for i in range(len(labels))]
    fig = go.Figure(go.Bar(x=labels, y=share, width=0.55, marker=dict(color=colors, cornerradius=3),
                           text=[f'<b>{v:.0%}</b>' for v in share], textposition='outside', textfont=dict(size=16, color=INK), cliponaxis=False,
                           hovertemplate="<b>%{x}</b><br>%{y:.1%} of the model's learning<extra></extra>"))
    fig.add_hline(y=0.25, line=dict(color=INK2, width=1.4, dash='dash'))
    _base(fig, height=360, t=24, b=10)
    _axes(fig, y_title="Share of the model's learning", y_fmt='.0%', y_range=[0, 0.47])
    fig.update_yaxes(tickvals=[0, 0.1, 0.2, 0.3, 0.4])
    fig.update_xaxes(tickfont=dict(size=13, color=INK))
    tbl = pd.DataFrame({'Era': labels, f'Share of the learning at {balance:.0%} balancing': [f'{v:.1%}' for v in share]})
    return fig, tbl


def fig_models_spread(R, selected=None):
    """Box plots: how far each model's score moved across the 5 folds. The tick label gives the lowest and highest fold."""
    cv = R['cv']
    order = _pick(selected)
    fig = go.Figure()
    rows = []
    for n in order:
        v = np.array(cv[n]['folds'])
        label = MODEL_LOOK[n][0]
        fig.add_trace(go.Box(y=v, x=[f'{label}<br>{v.min():.3f} to {v.max():.3f}'] * len(v), name=label, boxpoints=False, whiskerwidth=0.6,
                             line=dict(color=BOX_COLOR[n], width=2.4), fillcolor=_rgba(BOX_COLOR[n], 0.35), width=0.5,
                             hovertemplate=f'<b>{label}</b><br>Median %{{median:.3f}}<br>Highest %{{max:.3f}}<br>Lowest %{{min:.3f}}<extra></extra>'))
        rows.append({'Model': n, 'Lowest fold': f'{v.min():.3f}', 'Middle fold': f'{np.median(v):.3f}', 'Highest fold': f'{v.max():.3f}'})
    allv = [v for n in order for v in cv[n]['folds']]
    lo, hi = (min(allv), max(allv)) if allv else (0.5, 0.65)
    pad = max(0.15 * (hi - lo), 0.006)
    _base(fig, height=360, t=10, b=10, l=72)
    fig.update_layout(showlegend=False)
    _axes(fig, y_title='Score (macro-F1)', y_fmt='.2f' if hi - lo > 0.1 else '.3f', y_range=[max(0.0, lo - pad), hi + pad])
    fig.update_xaxes(tickfont=dict(size=13, color=INK))
    return fig, pd.DataFrame(rows)


def fig_models_gap(R, other='Random forest'):
    """Bars: LightGBM's score minus another model's score in each fold. Above zero = LightGBM scored higher."""
    cv = R['cv']
    d = np.array(cv['LightGBM']['folds']) - np.array(cv[other]['folds'])
    x = [f'Fold {k}' for k in range(1, len(d) + 1)]
    fig = go.Figure(go.Bar(x=x, y=d, width=0.5, marker=dict(color=BLUE, cornerradius=3),
                           text=[f'<b>{v:+.3f}</b>'.replace('-', '−') for v in d], textposition='outside', textfont=dict(size=15, color=INK), cliponaxis=False,
                           hovertemplate=f'<b>%{{x}}</b><br>LightGBM minus {other.lower()}: %{{y:+.3f}}<extra></extra>'))
    fig.add_hline(y=0, line=dict(color=INK2, width=1.4))
    _base(fig, height=360, t=24, b=10)
    top = max(float(d.max()), 0.01)
    low = min(float(d.min()), 0.0)
    _axes(fig, y_title='LightGBM lead in score', y_fmt='.3f', y_range=[low - top * 0.15, top * 1.3])
    fig.update_xaxes(tickfont=dict(size=13, color=INK))
    tbl = pd.DataFrame({'Fold': x, 'LightGBM': [f'{v:.3f}' for v in cv['LightGBM']['folds']], other: [f'{v:.3f}' for v in cv[other]['folds']],
                        'Difference': [f'{v:+.3f}' for v in d]})
    return fig, tbl


def fig_tuning_range(R, models=None):
    """Box plots: the spread of the six tuning scores for each model (the tick label gives the weakest and best setting)."""
    tune = R['tuning']
    names = [n for n in ['Random forest', 'LightGBM'] if n in tune and (models is None or n in models)]
    fig = go.Figure()
    allv, rows = [], []
    for n in names:
        v = np.array([r['score'] for r in tune[n]])
        allv += list(v)
        fig.add_trace(go.Box(y=v, x=[f'{n}<br>{v.min():.3f} to {v.max():.3f}'] * len(v), name=n, boxpoints=False, whiskerwidth=0.6,
                             line=dict(color=BOX_COLOR[n], width=2.4), fillcolor=_rgba(BOX_COLOR[n], 0.35), width=0.4,
                             hovertemplate=f'<b>{n}</b><br>Median %{{median:.3f}}<br>Best %{{max:.3f}}<br>Weakest %{{min:.3f}}<extra></extra>'))
        rows.append({'Model': n, 'Weakest setting': f'{v.min():.4f}', 'Middle': f'{np.median(v):.4f}', 'Best setting': f'{v.max():.4f}'})
    lo, hi = (min(allv), max(allv)) if allv else (0.58, 0.60)
    _base(fig, height=360, t=10, b=10, l=96)
    fig.update_layout(showlegend=False)
    _axes(fig, y_title='Validation score (macro-F1)', y_fmt='.3f', y_range=[lo - 0.003, hi + 0.003])
    fig.update_xaxes(tickfont=dict(size=13, color=INK))
    return fig, pd.DataFrame(rows)


def settings_table(R, model):
    """The six tuning settings of one model, best first, as a small table in plain words."""
    out = []
    for i, r in enumerate(R['tuning'][model], 1):
        s = r['settings']
        row = {'Rank': i, 'Score (macro-F1)': f"{r['score']:.4f}"}
        if model == 'Random forest':
            try:
                feats = f"{float(s['max_features']):.0%}"
            except ValueError:
                nf = len(R['features'])
                feats = f'square root ({max(1, int(nf ** 0.5))} of {nf})'
            row.update({'Smallest leaf (songs)': s['min_samples_leaf'], 'Features tried at each split': feats})
        else:
            row.update({'Leaves per tree': s['num_leaves'], 'Learning rate': s['learning_rate'], 'Smallest leaf (songs)': s['min_child_samples'],
                        'Features used per tree': f"{float(s['colsample_bytree']):.0%}", 'Regularization': s['reg_lambda']})
        out.append(row)
    return pd.DataFrame(out)


def fig_recall_by_era(R, selected=None):
    """Grouped bars: the share of each era's test songs that each model placed in the right era."""
    rec = R['final_detail']['recall']
    eras = [e['label'] for e in R['eras']]
    fig = go.Figure()
    for n in _pick(selected):
        label, color = MODEL_LOOK[n][0], BOX_COLOR[n]
        bold = n == 'LightGBM'
        fig.add_trace(go.Bar(x=eras, y=rec[n], name=label, marker=dict(color=color, cornerradius=2),
                             text=[f'<b>{v:.0%}</b>' if bold else f'{v:.0%}' for v in rec[n]], textposition='outside', textfont=dict(size=12, color=INK), cliponaxis=False,
                             hovertemplate=f'<b>%{{x}}</b><br>{label}: %{{y:.1%}} placed in the right era<extra></extra>'))
    _base(fig, height=380, legend='top', t=70, b=10, l=64, entry=175)
    fig.update_layout(barmode='group', bargap=0.25)
    _axes(fig, y_title='Placed in the right era', y_fmt='.0%', y_range=[0, 0.92])
    fig.update_yaxes(tickvals=[0, 0.25, 0.5, 0.75])
    fig.update_xaxes(tickfont=dict(size=13, color=INK))
    tbl = pd.DataFrame({'Era': eras, **{MODEL_LOOK[n][0]: [f'{v:.1%}' for v in rec[n]] for n in _pick(selected)}})
    return fig, tbl


def fig_misses(R, era):
    """Bars: where LightGBM placed the test songs of one true era (the bar with the dark outline is the right era)."""
    eras = [e['label'] for e in R['eras']]
    i = eras.index(era)
    row = np.array(R['final_detail']['confusion'][i], dtype=float)
    share = row / row.sum()
    x = [f'{e}<br><b>(right era)</b>' if j == i else e for j, e in enumerate(eras)]
    fig = go.Figure(go.Bar(x=x, y=share, width=0.55,
                           marker=dict(color=[ERA_COLORS[j] for j in range(len(eras))], cornerradius=3,
                                       line=dict(color=[INK if j == i else 'rgba(0,0,0,0)' for j in range(len(eras))], width=3)),
                           text=[f'<b>{v:.0%}</b>' for v in share], textposition='outside', textfont=dict(size=16, color=INK), cliponaxis=False,
                           hovertext=[f'{int(row[j]):,} of {int(row.sum()):,} {era} songs were placed in {eras[j]}' for j in range(len(eras))], hoverinfo='text'))
    _base(fig, height=360, t=24, b=10)
    _axes(fig, y_title=f'Share of the {era} test songs', y_fmt='.0%', y_range=[0, max(0.45, float(share.max()) * 1.2)])
    fig.update_xaxes(title=dict(text='Era the model chose', font=dict(size=14, color=INK2), standoff=10), tickfont=dict(size=13, color=INK))
    tbl = pd.DataFrame({'Era the model chose': eras, 'Songs': [f'{int(v):,}' for v in row], f'Share of the {era} test songs': [f'{v:.1%}' for v in share]})
    return fig, tbl


def fig_example_probs(R, ex, model='LightGBM'):
    """Bars: the chance one model gave each era for one example song. The solid, outlined bar is the era it chose; the tick label marks the true era."""
    eras = [e['label'] for e in R['eras']]
    probs = [float(v) for v in ex['models'][model]['probs']]
    pi, ti = int(np.argmax(probs)), eras.index(ex['era'])
    x = [f'{e}<br><b>(true era)</b>' if i == ti else e for i, e in enumerate(eras)]
    fig = go.Figure(go.Bar(x=x, y=probs, width=0.55,
                           marker=dict(color=[ERA_COLORS[i] for i in range(len(eras))], opacity=[1.0 if i == pi else 0.35 for i in range(len(eras))], cornerradius=3,
                                       line=dict(color=[INK if i == pi else 'rgba(0,0,0,0)' for i in range(len(eras))], width=3)),
                           text=[('<b>' if i == pi else '') + ('<1%' if v < 0.005 else f'{v:.0%}') + ('</b>' if i == pi else '') for i, v in enumerate(probs)],
                           textposition='outside', textfont=dict(size=16, color=INK), cliponaxis=False,
                           hovertext=[f'{model} gave {eras[i]} a {v:.1%} chance' for i, v in enumerate(probs)], hoverinfo='text'))
    _base(fig, height=330, t=24, b=10)
    _axes(fig, y_title='Chance the model gave each era', y_fmt='.0%', y_range=[0, 1.08])
    fig.update_yaxes(tickvals=[0, 0.25, 0.5, 0.75, 1.0])
    fig.update_xaxes(tickfont=dict(size=13, color=INK))
    tbl = pd.DataFrame({'Era': eras, f'Chance {model} gave it': [f'{v:.1%}' for v in probs]})
    return fig, tbl


def fig_example_models(R, ex):
    """Bars: the chance each of the three compared models gave to the song's true era (same model colors as the comparison and final-test charts)."""
    eras = [e['label'] for e in R['eras']]
    ti = eras.index(ex['era'])
    names = [n for n in MODEL_ORDER if n in ex['models']]
    vals = [float(ex['models'][n]['probs'][ti]) for n in names]
    fig = go.Figure(go.Bar(x=['LightGBM<br>(chosen model)' if n == 'LightGBM' else n.replace(' ', '<br>') for n in names], y=vals, width=0.5,
                           marker=dict(color=[MODEL_LOOK[n][1] for n in names], cornerradius=3),
                           text=[f'<b>{v:.0%}</b>' for v in vals], textposition='outside', textfont=dict(size=16, color=INK), cliponaxis=False,
                           hovertext=[f'{n} gave {ex["era"]} a {v:.1%} chance' for n, v in zip(names, vals)], hoverinfo='text'))
    _base(fig, height=330, t=24, b=10)
    _axes(fig, y_title=f'Chance given to {ex["era"]}', y_fmt='.0%', y_range=[0, 1.1])
    fig.update_yaxes(tickvals=[0, 0.25, 0.5, 0.75, 1.0])
    fig.update_xaxes(tickfont=dict(size=13, color=INK))
    tbl = pd.DataFrame({'Model': names, f'Chance given to {ex["era"]}': [f'{v:.1%}' for v in vals], 'Era it chose': [ex['models'][n]['pred'] for n in names]})
    return fig, tbl


def fig_example_sound(R, ex, n=5):
    """Horizontal bars: where one example song falls among all songs on the measurements the model relied on most (50% = a typical song)."""
    feats = [d['feature'] for d in R['permutation'] if d['feature'] in ex['pct']][:n]
    nice = R['nice']
    vals = [float(ex['pct'][f]) for f in feats]
    labels = [nice[f] for f in feats]
    fig = go.Figure(go.Bar(y=labels[::-1], x=vals[::-1], orientation='h', width=0.55, marker=dict(color=INK2, cornerradius=3),
                           text=[f'<b>{v:.0%}</b>' for v in vals[::-1]], textposition='outside', textfont=dict(size=15, color=INK), cliponaxis=False,
                           hovertext=[f'{l}: higher than {v:.0%} of all songs' for l, v in zip(labels[::-1], vals[::-1])], hoverinfo='text'))
    fig.add_vline(x=0.5, line=dict(color=INK2, width=1.4, dash='dash'))
    _base(fig, height=330, t=24, b=10, l=10)
    _axes(fig, x_title='Share of all songs it is higher than', x_grid=True, y_grid=False, x_fmt='.0%', x_range=[0, 1.12])
    fig.update_xaxes(tickvals=[0, 0.25, 0.5, 0.75, 1.0])
    fig.update_yaxes(tickfont=dict(size=13, color=INK))
    tbl = pd.DataFrame({'Measurement': labels, 'Value': [f"{ex['values'][f]:.3g}" for f in feats], 'Higher than this share of all songs': [f'{v:.0%}' for v in vals]})
    return fig, tbl


def fig_accuracy_by_year(R, y0=None, y1=None, edges=True):
    """Line: the share of the final test songs from each release year that LightGBM placed in the right era. Dashed lines = where one era ends."""
    b = R['by_year']
    years, acc, n = np.array(b['year']), np.array(b['accuracy']), np.array(b['songs'])
    y0 = int(years.min()) if y0 is None else int(y0)
    y1 = int(years.max()) if y1 is None else int(y1)
    m = (years >= y0) & (years <= y1)
    eras = [e['label'] for e in R['eras']]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years[m], y=acc[m], mode='lines', name='Songs from that year    ', line=dict(color=BLUE, width=3.2), customdata=n[m],
                             hovertemplate='<b>%{x}</b><br>%{y:.0%} placed in the right era<br>%{customdata:,} test songs<extra></extra>'))
    fig.add_trace(go.Scatter(x=[y0, y1], y=[R['accuracy']] * 2, mode='lines', name=f'All test songs: {R["accuracy"]:.0%}', line=dict(color=INK2, width=1.6, dash='dash'),
                             hoverinfo='skip'))
    if edges:
        bounds = b['boundaries']
        for bd in bounds:
            if y0 < bd <= y1:
                fig.add_vline(x=bd - 0.5, line=dict(color=AXIS, width=1.4, dash='dot'))
        cuts = [y0 - 0.5] + [bd - 0.5 for bd in bounds if y0 < bd <= y1] + [y1 + 0.5]
        first = sum(y0 >= bd for bd in bounds)
        for k in range(len(cuts) - 1):
            if cuts[k + 1] - cuts[k] >= 7:
                fig.add_annotation(x=(cuts[k] + cuts[k + 1]) / 2, y=1.0, yref='paper', yanchor='bottom', text=eras[first + k], showarrow=False, font=dict(size=13, color=INK2))
    _base(fig, height=360, t=26, b=10)
    fig.update_layout(showlegend=False)
    _axes(fig, x_title='Release year', y_title='Placed in the right era', y_fmt='.0%', y_range=[0.3, 1.0])
    fig.update_xaxes(range=[y0 - 0.5, y1 + 0.5])
    tbl = pd.DataFrame({'Year': years[m], 'Test songs': n[m], 'Placed in the right era': [f'{v:.1%}' for v in acc[m]]})
    return fig, tbl


# ---------------------------------------------------------------- chapter 3: what the model listens for
def fig_importance(R):
    nice = R['nice']
    p = R['permutation']
    names = [nice[d['feature']] for d in p]
    vals = [d['mean'] * 100 for d in p]
    sds = [d['std'] * 100 for d in p]
    shown = [max(v, 0.0) for v in vals]
    fig = go.Figure(go.Bar(y=names, x=shown, orientation='h', marker=dict(color=BLUE, cornerradius=3),
                           text=[f'{(round(v, 1) or 0.0):.1f}' for v in shown], textposition='outside', textfont=dict(size=13, color=INK), cliponaxis=False,
                           customdata=np.c_[vals, sds], hovertemplate='<b>%{y}</b><br>The score drops by %{customdata[0]:.1f} points when shuffled (± %{customdata[1]:.1f})<extra></extra>'))
    _base(fig, height=470, l=10, r=30, t=10)
    _axes(fig, x_title='Score drop when shuffled (points of macro-F1)', x_grid=True, y_grid=False, x_range=[0, max(vals) * 1.15])
    fig.update_yaxes(autorange='reversed', tickfont=dict(size=14, color=INK))
    fig.update_traces(width=0.62)
    tbl = pd.DataFrame({'Feature': names, 'Score drop (points)': [round(v, 1) for v in vals], 'Variation across repeats (±)': [round(s, 1) for s in sds]})
    return fig, tbl


def fig_shap_by_era(R, top=6):
    nice = R['nice']
    feats = list(R['shap_overall'].keys())[:top]
    fig = go.Figure()
    for i, era in enumerate(R['shap_mean_abs']):
        vals = [R['shap_mean_abs'][era][f] for f in feats]
        fig.add_trace(go.Bar(y=[nice[f] for f in feats], x=vals, orientation='h', name=era, marker=dict(color=ERA_COLORS[i], cornerradius=2),
                             hovertemplate=f'<b>%{{y}}</b><br>Average push on the {era} score: %{{x:.2f}}<extra></extra>'))
    _base(fig, height=470, legend='bottom-left', l=10, r=20, t=10, entry=60, legend_title='Push toward:  ')
    fig.update_layout(bargap=0.28, bargroupgap=0.05, barmode='group')
    _axes(fig, x_title='Average size of the push (SHAP value)', x_grid=True, y_grid=False)
    fig.update_yaxes(autorange='reversed', tickfont=dict(size=14, color=INK))
    fig.update_layout(legend=dict(traceorder='normal'))
    rows = [{'Feature': nice[f], **{era: round(R['shap_mean_abs'][era][f], 3) for era in R['shap_mean_abs']}} for f in feats]
    return fig, pd.DataFrame(rows)


def fig_effect(effects, f, nice):
    e = effects[f]
    x = np.array(e['x'])
    fig = go.Figure()
    ends = []
    eras = list(e['y'].keys())
    for i, era in enumerate(eras):
        y = np.array(e['y'][era])
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name=era, line=dict(color=ERA_COLORS[i], width=3.2),
                                 hovertemplate=f'<b>{era}</b><br>{nice[f]}: %{{x:.2f}}<br>Push: %{{y:+.2f}}<extra></extra>'))
        ends.append(float(y[-1]))
    span = max(max(np.array(v).max() for v in e['y'].values()) - min(np.array(v).min() for v in e['y'].values()), 1e-6)
    fig.add_hline(y=0, line=dict(color=INK2, width=1.4))
    for era, yy in zip(eras, _spread(ends, span * 0.07)):
        fig.add_annotation(x=x[-1], y=yy, text=era, xanchor='left', xshift=8, showarrow=False, font=dict(size=13, color=INK))
    _base(fig, height=440, legend='bottom', r=80, t=10, b=10)
    _axes(fig, x_title=AXIS_LABEL.get(f, f'{nice[f]} (scale 0 to 1)'), y_title='Push toward the era (SHAP value)', x_grid=False)
    tbl = pd.DataFrame({AXIS_LABEL.get(f, nice[f]): np.round(x, 3), **{era: np.round(e['y'][era], 3) for era in eras}})
    return fig, tbl


# ---------------------------------------------------------------- chapter 4: where it goes wrong
def fig_by_year(R):
    by = R['by_year']
    years, acc = np.array(by['year']), np.array(by['accuracy'])
    labels = [e['label'] for e in R['eras']]
    fig = go.Figure(go.Scatter(x=years, y=acc, mode='lines', line=dict(color=BLUE, width=3.2),
                               customdata=by['songs'], hovertemplate='<b>%{x}</b><br>%{y:.0%} of test songs placed in the right era<br>(%{customdata:,} test songs)<extra></extra>'))
    fig.add_hline(y=R['accuracy'], line=dict(color=INK2, width=1.2, dash='dot'), annotation_text=f"All years: {R['accuracy']:.0%}", annotation_position='bottom left',
                  annotation_font=dict(size=13, color=INK2))
    _era_markers(fig, by['boundaries'], labels, years.min(), years.max())
    _base(fig, height=420, t=26)
    _axes(fig, x_title='Release year', y_title='Songs placed in the right era', y_fmt='.0%', y_range=[0, 1.0], x_range=[years.min(), years.max()])
    tbl = pd.DataFrame({'Release year': years, 'Placed in the right era (3-year average)': [f'{a:.0%}' for a in acc], 'Test songs': by['songs']})
    return fig, tbl


def fig_violin(R):
    fig = go.Figure()
    xs = []
    for i, (era, v) in enumerate(R['violin'].items()):
        lab = f'<b>{era}</b>'
        xs.append(lab)
        fig.add_trace(go.Violin(y=v['sample'], x0=lab, name=era, spanmode='hard', points=False, line=dict(color=ERA_COLORS[i], width=1),
                                fillcolor=ERA_COLORS[i], opacity=0.95, width=0.9, scalemode='width', box=dict(visible=True, width=0.14, fillcolor='white', line=dict(color=INK, width=1.5)),
                                meanline=dict(visible=False), hoveron='violins',
                                hovertemplate=f'<b>{era} songs</b><br>Estimated release year: %{{y:.0f}}<extra></extra>'))
        fig.add_annotation(x=lab, y=v['median'], text=f"<b>{v['median']:.0f}</b>", xanchor='left', xshift=12, showarrow=False, bgcolor='rgba(255,255,255,0.9)',
                           borderpad=2, font=dict(size=13, color=INK))
    _base(fig, height=430, t=10)
    fig.update_layout(violinmode='overlay', showlegend=False)
    _axes(fig, x_title='True era of the song (number = median estimate)', y_title="Model's estimated release year")
    fig.update_xaxes(tickangle=0)
    tbl = pd.DataFrame({'True era': list(R['violin'].keys()), 'Median estimated year': [round(v['median']) for v in R['violin'].values()]})
    return fig, tbl


# ================================================================ extra visuals (histograms, ROC, flows, year estimates, calibration, training)
def fmt_med(f, v):
    """A value of a sound measurement with its unit (song length is already in minutes in the distribution data)."""
    if f == 'loudness': return f'{v:.1f} dB'.replace('-', '\u2212')
    if f == 'tempo': return f'{v:.0f} BPM'
    if f == 'duration_ms': return f'{v:.1f} min'
    return f'{v:.2f}'


def dist_summary(D, f, eras):
    """Medians per era, and how much the oldest and newest era overlap on this measurement (0% = no overlap, 100% = identical)."""
    d = D[f]
    a, b = np.array(d['share'][eras[0]]), np.array(d['share'][eras[-1]])
    return {'median': d['median'], 'overlap': float(np.minimum(a / a.sum(), b / b.sum()).sum())}


def fig_distributions(D, f, nice, eras):
    """Histogram of one sound measurement, one row per era (same scales, so rows can be compared)."""
    d = D[f]
    edges = np.array(d['edges'])
    centers, width = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
    K = len(eras)
    ymax = max(max(d['share'][e]) for e in eras)
    top = ymax * 1.28
    step = next((s for s in (0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5) if top / s <= 3.2), 1.0)
    fig = make_subplots(rows=K, cols=1, shared_xaxes=True, vertical_spacing=0.035)
    rng = edges[-1] - edges[0]
    for i, era in enumerate(eras):
        share = np.array(d['share'][era])
        ranges = [f'{fmt_med(f, lo)} to {fmt_med(f, hi)}' for lo, hi in zip(edges[:-1], edges[1:])]
        fig.add_trace(go.Bar(x=centers, y=share, width=width, marker=dict(color=ERA_COLORS[i], line=dict(width=0)), showlegend=False, customdata=ranges,
                             hovertemplate=f'<b>{era}</b><br>%{{customdata}}<br>%{{y:.1%}} of this era\'s songs<extra></extra>'), row=i + 1, col=1)
        m = d['median'][era]
        ax = '' if i == 0 else str(i + 1)
        fig.add_shape(type='line', x0=m, x1=m, y0=0, y1=top, xref=f'x{ax}', yref=f'y{ax}', line=dict(color=INK, width=2, dash='dash'))
        right_side = m < edges[0] + rng * 0.62
        fig.add_annotation(x=m, y=top, xref=f'x{ax}', yref=f'y{ax}', text=f'median {fmt_med(f, m)}', showarrow=False, yanchor='top',
                           xanchor='left' if right_side else 'right', xshift=6 if right_side else -6, font=dict(size=13, color=INK),
                           bgcolor='rgba(255,255,255,0.85)', borderpad=2)
        fig.add_annotation(x=0, y=0.5, xref='paper', yref=f'y{ax} domain', text=f'<b>{era}</b>', showarrow=False, xanchor='right', xshift=-52, font=dict(size=14, color=INK))
    _base(fig, height=620, l=110, r=20, t=8, b=10)
    fig.update_layout(bargap=0.04)
    _axes(fig, y_range=[0, top])
    fig.update_yaxes(tickformat='.0%', tickvals=list(np.arange(0, top, step)), automargin=False)
    fig.update_xaxes(range=[edges[0], edges[-1]], tickformat='.0f' if f in ('loudness', 'tempo', 'duration_ms') else '.1f', automargin=True)
    fig.update_xaxes(title=dict(text=AXIS_LABEL.get(f, f'{nice[f].replace(" (valence)", "")} (scale 0 to 1)'), font=dict(size=14, color=INK2), standoff=10), row=K, col=1)
    tbl = pd.DataFrame({'Range': [f'{fmt_med(f, lo)} to {fmt_med(f, hi)}' for lo, hi in zip(edges[:-1], edges[1:])],
                        **{e: [f'{v:.1%}' for v in d['share'][e]] for e in eras}})
    return fig, tbl


def fig_roc(E, eras):
    """One line per era: how many songs of the era the model finds against how many songs of other eras it wrongly flags."""
    fig = go.Figure()
    rows = []
    for i, era in enumerate(eras):
        r = E['roc'][era]
        fig.add_trace(go.Scatter(x=r['fpr'], y=r['tpr'], mode='lines', name=f"{era}  (AUC {r['auc']:.2f})\u00a0\u00a0\u00a0\u00a0", line=dict(color=ERA_COLORS[i], width=3.4),
                                 hovertemplate=f"<b>{era}</b><br>Wrongly flagging %{{x:.0%}} of other-era songs<br>finds %{{y:.0%}} of {era} songs<extra></extra>"))
        rows.append({'Era': era, 'AUC': round(r['auc'], 3), 'Songs of the era found when 10% of other songs are wrongly flagged': f"{r['tpr'][10]:.0%}"})
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random guessing\u00a0\u00a0\u00a0\u00a0', line=dict(color=GREY, width=1.8, dash='dash'), hoverinfo='skip'))
    _base(fig, height=400, legend='inside', t=10, b=10)
    _axes(fig, x_title='Other-era songs wrongly flagged', y_title="Songs of the era found", x_grid=True, x_fmt='.0%', y_fmt='.0%', x_range=[-0.015, 1.015], y_range=[-0.015, 1.03])
    fig.update_xaxes(tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    fig.update_yaxes(tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0])
    return fig, pd.DataFrame(rows)


def fig_eras_off(E, eras):
    """How many eras away from the true era the model's answer is (0 = right era). Built from the counts of the final test."""
    cnt = np.array(E['flows']['counts'], dtype=float)
    K = len(eras)
    offsets = list(range(-(K - 1), K))
    share = [float(sum(cnt[i, i + o] for i in range(K) if 0 <= i + o < K) / cnt.sum()) for o in offsets]
    names = {0: 'Right era'}
    for o in offsets:
        if o:
            names[o] = f"{abs(o)} era{'s' if abs(o) > 1 else ''} too {'early' if o < 0 else 'late'}"
    colors = [BLUE if o == 0 else GREY for o in offsets]
    fig = go.Figure(go.Bar(x=offsets, y=share, width=0.5, marker=dict(color=colors, cornerradius=3), customdata=[names[o] for o in offsets],
                           text=[f'{v:.0%}' if v >= 0.005 else '<1%' for v in share], textposition='outside', textfont=dict(size=15, color=INK), cliponaxis=False,
                           hovertemplate='<b>%{customdata}</b><br>%{y:.1%} of test songs<extra></extra>'))
    _base(fig, height=400, t=24)
    _axes(fig, y_title='Share of test songs', y_fmt='.0%', y_range=[0, max(share) * 1.18], x_range=[-3.6, 3.6])
    fig.update_xaxes(tickvals=offsets, ticktext=[names[o].replace(' too ', '<br>too ') if o else '<b>Right<br>era</b>' for o in offsets], tickfont=dict(size=13, color=INK2))
    tbl = pd.DataFrame({'Answer': [names[o] for o in offsets], 'Share of test songs': [f'{v:.1%}' for v in share]})
    return fig, tbl


def _smooth(years, values, span=3):
    s = pd.Series(np.asarray(values, dtype=float), index=np.asarray(years, dtype=int))
    s = s.reindex(range(int(s.index.min()), int(s.index.max()) + 1))
    return s.index.values, s.rolling(span, center=True, min_periods=1).mean().where(s.notna()).values


def year_band_data(E, min_songs=200):
    """Smoothed median estimate and middle half for each release year that has enough test songs."""
    yb = E['year_band']
    n_by_year = dict(zip(yb['year'], yb['songs']))
    last = max(yb['year'])
    first = last                                            # go back from the newest year until a year has too few test songs
    while n_by_year.get(first - 1, 0) >= min_songs:
        first -= 1
    keep = [i for i, y in enumerate(yb['year']) if first <= y <= last]
    yrs = [yb['year'][i] for i in keep]
    out = {}
    for k in ('median', 'q25', 'q75'):
        yy, out[k] = _smooth(yrs, [yb[k][i] for i in keep])
    out['year'] = yy
    out['songs'] = pd.Series([yb['songs'][i] for i in keep], index=yrs).reindex(yy).fillna(0).astype(int).values
    return out


def fig_year_band(E):
    """The model's estimated release year against the true release year."""
    b = year_band_data(E)
    yrs, med, q25, q75, songs = b['year'], b['median'], b['q25'], b['q75'], b['songs']
    lo = int(yrs.min() // 10 * 10)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yrs, y=q75, mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip', connectgaps=False))
    fig.add_trace(go.Scatter(x=yrs, y=q25, mode='lines', line=dict(width=0), fill='tonexty', fillcolor=_rgba(BLUE, 0.2), name='Middle half of songs\u00a0\u00a0\u00a0\u00a0', hoverinfo='skip', connectgaps=False, legendrank=2))
    fig.add_trace(go.Scatter(x=yrs, y=med, mode='lines', name='Median estimate\u00a0\u00a0\u00a0\u00a0', line=dict(color=BLUE, width=3.4), connectgaps=False, legendrank=1,
                             customdata=np.c_[q25, q75, songs], hovertemplate="<b>Songs released in %{x}</b><br>Median estimate: %{y:.0f}<br>Middle half of songs: %{customdata[0]:.0f} to %{customdata[1]:.0f}<br>(%{customdata[2]:,} test songs)<extra></extra>"))
    fig.add_trace(go.Scatter(x=[lo, 2025], y=[lo, 2025], mode='lines', name='Perfect estimate\u00a0\u00a0\u00a0\u00a0', line=dict(color=GREY, width=1.8, dash='dash'), hoverinfo='skip', legendrank=3))
    _base(fig, height=420, legend='inside', t=10, b=10)
    _axes(fig, x_title='True release year', y_title="Model's estimated year", x_grid=True, x_fmt='d', y_fmt='d', x_range=[lo, 2025], y_range=[lo, 2025])
    fig.update_xaxes(dtick=20)
    fig.update_yaxes(dtick=20)
    tbl = pd.DataFrame({'Release year': yrs, 'Median estimate': np.round(med, 0), 'Middle half starts': np.round(q25, 0), 'Middle half ends': np.round(q75, 0), 'Test songs': songs})
    return fig, tbl.dropna()


def fig_year_error_hist(E):
    """Histogram of how many years off the estimate is. The blue bars hold the closest half of the songs."""
    ye = E['year_error']
    edges, share = np.array(ye['edges']), np.array(ye['share'])
    centers = (edges[:-1] + edges[1:]) / 2
    med, p80 = ye['median'], ye['p80']
    colors = [BLUE if c < med else GREY for c in centers]
    fig = go.Figure(go.Bar(x=centers, y=share, width=1.0, marker=dict(color=colors, line=dict(width=0)), customdata=[f'{lo:.0f} to {hi:.0f} years off' for lo, hi in zip(edges[:-1], edges[1:-1])] + [f'{edges[-2]:.0f} or more years off'],
                           hovertemplate='<b>%{customdata}</b><br>%{y:.1%} of test songs<extra></extra>'))
    ymax = share.max() * 1.22
    fig.add_shape(type='line', x0=med, x1=med, y0=0, y1=ymax, line=dict(color=INK, width=2, dash='dash'))
    fig.add_shape(type='line', x0=p80, x1=p80, y0=0, y1=ymax, line=dict(color=INK2, width=1.6, dash='dash'))
    fig.add_annotation(x=med, y=ymax, text=f'<b>Half</b> are within {med:.0f} years', showarrow=False, xanchor='left', xshift=10, yanchor='top', font=dict(size=14, color=INK))
    fig.add_annotation(x=p80, y=ymax * 0.62, text=f'<b>8 in 10</b> are within {p80:.0f} years', showarrow=False, xanchor='left', xshift=10, yanchor='top', font=dict(size=14, color=INK))
    fig.add_annotation(x=edges[-1], y=share[-1] + ymax * 0.12, text=f'{edges[-2]:.0f}+ years<br>(grouped)', showarrow=False, xanchor='right', yanchor='bottom', align='right', font=dict(size=12, color=INK2))
    _base(fig, height=430, t=10, b=10)
    fig.update_layout(bargap=0.04)
    _axes(fig, x_title='Years between the estimate and the true year', y_title='Share of test songs', y_fmt='.0%', y_range=[0, ymax], x_range=[0, 45])
    fig.update_xaxes(dtick=5)
    tbl = pd.DataFrame({'Years off': [f'{lo:.0f} to {hi:.0f}' for lo, hi in zip(edges[:-1], edges[1:])], 'Share of test songs': [f'{v:.1%}' for v in share]})
    return fig, tbl


def fig_calibration(E):
    """When the model says it is X% sure, how often is it right?"""
    cal = E['calibration']['bins']
    x = [c['confidence'] for c in cal]
    y = [c['accuracy'] for c in cal]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.2, 1], y=[0.2, 1], mode='lines', name='Perfect match\u00a0\u00a0\u00a0\u00a0', line=dict(color=GREY, width=1.8, dash='dash'), hoverinfo='skip', legendrank=2))
    fig.add_trace(go.Scatter(x=x, y=y, mode='lines+markers', name='The model\u00a0\u00a0\u00a0\u00a0', legendrank=1, line=dict(color=BLUE, width=3.4), marker=dict(size=9, color=BLUE, line=dict(color='white', width=2)),
                             customdata=[c['songs'] for c in cal],
                             hovertemplate='<b>When the model is about %{x:.0%} sure</b><br>it is right %{y:.0%} of the time<br>(%{customdata:,} test songs)<extra></extra>'))
    _base(fig, height=420, legend='inside', t=10, b=10)
    _axes(fig, x_title='How sure the model says it is', y_title='How often it is right', x_grid=True, x_fmt='.0%', y_fmt='.0%', x_range=[0.2, 1.0], y_range=[0.2, 1.0])
    tbl = pd.DataFrame({'Confidence group': [f"{c['low']:.0%} to {c['high']:.0%}" for c in cal], 'Average confidence': [f'{v:.1%}' for v in x],
                        'Right answers': [f'{v:.1%}' for v in y], 'Test songs': [f"{c['songs']:,}" for c in cal]})
    return fig, tbl


def fig_training(E):
    """Model error after each added tree, on songs it learned from and on new songs from the tuning group."""
    t = E['training']
    trees = np.array(t['trees'])
    tr, va = np.array(t['train']), np.array(t['validation'])
    best = t['chosen_trees']
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=trees, y=va, mode='lines', name='New songs (tuning group)', line=dict(color=BLUE, width=3.4),
                             hovertemplate='<b>New songs</b><br>After %{x} trees: error %{y:.3f}<extra></extra>'))
    fig.add_trace(go.Scatter(x=trees, y=tr, mode='lines', name='Songs it learned from', line=dict(color=GREY, width=3.4, dash='dash'),
                             hovertemplate='<b>Songs it learned from</b><br>After %{x} trees: error %{y:.3f}<extra></extra>'))
    fig.add_shape(type='line', x0=best, x1=best, y0=0, y1=1, yref='paper', line=dict(color=INK, width=1.6, dash='dot'))
    top = max(va.max(), tr.max())
    fig.add_annotation(x=best, y=top * 0.99, text=f'<b>Training stopped here</b><br>{best} trees', showarrow=False, xanchor='right', xshift=-8, yanchor='top', align='right', font=dict(size=14, color=INK))
    for y_, c in ((va[-1], INK), (tr[-1], INK)):
        fig.add_annotation(x=trees[-1], y=y_, text=f'{y_:.2f}', xanchor='left', xshift=8, showarrow=False, font=dict(size=14, color=c))
    _base(fig, height=420, legend='bottom-left', r=50, t=10, b=10, entry=200)
    _axes(fig, x_title='Trees added to the model', y_title='Error (log loss)', x_grid=False, y_fmt='.1f', y_range=[min(va.min(), tr.min()) - 0.05, top + 0.03])
    fig.update_xaxes(range=[0, trees[-1] * 1.02], dtick=50)
    idx = sorted({0, 24, 49, 99, 149, 199, best - 1, len(trees) - 1})
    tbl = pd.DataFrame({'Trees': trees[idx], 'Error on new songs': np.round(va[idx], 3), 'Error on songs it learned from': np.round(tr[idx], 3)})
    return fig, tbl


# ---------------------------------------------------------------- how far can we trust it?
def fig_confidence(R):
    c = R['confidence']
    fig = go.Figure()
    spec = [('right', 'Songs placed in the<br>right era', BLUE), ('wrong', 'Songs placed in the<br>wrong era', INK2)]
    share = {'right': c['share_right'], 'wrong': 1 - c['share_right']}
    for key, lab, col in spec:
        s = c[key]
        label = f"{lab}<br><span style='font-size:12px;color:{INK2}'>({share[key]:.0%} of songs)</span>"
        fig.add_trace(go.Box(x=[label], q1=[s['q1']], median=[s['median']], q3=[s['q3']], lowerfence=[s['lower']], upperfence=[s['upper']],
                             fillcolor=_rgba(col, 0.30), line=dict(color=col, width=2.6), width=0.42, name=lab.replace('<br>', ' '),
                             hovertemplate=f"<b>{lab.replace('<br>', ' ')}</b><br>Median confidence: {s['median']:.0%}<br>Middle half of songs: {s['q1']:.0%} to {s['q3']:.0%}<extra></extra>"))
        fig.add_annotation(x=label, y=s['median'], text=f"median {s['median']:.0%}", xanchor='left', xshift=58, showarrow=False, font=dict(size=14, color=INK))
    _base(fig, height=420, t=10, r=70)
    fig.update_layout(showlegend=False)
    _axes(fig, y_title="Model's confidence in its answer", y_fmt='.0%', y_range=[0, 1.02])
    tbl = pd.DataFrame({'Group': ['Right era', 'Wrong era'], 'Lowest typical': [f"{c[k]['lower']:.0%}" for k in ('right', 'wrong')],
                        'Middle half starts': [f"{c[k]['q1']:.0%}" for k in ('right', 'wrong')], 'Median': [f"{c[k]['median']:.0%}" for k in ('right', 'wrong')],
                        'Middle half ends': [f"{c[k]['q3']:.0%}" for k in ('right', 'wrong')], 'Highest typical': [f"{c[k]['upper']:.0%}" for k in ('right', 'wrong')]})
    return fig, tbl


def fig_learning(R):
    lc = pd.DataFrame(R['learning_curve'])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lc['tracks'], y=lc['test'], mode='lines+markers', name='New songs (test set)', line=dict(color=BLUE, width=3), marker=dict(size=9, color=BLUE, line=dict(color='white', width=2)),
                             hovertemplate='<b>New songs</b><br>%{x:,} training songs: %{y:.1%} correct<extra></extra>'))
    fig.add_trace(go.Scatter(x=lc['tracks'], y=lc['train'], mode='lines+markers', name='Songs it learned from', line=dict(color=GREY, width=3, dash='dash'), marker=dict(size=9, color=GREY, line=dict(color='white', width=2)),
                             hovertemplate='<b>Songs it learned from</b><br>%{x:,} training songs: %{y:.1%} correct<extra></extra>'))
    for col, y_, c in (('test', lc['test'].iloc[-1], BLUE), ('train', lc['train'].iloc[-1], INK2)):
        fig.add_annotation(x=np.log10(lc['tracks'].iloc[-1]), y=y_, text=f'{y_:.0%}', xanchor='left', xshift=10, showarrow=False, font=dict(size=14, color=INK))
    fig.add_annotation(x=np.log10(lc['tracks'].iloc[0]), y=lc['test'].iloc[0], text=f"{lc['test'].iloc[0]:.0%}", yanchor='top', yshift=-12, showarrow=False, font=dict(size=14, color=INK))
    _base(fig, height=420, legend='bottom-left', r=60, t=10, entry=170)
    _axes(fig, x_title='Number of songs the model learned from', y_title='Songs placed in the right era', y_fmt='.0%',
          y_range=[lc['test'].min() - 0.08, lc['train'].max() + 0.06])
    fig.update_xaxes(type='log', tickvals=lc['tracks'], ticktext=[f'{n / 1000:.0f}K' for n in lc['tracks']], range=[np.log10(lc['tracks'].iloc[0]) - 0.12, np.log10(lc['tracks'].iloc[-1]) + 0.2])
    tbl = pd.DataFrame({'Training songs': lc['tracks'], 'New songs (test set)': [f'{v:.1%}' for v in lc['test']], 'Songs it learned from': [f'{v:.1%}' for v in lc['train']]})
    return fig, tbl
