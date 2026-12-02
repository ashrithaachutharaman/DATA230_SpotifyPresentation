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
def fig_models(R):
    """Average score (macro-F1) of each model across Jason's 5 artist-separated folds; lines show the spread between folds."""
    cv = R['cv']
    rows = {m['name']: m for m in R['models']}
    order = [BASE, 'Logistic regression', 'Random forest', 'LightGBM']
    labels = ['Random<br>guessing', 'Logistic<br>regression', 'Random<br>forest', 'LightGBM<br>(chosen model)']
    means = [cv[n]['mean'] for n in order]
    stds = [cv[n]['std'] for n in order]
    fig = go.Figure(go.Bar(x=labels, y=means, error_y=dict(type='data', array=stds, color=INK, thickness=1.6, width=6),
                           marker=dict(color=[AXIS, BLUE, BLUE, BLUE], cornerradius=4), customdata=stds,
                           hovertemplate='<b>%{x}</b><br>Average score %{y:.3f} (varies by \u00b1%{customdata:.3f} between folds)<extra></extra>'))
    for lab, m_, s_ in zip(labels, means, stds):
        fig.add_annotation(x=lab, y=m_ + s_, text=f'<b>{m_:.2f}</b>', showarrow=False, yshift=16, font=dict(size=18, color=INK))
    _base(fig, height=400, t=24)
    _axes(fig, y_title='Average score across the four eras', y_range=[0, max(m_ + s_ for m_, s_ in zip(means, stds)) + 0.12])
    fig.update_traces(width=0.46)
    tbl = pd.DataFrame({'Model': order, 'Average score (macro-F1)': [f'{v:.3f}' for v in means],
                        'Spread across the 5 folds (\u00b1)': [f'{v:.3f}' for v in stds],
                        'Final test: songs placed in the right era': [f"{rows[n]['accuracy']:.1%}" for n in order]})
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
