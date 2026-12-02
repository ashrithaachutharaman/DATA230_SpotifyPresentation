"""
Can a song's sound tell us its era? The machine learning experiments.
Streamlit dashboard for the four machine learning charts: class weights, model comparison, tuning and the final test.
Each step has controls, so you can change what the chart shows. It reads only outputs/ (see dashboards/build_dashboard_data.py) and src/style.py.

Run from the repo root:  streamlit run dashboards/streamlit_app.py
(The full six-chapter version, with the sound trends, importance and error analysis, is dashboards/streamlit_app_full.py.)
"""
import inspect
import json
import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))      # so `from src.style import ...` works wherever Streamlit is started
sys.path.insert(0, str(HERE))      # so `import charts` works too

import charts as C
st.set_page_config(page_title='Can a song\'s sound tell us its era?', page_icon='🎵', layout='wide', initial_sidebar_state='expanded')

# ------------------------------------------------------------------ look and feel
st.markdown("""
<style>
  .block-container {max-width: 1180px; padding-top: 1.6rem; padding-bottom: 4rem;}
  .hero-title {font-size: 2.4rem; font-weight: 800; line-height: 1.12; margin: 0 0 .5rem 0; color: #1f1f1f; letter-spacing: -0.01em;}
  .hero-sub {font-size: 1.15rem; color: #444; max-width: 52rem; line-height: 1.5; margin-bottom: 1.4rem;}
  .kpi-row {display: grid; gap: 1rem; margin-bottom: .4rem;}
  @media (max-width: 900px) {.kpi-row {grid-template-columns: 1fr 1fr !important;}}
  .kpi {border: 1px solid #e6e6e6; border-radius: 10px; padding: 14px 18px 12px 18px; background: #fff;}
  .kpi .num {font-size: 2.1rem; font-weight: 800; color: #257de0; line-height: 1;}
  .kpi .lbl {font-size: 1rem; color: #1f1f1f; margin-top: .5rem; font-weight: 700; line-height: 1.25;}
  .kpi .sub {font-size: .9rem; color: #6b6b6b; margin-top: .3rem; line-height: 1.4;}
  .side-gap {height: .6rem;}
  .chart-head {font-size: 1.3rem; font-weight: 700; color: #1f1f1f; line-height: 1.3; margin: 1.1rem 0 .25rem 0;}
  .chart-sub {font-size: .95rem; color: #6b6b6b; margin: 0 0 .7rem 0; line-height: 1.45;}
  .callout {border-left: 4px solid #257de0; background: #f3f7fd; padding: 14px 18px; border-radius: 4px; color: #1f1f1f; line-height: 1.55; margin: .8rem 0 .4rem 0;}
  .small {font-size: .92rem; color: #6b6b6b;}
  button[data-baseweb="tab"] {font-size: 1.05rem; font-weight: 700; padding: .6rem 1.1rem;}
</style>
""", unsafe_allow_html=True)

PLOT_CONFIG = {'displayModeBar': False, 'responsive': True}
_STRETCH_PLOT = {'width': 'stretch'} if 'width' in inspect.signature(st.plotly_chart).parameters else {'use_container_width': True}
_STRETCH_DF = {'width': 'stretch'} if 'width' in inspect.signature(st.dataframe).parameters else {'use_container_width': True}


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_results():
    return json.loads((ROOT / 'outputs' / 'dashboard' / 'results.json').read_text(encoding='utf-8'))


try:
    R = load_results()
except FileNotFoundError:
    st.error('The result file is missing. From the repo root, run `python dashboards/build_dashboard_data.py` once '
             '(it needs data/model_data.parquet, data/split.csv and the files saved by notebook 02 in outputs/), then reload this page.')
    st.stop()

if 'tuning' not in R:
    st.error('The result file is out of date (it has no tuning results). Run `python dashboards/build_dashboard_data.py` once, then reload this page.')
    st.stop()

ERAS = [e['label'] for e in R['eras']]
ERA0, ERA_LAST = ERAS[0], ERAS[-1]
CV = R['cv']
ROWS = {m['name']: m for m in R['models']}
TUNE = R['tuning']
T = R['train_by_year']
BASE = C.BASE
MODELS = C.MODEL_ORDER                       # LightGBM, Random forest, Logistic regression, Random guessing
REAL_MODELS = [m for m in MODELS if m != BASE]
N_FOLDS = len(CV['LightGBM']['folds'])
ACC, BASE_ACC, WITHIN = R['accuracy'], R['baseline_accuracy'], R['within_one']


# ------------------------------------------------------------------ small helpers
def head(title, sub=None):
    st.markdown(f'<div class="chart-head">{title}</div>' + (f'<div class="chart-sub">{sub}</div>' if sub else ''), unsafe_allow_html=True)


def show(fig_tbl, key):
    fig, tbl = fig_tbl
    st.plotly_chart(fig, config=PLOT_CONFIG, key=key, **_STRETCH_PLOT)
    if st.session_state.get('show_numbers'):
        with st.expander('The numbers behind this chart'):
            st.dataframe(tbl, hide_index=True, **_STRETCH_DF)


def callout(text):
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)


def card(num, label, sub=''):
    """One summary tile (big number, label, small text). The text may contain HTML."""
    st.markdown(f'<div class="kpi"><div class="num">{num}</div><div class="lbl">{label}</div><div class="sub">{sub}</div></div><div class="side-gap"></div>',
                unsafe_allow_html=True)


def kpi_row(tiles):
    cells = ''.join(f'<div class="kpi"><div class="num">{n}</div><div class="lbl">{l}</div><div class="sub">{t}</div></div>' for n, l, t in tiles)
    st.markdown(f'<div class="kpi-row" style="grid-template-columns: repeat({len(tiles)}, 1fr)">{cells}</div>', unsafe_allow_html=True)


def pick_many(label, options, default, key):
    """Several choices as clickable pills (a multiselect on older Streamlit versions). Always returns the choices in the order of `options`."""
    if hasattr(st, 'pills'):
        chosen = st.pills(label, options, selection_mode='multi', default=default, key=key)
    else:
        chosen = st.multiselect(label, options, default=default, key=key)
    return [o for o in options if o in (chosen or [])]


def pick_one(label, options, key, default=None):
    """One choice from a short row of buttons (radio buttons on older Streamlit versions)."""
    default = options[0] if default is None else default
    if hasattr(st, 'segmented_control'):
        chosen = st.segmented_control(label, options, selection_mode='single', default=default, key=key)
        return default if chosen is None else chosen
    return st.radio(label, options, index=options.index(default), horizontal=True, key=key)


def model_label(m):
    return m.lower() if m == BASE else m


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown('### How the test works')
    st.markdown(f"""<div class="small">
<b>1. Split by artist.</b> {R['n_train']:,} songs to train on and {R['n_test']:,} to test on. No artist is in both.<br><br>
<b>2. Compare models.</b> {N_FOLDS} rounds, each holding out different artists from the training songs.<br><br>
<b>3. Tune settings.</b> Six settings per model, scored on held-out validation songs.<br><br>
<b>4. Final test.</b> Each model is scored once on the test songs.
</div>""", unsafe_allow_html=True)
    st.divider()
    st.toggle('Show the numbers behind each chart', key='show_numbers')
    st.divider()
    st.markdown(f"""<div class="small">
{R['n_tracks']:,} Spotify tracks from {R['years'][0]} to {R['years'][1]}, by {R['n_artists']:,} artists. The model sees {len(R['features'])} sound measurements and predicts the <b>era</b>: {', '.join(ERAS)}.
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ top of the page
st.markdown('<div class="hero-title">How well can a model tell a song\'s era from its sound?</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Four steps took us from the raw songs to the final score. Use the controls in each step to change what the chart shows.</div>',
            unsafe_allow_html=True)
kpi_row([
    (f'{ACC:.0%}', 'of songs placed in the right era', f'Random guessing gets {BASE_ACC:.0%}'),
    (f'{WITHIN:.0%}', 'in the right era or the one next to it', f'Only {R["gap_model"][2]:.0%} are two or more eras off'),
    (f'{CV["LightGBM"]["mean"]:.2f}', 'average score in the model comparison', f'Random guessing scores {CV[BASE]["mean"]:.2f}'),
    (f'{R["n_test"]:,}', 'songs in the final test', 'All by artists the model never saw'),
])

tab1, tab2, tab3, tab4 = st.tabs(['1  Balance the eras', '2  Compare models', '3  Tune the settings', '4  Final test'])

# ================================================================== step 1: class weights
with tab1:
    c_era, c_view = st.columns([3, 2], gap='large')
    with c_era:
        era_pick = pick_one('Highlight an era', ['All eras'] + ERAS, key='era_pick')
    with c_view:
        view1 = pick_one('Show', ['Songs per year', 'Share of learning'], key='cw_view')
    hi = None if era_pick == 'All eras' else era_pick
    w, sh = T['era_weight'], T['era_share']
    after = [a * b for a, b in zip(sh, w)]
    left, right = st.columns([2.3, 1], gap='large')
    if view1 == 'Songs per year':
        with left:
            head('Early eras have fewer songs, so each song counts more',
                 'Songs used to train the model, by release year. Pick an era to highlight it.')
            show(C.fig_class_weights(R, hi), 'cw')
        with right:
            if hi is None:
                card(f'{w[0] / w[-1]:.0f}x', f'A {ERA0} song counts {w[0] / w[-1]:.0f} times as much as a {ERA_LAST} song',
                     f'The weight is {w[0]:.2f} for each {ERA0} song and {w[-1]:.2f} for each {ERA_LAST} song.')
            else:
                i = ERAS.index(hi)
                card(f'{w[i]:.1f}x', f'Each {hi} song counts {w[i]:.1f} times', f'{hi} is {sh[i]:.0%} of the training songs.')
    else:
        with left:
            head('Class weights give every era the same say',
                 'Share of the model\'s learning that each era gets, without and with class weights.')
            show(C.fig_weighted_share(R, hi), 'ws')
        with right:
            if hi is None:
                card(f'{after[0]:.0%}', 'share of the learning each era gets with class weights',
                     'Without them: ' + ', '.join(f'{v:.0%}' for v in sh) + f' for {", ".join(ERAS)}.')
            else:
                i = ERAS.index(hi)
                card(f'{sh[i]:.0%} to {after[i]:.0%}', f'{hi}: share of the learning, without and with class weights',
                     f'Each {hi} song counts {w[i]:.1f} times.')
    big2 = sh[-1] + sh[-2]
    callout(f'Without class weights, {ERAS[-2]} and {ERA_LAST} would make up {big2:.0%} of what the model learns from, and it could score well by mostly ignoring {ERA0}. '
            'With class weights, each era gets 25%. We also score with macro-F1, which counts all four eras equally.')

# ================================================================== step 2: model comparison
with tab2:
    c_a, c_b = st.columns([2.4, 1], gap='large')
    with c_a:
        sel = pick_many('Models to show', MODELS, MODELS, 'cmp_models')
    with c_b:
        view = pick_one('View', ['Each fold', 'Average'], 'cmp_view')
    if not sel:
        st.info('Pick at least one model above.')
    else:
        ranked = sorted(sel, key=lambda m: -CV[m]['mean'])
        top = ranked[0]
        if len(sel) == 1:
            title = f'{model_label(top).capitalize() if top == BASE else top} averages {CV[top]["mean"]:.2f}'
        else:
            title = f'{top} scores best ({CV[top]["mean"]:.2f})'
            if BASE in sel and top != BASE:
                title += f'; random guessing scores {CV[BASE]["mean"]:.2f}'
        head(title, f'Score (macro-F1) in {N_FOLDS} rounds. Each round holds out different artists, so the score is for artists the model has not seen. 1.00 would be perfect.'
             if view == 'Each fold' else
             f'Average score (macro-F1) over {N_FOLDS} rounds. The line on each bar shows how much the score moved from round to round.')
        left, right = st.columns([2.3, 1], gap='large')
        with left:
            show(C.fig_models(R, sel, 'fold' if view == 'Each fold' else 'mean'), 'cmp')
        with right:
            if len(sel) >= 2:
                best_each = [max(sel, key=lambda m: CV[m]['folds'][k]) for k in range(N_FOLDS)]
                wins = sum(b == top for b in best_each)
                runner = ranked[1]
                card(f'{wins} of {N_FOLDS}', f'rounds where {top} scored highest of the models shown',
                     f'Its average is {CV[top]["mean"] - CV[runner]["mean"]:.3f} higher than {model_label(runner)} ({CV[top]["mean"]:.3f} against {CV[runner]["mean"]:.3f}).')
            else:
                f = CV[top]['folds']
                card(f'{CV[top]["mean"]:.3f}', f'average score of {model_label(top)}', f'Between {min(f):.3f} and {max(f):.3f} across the {N_FOLDS} rounds.')
            if BASE in sel and len(sel) >= 2:
                card(f'{CV[BASE]["mean"]:.2f}', 'score of random guessing', 'The score every model has to beat.')

# ================================================================== step 3: tuning
with tab3:
    c_a, c_b = st.columns([1, 1.6], gap='large')
    with c_a:
        tsel = pick_many('Models to show', ['Random forest', 'LightGBM'], ['Random forest', 'LightGBM'], 'tune_models')
    with c_b:
        rank = st.slider('Look at one setting (1 = best, 6 = weakest)', 1, 6, 1, key='tune_rank')
    if not tsel:
        st.info('Pick at least one model above.')
    else:
        lo = {n: min(r['score'] for r in TUNE[n]) for n in tsel}
        hi_ = {n: max(r['score'] for r in TUNE[n]) for n in tsel}
        if len(tsel) == 2 and lo['LightGBM'] > hi_['Random forest']:
            title = 'Every LightGBM setting beat every random forest setting'
        elif len(tsel) == 2:
            title = 'LightGBM\'s best setting beat the random forest\'s best'
        else:
            n = tsel[0]
            title = f'Across six settings, {n} scored between {lo[n]:.3f} and {hi_[n]:.3f}'
        head(title, 'Six settings tried for each model, scored on held-out validation songs, not the test set. '
                    'The vertical axis is zoomed in, so small differences look bigger than they are.')
        left, right = st.columns([2.3, 1], gap='large')
        with left:
            show(C.fig_tuning(R, tsel, rank), 'tune')
        with right:
            for n in tsel:
                r = TUNE[n][rank - 1]
                card(f'{r["score"]:.3f}', f'{n}, setting {rank}', C.setting_text(n, r['settings'], len(R['features'])))
        st.markdown('<div class="small">Settings were tried on a sample of 120,000 training songs and scored on validation songs from artists not used to fit the model. '
                    'The test set was not touched.</div>', unsafe_allow_html=True)

# ================================================================== step 4: final test
with tab4:
    c_a, c_b = st.columns([1.3, 2], gap='large')
    with c_a:
        metric_label = pick_one('Count a song as correct if it is in the', ['Right era', 'Right or next era', 'Both'], 'final_metric', default='Both')
        metric = {'Right era': 'exact', 'Right or next era': 'near', 'Both': 'both'}[metric_label]
    with c_b:
        fsel = pick_many('Models to show', MODELS, MODELS, 'final_models')
    if not fsel:
        st.info('Pick at least one model above.')
    else:
        focus = 'LightGBM' if 'LightGBM' in fsel else max(fsel, key=lambda m: ROWS[m]['accuracy'])
        fe, fn = ROWS[focus]['accuracy'], ROWS[focus]['within_one']
        g_e, g_n = ROWS[BASE]['accuracy'], ROWS[BASE]['within_one']
        if metric == 'near':
            title = f'{focus} puts {fn:.0%} of songs in the right era or the next one'
        elif metric == 'exact':
            title = f'{focus} places {fe:.0%} of songs in the right era'
        else:
            title = f'{focus} places {fe:.0%} of songs in the right era and {fn:.0%} within one era'
        if BASE in fsel and focus != BASE:
            title += f'; random guessing gets {g_e:.0%}' if metric == 'exact' else (f'; random guessing gets {g_n:.0%}' if metric == 'near' else '')
        head(title, f'Share of the {R["n_test"]:,} test songs. Every test song is by an artist the model never saw while learning or tuning.')
        left, right = st.columns([2.3, 1], gap='large')
        with left:
            show(C.fig_final_test(R, fsel, metric), 'final')
        with right:
            guess = lambda v: f'Random guessing: {v:.0%}' if BASE in fsel and focus != BASE else ''
            if metric in ('exact', 'both'):
                card(f'{fe:.0%}', f'of test songs placed in the right era by {focus}', guess(g_e))
            if metric in ('near', 'both'):
                note = guess(g_n)
                if 'Random forest' in fsel and focus == 'LightGBM' and ROWS['Random forest']['within_one'] > fn:
                    note += ('<br>' if note else '') + f'Random forest is slightly higher here ({ROWS["Random forest"]["within_one"]:.0%} against {fn:.0%}).'
                card(f'{fn:.0%}', f'in the right era or the next one, by {focus}', note)
        callout(f'Each model was refit on all {R["n_train"]:,} training songs with its chosen settings and scored once on the {R["n_test"]:,} test songs. '
                'The score is for new artists, not only new songs.')
