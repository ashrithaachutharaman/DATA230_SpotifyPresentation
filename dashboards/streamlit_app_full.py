"""
A Visual History of Popular Music: How Has the Sound of Music Changed Over Time?
The FULL six-chapter dashboard (kept as a backup). The focused machine learning dashboard is dashboards/streamlit_app.py.

Run from the repo root:  streamlit run dashboards/streamlit_app_full.py
"""
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))      # so `from src.style import ...` works wherever Streamlit is started

import charts as C
st.set_page_config(page_title='How has the sound of music changed?', page_icon='🎵', layout='wide', initial_sidebar_state='expanded')

# ------------------------------------------------------------------ look and feel
st.markdown("""
<style>
  .block-container {max-width: 1180px; padding-top: 2.4rem; padding-bottom: 5rem;}
  html {scroll-behavior: smooth;}
  .hero-title {font-size: 2.6rem; font-weight: 800; line-height: 1.12; margin: 0 0 .6rem 0; color: #1f1f1f; letter-spacing: -0.01em;}
  .hero-sub {font-size: 1.2rem; color: #444; max-width: 52rem; line-height: 1.5; margin-bottom: 1.6rem;}
  .kpi-row {display: grid; gap: 1rem; margin-bottom: .4rem;}
  @media (max-width: 900px) {.kpi-row {grid-template-columns: 1fr 1fr !important;}}
  .kpi {border: 1px solid #e6e6e6; border-radius: 10px; padding: 18px 20px 16px 20px; background: #fff;}
  .kpi .num {font-size: 2.5rem; font-weight: 800; color: #257de0; line-height: 1;}
  .kpi .lbl {font-size: 1rem; color: #1f1f1f; margin-top: .5rem; font-weight: 700; line-height: 1.25;}
  .kpi .sub {font-size: .9rem; color: #6b6b6b; margin-top: .3rem; line-height: 1.4;}
  .chapter {font-size: .8rem; letter-spacing: .12em; text-transform: uppercase; color: #257de0; font-weight: 800; margin: 3.4rem 0 -.2rem 0; padding-top: 2rem; border-top: 1px solid #e6e6e6;}
  .chart-head {font-size: 1.2rem; font-weight: 700; color: #1f1f1f; line-height: 1.3; margin: 1.2rem 0 .25rem 0;}
  .chart-sub {font-size: .95rem; color: #6b6b6b; margin: 0 0 .7rem 0; line-height: 1.45;}
  .callout {border-left: 4px solid #257de0; background: #f3f7fd; padding: 14px 18px; border-radius: 4px; color: #1f1f1f; line-height: 1.55; margin: .6rem 0 .4rem 0;}
  .chip {display: inline-block; border: 1px solid #e6e6e6; border-radius: 999px; padding: 4px 14px 4px 10px; margin: 0 8px 8px 0; font-size: .95rem; background: #fff;}
  .chip i, .sw {display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 8px; vertical-align: -1px;}
  .small {font-size: .92rem; color: #6b6b6b;}
  .clean-table {width: 100%; max-width: 860px; border-collapse: collapse; font-size: .97rem; margin: .2rem 0 .8rem 0;}
  .clean-table th {text-align: right; font-weight: 700; color: #1f1f1f; border-bottom: 2px solid #1f1f1f; padding: 8px 12px;}
  .clean-table td {text-align: right; padding: 9px 12px; border-bottom: 1px solid #e6e6e6; color: #1f1f1f;}
  .clean-table th:first-child, .clean-table td:first-child {text-align: left;}
  .clean-table, .clean-table th, .clean-table td {border-left: 0 !important; border-right: 0 !important; border-top: 0 !important;}
  .clean-table th {border-bottom: 2px solid #1f1f1f !important;}
  .clean-table td {border-bottom: 1px solid #e6e6e6 !important;}
  section[data-testid="stSidebar"] a {text-decoration: none;}
</style>
""", unsafe_allow_html=True)

PLOT_CONFIG = {'displayModeBar': False, 'responsive': True}
_STRETCH_PLOT = {'width': 'stretch'} if 'width' in inspect.signature(st.plotly_chart).parameters else {'use_container_width': True}
_STRETCH_DF = {'width': 'stretch'} if 'width' in inspect.signature(st.dataframe).parameters else {'use_container_width': True}


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner=False)
def load_all():
    d = ROOT / 'outputs' / 'dashboard'
    R = json.loads((d / 'results.json').read_text(encoding='utf-8'))
    effects = json.loads((d / 'effects.json').read_text(encoding='utf-8'))
    trend = pd.read_csv(d / 'trend.csv')
    dist = json.loads((d / 'distributions.json').read_text(encoding='utf-8'))
    extra = json.loads((d / 'extra.json').read_text(encoding='utf-8'))
    return R, effects, trend, dist, extra


try:
    R, EFFECTS, TREND, DIST, EXTRA = load_all()
except FileNotFoundError:
    st.error('The result files are missing. From the repo root, run `python dashboards/build_dashboard_data.py` once '
             '(it needs data/model_data.parquet, data/split.csv and the files saved by notebook 02 in outputs/), then reload this page.')
    st.stop()

NICE = R['nice']
FEATS = R['features']
ERAS = [e['label'] for e in R['eras']]
CONT = [f for f in FEATS if f not in ('key', 'mode', 'time_signature')]
BOUNDS = R['by_year']['boundaries']
ERA_COLORS = C.ERA_COLORS

# text used in headlines
UP = {'loudness': 'louder', 'energy': 'more energetic', 'acousticness': 'more acoustic', 'danceability': 'more danceable',
      'valence': 'more positive in mood', 'duration_ms': 'longer'}
DOWN = {'loudness': 'quieter', 'energy': 'less energetic', 'acousticness': 'less acoustic', 'danceability': 'less danceable',
        'valence': 'less positive in mood', 'duration_ms': 'shorter'}
HIGHER = {'loudness': 'Louder songs', 'energy': 'Higher energy', 'acousticness': 'More acoustic sound', 'danceability': 'Higher danceability',
          'valence': 'A more positive mood', 'duration_ms': 'Longer songs', 'tempo': 'A faster tempo', 'speechiness': 'More spoken words',
          'liveness': 'More live sound', 'instrumentalness': 'Less singing (more instrumental)'}
TREND_FEATURES = ['loudness', 'energy', 'acousticness', 'danceability', 'valence', 'duration_ms']

_STATIC = {
    'class_weights': lambda: C.fig_class_weights(R), 'models': lambda: C.fig_models(R), 'final_test': lambda: C.fig_final_test(R), 'roc': lambda: C.fig_roc(EXTRA, ERAS), 'eras_off': lambda: C.fig_eras_off(EXTRA, ERAS),
    'importance': lambda: C.fig_importance(R), 'shap_era': lambda: C.fig_shap_by_era(R),
    'by_year': lambda: C.fig_by_year(R), 'year_band': lambda: C.fig_year_band(EXTRA),
    'year_err': lambda: C.fig_year_error_hist(EXTRA), 'violin': lambda: C.fig_violin(R),
    'confidence': lambda: C.fig_confidence(R), 'calibration': lambda: C.fig_calibration(EXTRA),
    'learning': lambda: C.fig_learning(R), 'training': lambda: C.fig_training(EXTRA),
}


@st.cache_data(show_spinner=False)
def static_chart(name):
    return _STATIC[name]()


# ------------------------------------------------------------------ small helpers
def head(title, sub=None):
    st.markdown(f'<div class="chart-head">{title}</div>' + (f'<div class="chart-sub">{sub}</div>' if sub else ''), unsafe_allow_html=True)


def show(fig_tbl, key):
    fig, tbl = fig_tbl
    st.plotly_chart(fig, config=PLOT_CONFIG, key=key, **_STRETCH_PLOT)
    if st.session_state.get('show_numbers'):
        with st.expander('The numbers behind this chart'):
            st.dataframe(tbl, hide_index=True, **_STRETCH_DF)


def chapter(num, title, anchor):
    st.markdown(f'<div class="chapter">Chapter {num}</div>', unsafe_allow_html=True)
    st.header(title, anchor=anchor, divider=False)


def callout(text):
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)


def join_and(parts):
    parts = [p for p in parts if p]
    return parts[0] if len(parts) == 1 else ', '.join(parts[:-1]) + ' and ' + parts[-1]


def table_html(header, rows):
    """A plain, clean table. header: list of column names; rows: list of lists of (already formatted) cells."""
    th = ''.join(f'<th>{h}</th>' for h in header)
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table class="clean-table"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>'


def kpi_row(tiles):
    """Equal-height summary tiles. tiles: list of (big number, label, small text); the number may contain HTML."""
    cells = ''.join(f'<div class="kpi"><div class="num">{n}</div><div class="lbl">{l}</div><div class="sub">{t}</div></div>' for n, l, t in tiles)
    st.markdown(f'<div class="kpi-row" style="grid-template-columns: repeat({len(tiles)}, 1fr)">{cells}</div>', unsafe_allow_html=True)


def signed(x, unit=' points'):
    return f'{x:+.0f}{unit}'.replace('-', '−')


nl = lambda f: NICE[f].replace(' (valence)', '').lower()
ERA0, ERA_LAST = ERAS[0], ERAS[-1]
ACC, BASE_ACC, WITHIN = R['accuracy'], R['baseline_accuracy'], R['within_one']
cont_by_influence = [f for f in R['shap_overall'].keys() if f in CONT]       # most influential first

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown('### Contents')
    st.markdown("""
1. [How the sound changed](#c1)
2. [Can a model tell the eras apart?](#c2)
3. [What the model listens for](#c3)
4. [Where the model goes wrong](#c4)
5. [How far can we trust it?](#c5)
6. [What this tells us](#c6)
""")
    st.toggle('Show the numbers behind each chart', key='show_numbers')
    st.divider()
    st.markdown('### About the data')
    st.markdown(f"""<div class="small">
{R['n_tracks']:,} Spotify tracks from {R['years'][0]} to {R['years'][1]}, by {R['n_artists']:,} artists.<br><br>
Spoken-word tracks and extreme lengths are removed, so every track is a song. The model predicts the <b>era</b> of a song from its sound.<br><br>
Eras: {', '.join(ERAS)}.
</div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ hero
st.markdown('<div class="hero-title">How has the sound of music changed over time?</div>', unsafe_allow_html=True)
st.markdown(f'<div class="hero-sub">A visual history of {R["n_tracks"]:,} Spotify songs from {R["years"][0]} to {R["years"][1]}, '
            'and what a machine learning model learned from how they sound.</div>', unsafe_allow_html=True)

tiles = [
    (f'{ACC:.0%}', 'of songs placed in the right era', f'Random guessing gets {BASE_ACC:.0%}'),
    (f'{WITHIN:.0%}', 'in the right era or the one next to it', f'Only {R["gap_model"][2]:.0%} are two or more eras off'),
    (f'{R["n_test"]:,}', 'songs used for the final test', 'All by artists the model never saw while learning'),
    (f'{len(FEATS)}', 'sound measurements used', 'No release year, title or artist is given to the model'),
]
kpi_row(tiles)

st.markdown('')
callout('<b>The idea.</b> If music sounded the same in every decade, a model could not tell a 1955 song from a 2015 song by how it sounds. '
        'We trained a model to guess the era of a song from Spotify\'s sound measurements alone, such as loudness, energy and acoustic sound. '
        'If it can, the sound changed, and what the model relies on shows <b>what</b> changed.')

# ================================================================== chapter 1
chapter(1, 'The sound of music really did change', 'c1')
st.markdown('Before any model, here is the raw trend. Each song is ranked against all other songs on each sound measurement, '
            'from 0% (lowest) to 100% (highest). The lines show the average rank of the songs released each year.')

tf = TREND[TREND['songs'] >= 300].sort_values('year')


def era_avg(f, e):
    """Average rank of an era's songs on one measurement (years weighted by number of songs)."""
    m = tf[(tf['year'] >= e['first_year']) & (tf['year'] <= e['last_year'])]
    return float(np.average(m[f + '_rank'], weights=m['songs']))


delta = {f: era_avg(f, R['eras'][-1]) - era_avg(f, R['eras'][0]) for f in TREND_FEATURES}     # change in average rank, first era to last era
big = [f for f in sorted(delta, key=lambda f: -abs(delta[f]))[:3] if abs(delta[f]) > 5]
phr = [UP[f] if delta[f] > 0 else DOWN[f] for f in sorted(big, key=lambda f: -delta[f])]

head(f'From {ERA0} to {ERA_LAST}, songs became {join_and(phr)}',
     'Average rank of the songs released each year (3-year average). 50% is a typical song, and a line going up means more of that sound. Dashed lines mark the era boundaries.')
chosen = st.multiselect('Sound measurements to show', TREND_FEATURES, default=['loudness', 'energy', 'acousticness', 'danceability'],
                        format_func=lambda f: NICE[f].replace(' (valence)', ''), key='trend_feats', label_visibility='collapsed')
chosen = [f for f in TREND_FEATURES if f in chosen] or ['loudness']
show(C.fig_trend(TREND, chosen, NICE, BOUNDS, ERAS, R['years']), 'trend')

st.markdown('The lines show averages, and an average can hide how much songs differ. The histograms below show every song: '
            'for each era, how many songs fall in each range of one sound measurement. The less two eras overlap, the easier that measurement makes it to tell them apart.')
dsel, _ = st.columns([1, 2])
with dsel:
    dfeat = st.selectbox('Choose a sound measurement', cont_by_influence, index=cont_by_influence.index('loudness'),
                         format_func=lambda f: NICE[f].replace(' (valence)', ''), key='dist_feat')
ds = C.dist_summary(DIST, dfeat, ERAS)
d_name = NICE[dfeat].replace(' (valence)', '')
d_a, d_b = C.fmt_med(dfeat, ds['median'][ERA0]), C.fmt_med(dfeat, ds['median'][ERA_LAST])
d_range = DIST[dfeat]['edges'][-1] - DIST[dfeat]['edges'][0]
if abs(ds['median'][ERA_LAST] - ds['median'][ERA0]) / d_range >= 0.05:
    d_verdict = 'changed a lot' if ds['overlap'] < 0.5 else 'changed somewhat'
    dist_head = f'{d_name} {d_verdict}: the typical song went from {d_a} in {ERA0} to {d_b} in {ERA_LAST}'
else:
    dist_head = f'{d_name} stayed about the same: the typical song is {d_a} in {ERA0} and {d_b} in {ERA_LAST}'
head(dist_head, 'Each row is one era and each bar is the share of that era\'s songs in one range. The dashed line is the median. All rows share one scale.')
show(C.fig_distributions(DIST, dfeat, NICE, ERAS), 'dist')
st.markdown(f'<div class="small">The {ERA0} and {ERA_LAST} shapes overlap by {ds["overlap"]:.0%}. '
            'A low overlap means this measurement separates the two eras well, so a model can use it as a clue.</div>', unsafe_allow_html=True)

prof = R['radar']['profile']
rf_ = R['radar']['features']
d_ = np.array(prof[ERA_LAST]) - np.array(prof[ERA0])
up_i, dn_i = int(d_.argmax()), int(d_.argmin())
head(f'{NICE[rf_[up_i]].replace(" (valence)", "")} rose the most and {nl(rf_[dn_i])} fell the most between {ERA0} and {ERA_LAST}',
     'Average rank of each era\'s songs on the six measurements the model relies on most (chapter 3). 50% is a typical song; higher means more of that sound.')
order_ = sorted(range(len(rf_)), key=lambda i: -d_[i])
st.markdown(table_html(['Sound measurement'] + ERAS + [f'Change since {ERA0}'],
                       [[NICE[rf_[i]].replace(' (valence)', '')] + [f'{prof[e][i]:.0%}' for e in ERAS] + [f'<b>{signed(d_[i] * 100)}</b>'] for i in order_]),
            unsafe_allow_html=True)

with st.expander('What do the sound measurements mean?'):
    st.markdown("""
| Measurement | What it describes |
|---|---|
| **Danceability** | How suitable the song is for dancing, based on rhythm and beat strength (0 to 1). |
| **Energy** | How intense and active the song feels: fast, loud and noisy songs score high (0 to 1). |
| **Loudness** | The average volume in decibels. Values closer to 0 dB are louder. |
| **Acoustic sound** | How likely the song uses acoustic instruments rather than electric or electronic sound (0 to 1). |
| **Spoken words** | How much of the song is speech rather than singing (0 to 1). |
| **No vocals** | How likely the song has no singing at all (0 to 1). |
| **Live sound** | How likely the song was recorded in front of an audience (0 to 1). |
| **Positive mood (valence)** | How happy and cheerful the song sounds. Low values sound sad or angry (0 to 1). |
| **Tempo** | The speed in beats per minute. |
| **Song length** | Duration in minutes. |
| **Musical key, major or minor, beats per bar** | The key the song is in (0 to 11), whether it is major or minor, and how many beats are in each bar. |

These values are Spotify's own estimates, calculated by an algorithm from the audio.
""")

# ================================================================== chapter 2
chapter(2, 'A model can tell the eras apart from sound alone', 'c2')
chips = ''.join(f'<span class="chip"><i style="background:{ERA_COLORS[i]}"></i><b>{e["label"]}</b> &nbsp;{e["share"]:.0%} of songs</span>' for i, e in enumerate(R['eras']))
st.markdown(chips, unsafe_allow_html=True)
st.markdown('We grouped the release years into the four eras above. The model sees only the sound measurements and must name the era. '
            f'Artists are split into a learning group and a final test group ({R["n_test"] / R["n_tracks"]:.0%} of songs). '
            'Inside the learning group, five folds of artists are used to tune the model and to repeat the test. '
            f'The final test holds {R["n_test"]:,} songs by artists the model never saw. '
            'This matters because an artist\'s songs sound alike, and putting the same artist in both groups would make the score look better than it is.')

roc_auc = {e: EXTRA['roc'][e]['auc'] for e in ERAS}
best_auc, worst_auc = max(roc_auc, key=roc_auc.get), min(roc_auc, key=roc_auc.get)
c1, c2 = st.columns(2)
with c1:
    head('Early eras have fewer songs, so each counts more',
         'Training songs by release year. A song from an era marked "counts 2.0x" counts twice as much when a model learns, so the small eras are not ignored. '
         'The three models we trained all learn with these weights (balanced class weights).')
    show(static_chart('class_weights'), 'class_weights')
with c2:
    head(f'LightGBM scores best ({R["cv"]["LightGBM"]["mean"]:.2f}); random guessing scores {R["cv"]["Random guessing"]["mean"]:.2f}',
         'Score in each of 5 folds of artists the model did not learn from (macro-F1: each era counts equally, however many songs it has). '
         'Random guessing is the score to beat. Hover over a line to see the score.')
    show(static_chart('models'), 'models')

c1, c2 = st.columns(2)
with c1:
    head(f'The best model places {R["accuracy"]:.0%} of songs in the right era',
         f'Final test on {R["n_test"]:,} songs by artists the model never saw. "Right or next era" (light bars) also counts a song as correct when the model picks the era just before or just after the true one.')
    show(static_chart('final_test'), 'final_test')
with c2:
    head(f'The model finds {best_auc} songs best (AUC {roc_auc[best_auc]:.2f}) and {worst_auc} songs least well ({roc_auc[worst_auc]:.2f})',
         'Each line asks: can the model find this era\'s songs among all the others? Closer to the top-left corner is better. AUC: 1.00 is perfect, 0.50 is guessing.')
    show(static_chart('roc'), 'roc')

pe = R['per_era']
worst_e = min(pe, key=lambda p: p['recall'])
c1, c2 = st.columns([1.25, 1])
with c1:
    head(f'{WITHIN:.0%} of songs land in the right era or the one next to it',
         'Share of test songs by how many eras away the model\'s answer is. The eras are in time order, so "1 era too late" means the model picked the era just after the true one.')
    show(static_chart('eras_off'), 'eras_off')
with c2:
    head(f'{worst_e["era"]} songs are the hardest to place',
         'Share of each era\'s test songs placed in the right era, and the wrong era picked most often.')
    st.markdown(table_html(['Era', 'Placed correctly', 'Most often mistaken for'],
                           [[f'<span class="sw" style="background:{ERA_COLORS[i]}"></span>{p["era"]}', f'<b>{p["recall"]:.0%}</b>',
                             f'{p["confused_with"]} ({p["confused_share"]:.0%})'] for i, p in enumerate(pe)]), unsafe_allow_html=True)

# ================================================================== chapter 3
chapter(3, 'What the model listens for', 'c3')
st.markdown('To see what changed, we need to know which sound measurements the model relies on. Two tools show this. '
            'The <b>shuffle test</b> mixes up the values of one measurement at a time and checks how much the score drops. '
            '<b>SHAP</b> splits every prediction into the push each measurement gave toward or away from each era.', unsafe_allow_html=True)

top_perm = R['permutation'][0]
overall = list(R['shap_overall'].keys())
a, b = st.columns(2)
with a:
    head(f'{NICE[top_perm["feature"]]} matters most: shuffling it lowers the score by {top_perm["mean"] * 100:.1f} points',
         f'The top three are {nl(R["permutation"][0]["feature"])}, {nl(R["permutation"][1]["feature"])} and {nl(R["permutation"][2]["feature"])}. '
         'Related measurements share credit, so one of them can look less important than it is.')
    show(static_chart('importance'), 'importance')
with b:
    head(f'{NICE[overall[0]]} and {nl(overall[1])} have the biggest influence on the era the model picks',
         f'Average size of each measurement\'s push on each era\'s score, over {R["n_shap"]:,} test songs (SHAP). A longer bar means more influence.')
    show(static_chart('shap_era'), 'shap_era')

sel_col, _ = st.columns([1, 2])
with sel_col:
    feat = st.selectbox('Choose a sound measurement', cont_by_influence, format_func=lambda f: NICE[f], key='effect_feat')
ef = EFFECTS[feat]
head(f'{HIGHER[feat]} pushes the model toward {ef["toward"]} and away from {ef["away"]}',
     'Test songs are sorted by this measurement and split into 25 equal groups. Each line is the average push toward one era. '
     'Above zero the model leans toward that era, below zero it leans away. This describes the model, not what would happen if a song were changed.')
show(C.fig_effect(EFFECTS, feat, NICE), 'effect')

# ================================================================== chapter 4
chapter(4, 'Where the model goes wrong', 'c4')
st.markdown('The eras are cut at fixed years, so a song released just before a cut sounds almost the same as one released just after it. '
            'The model\'s mistakes show where the sound of music changed gradually instead of in steps. '
            'The model can also estimate a release year for each song: each era\'s typical year, weighted by the probability the model gives that era.')
by = R['by_year']
if by['near_boundary_accuracy'] < by['other_accuracy']:
    yr_head = f'Accuracy drops near era boundaries: {by["near_boundary_accuracy"]:.0%} within 3 years of a cut, {by["other_accuracy"]:.0%} elsewhere'
else:
    yr_head = f'Accuracy is similar near era boundaries ({by["near_boundary_accuracy"]:.0%}) and elsewhere ({by["other_accuracy"]:.0%})'
yb_ = C.year_band_data(EXTRA)
y0_, y1_ = int(yb_['year'][0]), int(yb_['year'][-1])
m0_, m1_ = float(yb_['median'][0]), float(yb_['median'][-1])
ye = EXTRA['year_error']
vm = [v['median'] for v in R['violin'].values()]

c1, c2 = st.columns(2)
with c1:
    head(yr_head, 'Share of test songs placed in the right era for each release year (3-year average). Dashed lines mark the era boundaries.')
    show(static_chart('by_year'), 'by_year')
with c2:
    head('Year estimates follow the true year but are pulled toward the middle',
         f'The line is the median estimate for each true year and the band holds the middle half of songs. A song from {y0_} is estimated at {m0_:.0f} and a song from {y1_} at {m1_:.0f}.')
    show(static_chart('year_band'), 'year_band')

c1, c2 = st.columns(2)
with c1:
    head(f'Half of the year estimates are within {ye["median"]:.0f} years of the truth; 8 in 10 are within {ye["p80"]:.0f}',
         f'Share of test songs by how many years the estimate is off. Blue bars hold the closest half. Only {ye["within5"]:.0%} are within 5 years.')
    show(static_chart('year_err'), 'year_err')
with c2:
    head(f'The median estimate rises from {vm[0]:.0f} for {ERA0} songs to {vm[-1]:.0f} for {ERA_LAST} songs',
         'Estimated years for songs of each true era (wider = more songs). The box covers the middle half and the line in it is the median.')
    show(static_chart('violin'), 'violin')

# ================================================================== chapter 5
chapter(5, 'How far can we trust it?', 'c5')
st.markdown('Three checks show how much weight the results can carry: whether the model knows when it is unsure, whether more data would help, '
            'and whether the score changes when the test is repeated.')

ck = R['checks']
conf = R['confidence']
lc = R['learning_curve']
train_gap = (lc[-1]['train'] - lc[-1]['test']) * 100
kpi_row([
    (f'{ck["cv_mean"]:.0%} <span style="font-size:1.1rem;font-weight:600;color:#6b6b6b">± {ck["cv_std"] * 100:.1f}</span>', 'accuracy across 5 repeated tests',
     'Each repeat uses a different group of artists, so the result does not depend on one lucky split.'),
    (f'{ck["random_split_accuracy"]:.0%}', 'what a careless test would report',
     f'Mixing the same artists into learning and test data gives {(ck["random_split_accuracy"] - ACC) * 100:.1f} points too much. The dashboard uses the stricter test.'),
    (f'{train_gap:.0f} points', 'better on songs it learned from than on new ones',
     f'{lc[-1]["train"]:.0%} on songs it learned from, {lc[-1]["test"]:.0%} on new songs. The dashboard reports only the new-song score.'),
])
st.markdown('')

gain = lc[-1]['test'] - lc[-3]['test']
cal = EXTRA['calibration']
cal_pick = min(cal['bins'], key=lambda c: abs(c['confidence'] - 0.85))
tr = EXTRA['training']
c1, c2 = st.columns(2)
with c1:
    head(f'The model is more confident when it is right: {conf["right"]["median"]:.0%} compared with {conf["wrong"]["median"]:.0%} when it is wrong',
         'Confidence is the probability the model gives to the era it picked. The box covers the middle half of songs and the line inside is the median. '
         'A low confidence is a useful warning sign.')
    show(static_chart('confidence'), 'confidence')
with c2:
    head(f'The confidence is honest: at about {cal_pick["confidence"]:.0%} sure, the model is right {cal_pick["accuracy"]:.0%} of the time',
         'Songs are grouped by how sure the model says it is. A point on the dashed line means it is right exactly as often as it claims. '
         f'Across all groups the average gap is {cal["ece"] * 100:.1f} percentage points.')
    show(static_chart('calibration'), 'calibration')

c1, c2 = st.columns(2)
with c1:
    head(f'Going from {lc[-3]["tracks"] / 1000:.0f}K to {lc[-1]["tracks"] / 1000:.0f}K learning songs {"raises" if gain >= 0 else "lowers"} test accuracy by only {abs(gain) * 100:.1f} points',
         'The model was trained again on 5%, 10%, 25%, 50% and 100% of the learning songs. A flat blue line means more songs of the same kind would add little.')
    show(static_chart('learning'), 'learning')
with c2:
    head(f'After {tr["chosen_trees"]} trees the error on new songs stops improving, so training stopped',
         'The model is built from many small decision trees added one at a time. The lines show its error (log loss, lower is better) after each tree. '
         'Stopping here avoids a model that only memorizes the songs it learned from.')
    show(static_chart('training'), 'training')

# ================================================================== chapter 6
chapter(6, 'What this tells us', 'c6')
imp = R['permutation']
sig = [f for f in sorted(delta, key=lambda f: -abs(delta[f])) if abs(delta[f]) >= 10][:4]
answer_up = [UP[f] for f in sorted(sig, key=lambda f: -delta[f]) if delta[f] > 0]
answer_down = [DOWN[f] for f in sorted(sig, key=lambda f: delta[f]) if delta[f] < 0]
lean = join_and([nl(d['feature']) for d in imp[:3]])
callout(f'<b>The answer to the project question.</b> The sound of music changed in a consistent way. Sound alone lets a model place {ACC:.0%} of songs from unseen artists in the right era, '
        f'against {BASE_ACC:.0%} for guessing. From {ERA0} to {ERA_LAST}, songs became {join_and(answer_up)}' + (f', and {join_and(answer_down)}' if answer_down else '') + '. '
        f'The measurements the model relies on most are {lean}.')

st.subheader('What we found')
st.markdown(f"""
1. **Sound identifies the era.** The best model places {ACC:.0%} of songs from unseen artists in the right era (guessing: {BASE_ACC:.0%}) and {WITHIN:.0%} within one era.
2. **The change was gradual.** Only {R['gap_model'][2]:.0%} of songs are placed two or more eras away, and mistakes cluster at the era boundaries ({by['near_boundary_accuracy']:.0%} correct within 3 years of a boundary, {by['other_accuracy']:.0%} elsewhere).
3. **{NICE[imp[0]['feature']]} is the strongest clue.** It causes the biggest score drop when shuffled ({imp[0]['mean'] * 100:.1f} points), followed by {nl(imp[1]['feature'])} ({imp[1]['mean'] * 100:.1f}) and {nl(imp[2]['feature'])} ({imp[2]['mean'] * 100:.1f}).
4. **The model knows when it is unsure.** Median confidence is {conf['right']['median']:.0%} when it is right and {conf['wrong']['median']:.0%} when it is wrong, and its confidence matches how often it is right.
5. **The result is stable.** Across 5 artist-separated repeats accuracy was {ck['cv_mean']:.0%} ± {ck['cv_std'] * 100:.1f} points.
""")

with st.expander('Limits to keep in mind'):
    st.markdown("""
- **The eras are defined by release year.** Boundaries between eras are arbitrary, so songs near a boundary are hard to place by definition.
- **The measurements are Spotify's own estimates.** Danceability, energy and mood are calculated by an algorithm, not rated by listeners.
- **Release year is not always recording year.** Reissues and remastered albums can place an old recording in a later era.
- **The charts describe the model, not cause and effect.** Related measurements, such as loudness and energy, share credit.
- **Only sound is used.** Genre, instruments, lyrics and production style are not in the data. They would likely improve accuracy.
- **The eras are not equal in size.** The two newest eras hold most songs, so the guessing baseline is above the 25% that four equal groups would give.
""")

st.markdown('<div class="small" style="margin-top:2rem">Data: Spotify tracks 1922–2021 (Kaggle), music only. Model: LightGBM with balanced class weights, tuned on a separate fold of artists. '
            'All numbers come from notebooks 01 and 02 (data, split and models) through <i>outputs/model.joblib</i>.</div>', unsafe_allow_html=True)
