"""The tabs that look at a campaign's data: PCA map, progress, importance and interactions.

They are shown on the set-up screen (the data so far) and on the round screen (with the
proposed recipes on the map). Importance and interactions need the fitted model, so they
are computed on request, with a progress bar, and kept until the data or the design changes.
"""
import numpy as np
import pandas as pd
import streamlit as st

from metis import progress
from metis.campaign import analysis, has_gpu
from metis.campaign import columns as col
from metis.campaign import replicates as reps
from metis.campaign.pipetting import safe_filename

from . import charts, progress_bar, texts

CPU_ROWS_PER_SECOND, GPU_ROWS_PER_SECOND = 25.0, 2000.0      # TabPFN-3.5, 8 estimators (docs/APP.md)
TOP_VARIABLES = 12                  # the suggested number of variables for "only the most important"
MAX_INTERACTION_ROWS = 2_000_000    # recipes the interactions may score (about 1 h with a GPU, a day without)
MAX_MATRIX_VARIABLES = 60           # the interaction matrix is drawn for up to this many variables


ROW_HEIGHT = 35         # of Streamlit's tables, to size them to their rows


def table_height(rows, most=800):
    """Pixel height that shows ``rows`` table rows without scrolling (capped at ``most``)."""
    return min(ROW_HEIGHT * (rows + 1) + 3, most)


def duration(rows):
    """A rough "about 40 s" for scoring ``rows`` recipes on this computer with the chosen number of estimators."""
    rate = (GPU_ROWS_PER_SECOND if has_gpu() else CPU_ROWS_PER_SECOND) * 8.0 / max(
        int(st.session_state.get('f_estimators') or 8), 1)
    seconds = rows / rate + 2
    return 'about {:.0f} s'.format(seconds) if seconds < 90 else 'about {:.0f} min'.format(seconds / 60)


def _cache(campaign):
    """The store for this campaign's computed analysis; a changed campaign starts an empty one."""
    ss = st.session_state
    key = campaign.fingerprint()
    if ss.analysis.get('key') != key:
        ss.analysis = {'key': key}
    return ss.analysis


def fitted_model(campaign, fitted=None):
    """The campaign's fitted model, fitted once per campaign fingerprint (``fitted`` seeds the cache)."""
    cache = _cache(campaign)
    if fitted is not None:
        cache['fitted'] = fitted
    if 'fitted' not in cache:
        cache['fitted'] = campaign.fit()
    return cache['fitted']


def _interval(mean, low, high):
    if mean is None or pd.isna(mean):
        return '–'
    return '{} ({} to {})'.format(charts.number(mean), charts.number(low), charts.number(high))


def round_name(number):
    """"Round 0 (day 0 data)" or "Round n"."""
    return 'Round 0 (day 0 data)' if int(number) == 0 else 'Round {}'.format(int(number))


def measured_texts(campaign, samples):
    """The measured result of each recipe as text: with its replicates for a simple campaign, else
    the objective followed by each input's mean ("0.42 (active 3.1, inactive 2.3)")."""
    target = campaign.target
    if campaign.simple:
        return [charts.measured(v, s, n) for v, s, n in zip(samples[target], samples[col.SD], samples[col.N])]
    inputs = list(campaign.inputs)
    return ['{} ({})'.format(charts.number(row[target]), ', '.join('{} {}'.format(i, charts.number(row[i]))
                                                               for i in inputs))
            for _, row in samples.iterrows()]


def map_points(campaign, pca, proposed=None, before=None, round_number=None):
    """One row per recipe for the PCA map: the measured ones, the proposed ones and, with
    hill-climbing, the recipes proposed before it."""
    names, target = campaign.names, campaign.target
    predicted, low, high = col.prediction_columns(target)
    samples = campaign.samples().dropna(subset=[target])
    frames = []
    if len(samples):
        xy = campaign.project(pca, samples[names])
        frame = samples[names].reset_index(drop=True)
        frame['uid'] = ['S{}'.format(i) for i in samples[col.ID]]
        frame['x'], frame['y'], frame['group'] = xy[:, 0], xy[:, 1], charts.MEASURED
        frame['round'] = [round_name(r) for r in samples[col.ROUND]]
        frame['label'] = ['{} · Data point {} (sample {})'.format(round_name(r), p, i) for r, p, i in
                          zip(samples[col.ROUND], samples[col.POINT], samples[col.ID])]
        frame['result'] = samples[target].to_numpy(dtype=float)
        frame['measured'] = measured_texts(campaign, samples)
        frame['predicted'] = [_interval(m, a, b) for m, a, b in zip(samples[predicted], samples[low], samples[high])]
        frames.append(frame)
    for table, group, prefix in ((proposed, charts.PROPOSED, 'P'), (before, charts.BEFORE, 'B')):
        if table is None or not len(table):
            continue
        xy = campaign.project(pca, table[names])
        frame = table[names].reset_index(drop=True)
        frame['uid'] = ['{}{}'.format(prefix, p) for p in table[col.POINT]]
        frame['x'], frame['y'], frame['group'] = xy[:, 0], xy[:, 1], group
        frame['round'] = 'Round {}'.format(round_number)
        if group == charts.PROPOSED:            # the Sample IDs the workbook will give these recipes
            k = len(campaign.paired.categories) if campaign.paired is not None else 1
            frame['label'] = ['Round {} · Data point {} (sample {})'.format(round_number, p,
                                                                            campaign.next_sample_id + (p - 1) * k)
                              for p in table[col.POINT]]
        else:
            frame['label'] = ['Before hill-climbing · Data point {}'.format(p) for p in table[col.POINT]]
        frame['result'] = np.nan
        frame['measured'] = 'not yet'
        frame['predicted'] = ([_interval(m, a, b) for m, a, b in zip(table[predicted], table[low], table[high])]
                              if predicted in table.columns else '–')
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _climb_paths(campaign, pca, proposed, moves):
    """Line segments from where each climbed recipe started to where it ended."""
    if moves is None or not len(moves):
        return None
    starts = moves[['start ' + name for name in campaign.names]].copy()
    starts.columns = campaign.names
    begin = campaign.project(pca, starts)
    ends = proposed.set_index(col.POINT).loc[moves[col.POINT], campaign.names]
    end = campaign.project(pca, ends)
    return pd.DataFrame({'x': begin[:, 0], 'y': begin[:, 1], 'x2': end[:, 0], 'y2': end[:, 1],
                         'label': ['Climb to data point {} ({} moves)'.format(p, m)
                                   for p, m in zip(moves[col.POINT], moves['Moves'])]})


def _details(campaign, points, uid, fitted):
    """Everything about one point of the map, as a two-column table."""
    row = points.loc[points['uid'] == uid].iloc[0]
    target = campaign.target
    rows = [('Recipe', row['label']), ('Measured ' + target, row['measured'])]
    if row['group'] == charts.MEASURED:
        rows.append(('Predicted before it was measured (80% interval)', row['predicted']))
        data = campaign.data
        results = data.loc[(data[col.ID] == int(uid[1:])) & data[campaign.measurements[0]].notna()] \
            if campaign.simple else data.iloc[0:0]
        if len(results) > 1:            # a row per replicate, or rows of which some hold a mean
            single = bool((reps.counts(results[col.N]) == 1).all())
            rows.append(('Each replicate' if single else 'Each row of results', ', '.join(
                charts.measured(v, s, n) for v, s, n in zip(results[target], results[col.SD], results[col.N]))))
        if fitted is not None:
            cache = _cache(campaign).setdefault('point_predictions', {})
            if uid not in cache:
                with progress_bar.shown(st.empty(), 'Asking the model about this recipe...'):
                    now = campaign.predict(pd.DataFrame([row[campaign.names]]), fitted).iloc[0]
                    cache[uid] = _interval(now['mean'], now['low'], now['high'])
            rows.append(("The model's prediction now (80% interval)", cache[uid]))
    else:
        rows.append(('Predicted {} (80% interval)'.format(target), row['predicted']))
    rows += [(v.label, charts.number(row[v.name], 6)) for v in campaign.variables]
    return pd.DataFrame(rows, columns=['', 'Value']).astype(str)


def pca_tab(campaign, proposed=None, before=None, moves=None, round_number=None, fitted=None, key='setup'):
    """``key`` names the screen, to keep widget keys apart (also for the two tabs below)."""
    samples = campaign.samples().dropna(subset=[campaign.target])
    if len(samples) + (len(proposed) if proposed is not None else 0) < 2:
        st.info('The map needs at least two recipes.')
        return
    pca = campaign.pca(recipes=proposed)
    points = map_points(campaign, pca, proposed, before, round_number)
    variables = [(v.name, v.label) for v in campaign.variables if not getattr(v, 'paired', False)]
    paths = _climb_paths(campaign, pca, proposed, moves)
    chart = charts.pca_map(points, campaign.target, variables, pca.explained, paths)
    st.caption(texts.PCA + (' Darker blue = higher {}; the shape tells the round.'.format(campaign.target)
                            if len(samples) else ''))
    if proposed is not None and len(proposed):
        st.markdown(charts.map_legend('Proposed for round {}'.format(round_number), before is not None,
                                      paths is not None), unsafe_allow_html=True)
    event = st.altair_chart(chart, use_container_width=True, on_select='rerun', selection_mode='pick',
                            key='c_map_' + key)
    picked = [p.get('uid') for p in (event or {}).get('selection', {}).get('pick', []) if isinstance(p, dict)]
    picked = [uid for uid in picked if uid in set(points['uid'])]
    if picked:
        details = _details(campaign, points, picked[0], fitted)
        st.dataframe(details, hide_index=True, use_container_width=True, height=table_height(len(details)))
    else:
        st.caption('Click a point to see all its values, its measured result and the model\'s prediction.')
    with st.expander('All points as a table'):
        listing = points[['label', 'measured', 'predicted'] + [name for name, _ in variables]].rename(
            columns={'label': 'Recipe', 'measured': 'Measured ' + campaign.target,
                     'predicted': 'Predicted (80% interval)', **{v.name: v.label for v in campaign.variables}})
        st.dataframe(listing, hide_index=True, use_container_width=True)


def results_table(campaign):
    """One row per measured recipe: round, data point, Sample ID, the variables (with units), the
    mean result, its standard deviation and the number of replicates."""
    samples = campaign.samples().dropna(subset=[campaign.target])
    names = [v.name for v in campaign.variables if not getattr(v, 'paired', False)]
    details = [col.SD, col.N] if campaign.simple else [c for i in campaign.inputs
                                                       for c in (i, '{} SD'.format(i), '{} n'.format(i))]
    table = samples[[col.ROUND, col.POINT, col.ID] + names + [campaign.target] + details]
    return table.rename(columns={v.name: v.label for v in campaign.variables}).reset_index(drop=True)


def progress_tab(campaign, key='setup'):
    """The Progress tab: every measured recipe by round, the best so far, the table per round and
    the results per recipe (mean, standard deviation, number of replicates)."""
    table = campaign.progress()
    samples = campaign.samples().dropna(subset=[campaign.target])
    if len(table) < 2:
        st.info('Progress over the rounds is shown once two rounds have results.')
    else:
        bars = campaign.simple and samples[col.SD].notna().any()
        spread = ' The bars span one standard deviation either side.' if bars else ''
        st.caption('Every measured recipe by round (the mean of its replicates), and the best result so far.' + spread)
        st.altair_chart(charts.progress(samples, campaign.target, col.ROUND, col.ID,
                                        sd_column=col.SD if campaign.simple else None,
                                        n_column=col.N if campaign.simple else None), use_container_width=True)
        st.dataframe(table, hide_index=True, use_container_width=True)
    if not len(samples):
        return
    with st.expander('Results per recipe: mean, standard deviation and number of replicates'):
        st.caption('Replicates in rows of their own and rows that hold a mean are pooled. The standard deviation is '
                   'the sample standard deviation (n - 1), empty below two replicates.')
        per_recipe = results_table(campaign)
        st.dataframe(per_recipe, hide_index=True, use_container_width=True,
                     column_config={col.SD: st.column_config.NumberColumn(format='%.4g'),
                                    campaign.target: st.column_config.NumberColumn(format='%.4g')})
        st.download_button('Download the results per recipe (.csv)',
                           per_recipe.to_csv(index=False).encode('utf-8-sig'),
                           file_name='{}_results_per_recipe.csv'.format(safe_filename(campaign.name)),
                           mime='text/csv', key='d_results_' + key)


def _settings():
    """Repeats and sample sizes: thorough with a GPU, lighter without one."""
    return {'repeats': 5, 'max_rows': 300, 'n_pairs': 40} if has_gpu() else \
        {'repeats': 2, 'max_rows': 100, 'n_pairs': 15}


def _fit(campaign, fitted):
    """``fitted_model``, announced to the progress bar."""
    with progress.part(0.0, 0.0, 'Fitting the model to {:,} samples'.format(campaign.n_measured)):
        return fitted_model(campaign, fitted)


def _importance_rows(campaign):
    """Recipes the importance ranking scores: the measurements used, once as they are and once per
    variable and repeat with that variable shuffled."""
    setting = _settings()
    return min(campaign.n_measured, setting['max_rows']) * (1 + len(campaign.variables) * setting['repeats'])


def _compute_importance(campaign, fitted):
    cache = _cache(campaign)
    if 'importance' not in cache:
        setting = _settings()
        model = _fit(campaign, fitted)
        with progress.part(0.0, 1.0, 'Shuffling each variable: {:,} recipes to score'.format(
                _importance_rows(campaign))):
            cache['importance'] = campaign.importance(model, repeats=setting['repeats'],
                                                      max_rows=setting['max_rows'])
    return cache['importance']


def importance_tab(campaign, fitted=None, key='setup'):
    """The Importance tab: computed on a button press (cached), then drawn as a ranking."""
    st.caption(texts.IMPORTANCE)
    if len(campaign.measured) < 2:
        st.info('Importance needs at least two measured results.')
        return
    cache, rows = _cache(campaign), _importance_rows(campaign)
    if 'importance' not in cache:
        slot = st.empty()
        if not slot.button('Compute the importance ranking', key='b_importance_' + key):
            st.caption('One model call for {:,} recipes: {} on this computer.'.format(rows, duration(rows)))
            return
        slot.empty()
        try:
            with progress_bar.shown(slot, 'Fitting the model...'):        # the ranking is cached inside
                _compute_importance(campaign, fitted)
        except Exception as error:      # shown to the user: a model that cannot run must not crash the page
            st.error('The model could not run: {}: {}'.format(type(error).__name__, error))
            return
    ranking = cache['importance']
    st.altair_chart(charts.ranking(ranking, 'Drop in R² when the variable is shuffled'), use_container_width=True)
    st.caption('R² of the model on the measured recipes it was fitted to: {:.2f}.'.format(ranking.attrs.get('r2', np.nan)))


def _interaction_choice(varying, key):
    """The controls of the Interactions tab. Returns ``(scope, n_variables, n_pairs)``: 'all' (every
    pair of the varying variables) or 'top' (the pairs of the ``n_variables`` most important ones),
    and how many recipe pairs each interaction is averaged over. Their keys belong to the screen
    (``key``), and are given their starting values here, not by the widgets, so that a value
    out of range after the design changed can be corrected."""
    ss = st.session_state
    keys = {name: 'i_{}_{}'.format(name, key) for name in ('scope', 'top', 'pairs')}
    largest = max(len(varying) - 1, 2)
    starting = {'scope': 'all', 'top': min(TOP_VARIABLES, largest), 'pairs': _settings()['n_pairs']}
    for name, value in starting.items():
        if ss.get(keys[name]) is None:
            ss[keys[name]] = value
    ss[keys['top']] = min(max(int(ss[keys['top']]), 2), largest)
    every = len(varying) * (len(varying) - 1) // 2
    left, middle, right = st.columns([3, 1.1, 1.5])
    scope, n_variables = 'all', len(varying)
    if len(varying) > 2:
        scope = left.radio('Pairs of variables to compare', ['all', 'top'], key=keys['scope'], horizontal=True,
                           format_func=lambda s: ('All {} variables: {:,} pairs'.format(len(varying), every) if s == 'all'
                                                  else 'Only the most important variables'),
                           help=texts.INTERACTION_SCOPE_HELP)
        if scope == 'top':
            n_variables = int(middle.number_input('How many', min_value=2, max_value=largest, step=1,
                                                  key=keys['top'], help=texts.INTERACTION_TOP_HELP))
    else:
        left.markdown('**Pairs of variables to compare:** the one pair of the two variables that vary.')
    n_pairs = int(right.number_input('Recipe pairs per interaction', min_value=5, max_value=500, step=5,
                                     key=keys['pairs'], help=texts.INTERACTION_PAIRS_HELP))
    return scope, n_variables, n_pairs


def interactions_tab(campaign, fitted=None, key='setup'):
    """The Interactions tab: the user chooses the pairs (all, or those of the most important
    variables) and how many recipe pairs each estimate averages over; computed on a button
    press and kept per choice; drawn as a ranking, a matrix and a table, with CSV downloads.
    For "the most important" the importance ranking is computed first."""
    st.caption(texts.INTERACTIONS.format(target=campaign.target))
    varying = [v.name for v in campaign.variables if v.varies]
    if len(campaign.measured) < 2 or len(varying) < 2:
        st.info('Interactions need at least two measured results and two variables that vary.')
        return
    cache = _cache(campaign)
    scope, g, n_pairs = _interaction_choice(varying, key)
    rows = analysis.interaction_rows(g, n_pairs)
    store = cache.setdefault('interactions', {})
    choice = (scope, g, n_pairs)
    if choice not in store:
        slot = st.empty()
        too_many = rows > MAX_INTERACTION_ROWS
        if too_many:
            st.warning('{:,} recipes to score is more than the {:,} this app allows (hours of work). Compare only '
                       'the most important variables, or fewer recipe pairs.'.format(rows, MAX_INTERACTION_ROWS))
        if not slot.button('Compute the interactions', key='b_interactions_' + key, disabled=too_many):
            note = 'One model call for {:,} recipes ({:,} pairs of variables x {} recipe pairs, each as it is, with ' \
                   'one and with two variables swapped): {} on this computer.'.format(
                       rows, g * (g - 1) // 2, n_pairs, duration(rows))
            if scope == 'top' and 'importance' not in cache:
                note += ' The importance ranking is computed first.'
            st.caption(note)
            return
        slot.empty()
        try:
            with progress_bar.shown(slot, 'Fitting the model...'):        # the result is kept inside
                ranking = scope == 'top' and 'importance' not in cache
                first, second = progress.shares([_importance_rows(campaign) if ranking else 0, rows])
                names = varying
                if scope == 'top':
                    with progress.part(*first, 'Ranking the variables first'):
                        ranked = _compute_importance(campaign, fitted)
                    names = [n for n in ranked.index if n in set(varying)][:g]
                model = _fit(campaign, fitted)
                with progress.part(*second, 'Comparing {:,} pairs of variables: {:,} recipes to score'.format(
                        g * (g - 1) // 2, rows)):
                    table = campaign.interactions(model, variables=names, n_pairs=n_pairs)
                store[choice] = {'table': table, 'names': names}
        except Exception as error:      # as above
            st.error('The model could not run: {}: {}'.format(type(error).__name__, error))
            return
    _show_interactions(campaign, store[choice], key)


def _show_interactions(campaign, result, key):
    """The strongest pairs as a ranking, every pair as a matrix (up to 60 variables) and as a table."""
    table, names = result['table'], result['names']
    title = 'Interaction (in units of {})'.format(campaign.target)
    pairs = pd.Series(table['Interaction'].to_numpy(), index=[
        '{} × {}'.format(a, b) for a, b in zip(table['Variable A'], table['Variable B'])])
    st.markdown('**The strongest pairs**')
    st.altair_chart(charts.ranking(pairs, title, top=15), use_container_width=True)
    square = analysis.interaction_matrix(table, names)
    if len(names) <= MAX_MATRIX_VARIABLES:
        st.markdown('**Every pair**')
        st.caption('Darker = stronger interaction. Hover a cell for its value and the number of recipe pairs it '
                   'comes from.' + (' Variables in order of importance.' if names != [
                       v.name for v in campaign.variables if v.varies] else ''))
        st.altair_chart(charts.matrix(square, title, analysis.interaction_matrix(table, names, 'Pairs compared')))
    else:
        st.caption('The matrix is drawn for up to {} variables; the table and the downloads have every '
                   'pair.'.format(MAX_MATRIX_VARIABLES))
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={'Interaction': st.column_config.NumberColumn(format='%.4g')})
    stem = safe_filename(campaign.name)
    left, right = st.columns(2)
    left.download_button('Download the pairs (.csv)', table.to_csv(index=False).encode('utf-8-sig'),
                         file_name='{}_interactions.csv'.format(stem), mime='text/csv', key='d_pairs_' + key)
    right.download_button('Download the matrix (.csv)', square.to_csv().encode('utf-8-sig'),
                          file_name='{}_interaction_matrix.csv'.format(stem), mime='text/csv',
                          key='d_matrix_' + key)
