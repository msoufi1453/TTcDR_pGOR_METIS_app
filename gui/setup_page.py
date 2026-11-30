"""The set-up screen: the same form for a new campaign, the next round of a running one and the tutorial."""
import pandas as pd
import streamlit as st

from metis.campaign import MODELS, Campaign, CampaignError, VariableError, day0, has_gpu, model_spec

from . import form, insight, objective_builder, progress_bar, state, texts

MAX_SAMPLES, MAX_REPLICATES = 960, 12


def known_columns():
    """Columns of the data so far that a variable can take its past values from (None without data)."""
    ss = st.session_state
    if ss.base is not None:
        data = ss.base.data
        return {name for name in data.columns if data[name].notna().all()}
    if ss.day0 is not None:
        sds, replicates = state.day0_details()
        return set(ss.day0['frame'].columns) - set(state.day0_measurements()) - set(sds.values()) - {replicates}
    return None


def model_options():
    """Options the form sets for the chosen model (the number of TabPFN estimators)."""
    ss = st.session_state
    return {'n_estimators': int(ss.f_estimators)} if 'n_estimators' in model_spec(state.model_key()).options else {}


def build_campaign(design):
    """``(campaign, message)``: the campaign the form describes with the data so far, or why it cannot be built."""
    ss = st.session_state
    if not design.ready:
        return None, None
    try:
        if ss.base is not None:
            campaign = ss.base.redesign(design.variables, design.liquid, fill=design.fill, objective=design.formula,
                                        objective_name=design.objective_name)
            campaign.model_options, campaign.seed = model_options(), int(ss.f_seed)
            return campaign, None
        campaign = Campaign(design.variables, liquid_handling=design.liquid, model=state.model_key(),
                            seed=int(ss.f_seed), name=ss.f_name, model_options=model_options(),
                            measurements=design.measurements, objective=design.formula,
                            objective_name=design.objective_name)
        if ss.day0 is not None:
            sds, replicates = state.day0_details()
            campaign.add_data(ss.day0['frame'], fill=design.fill, sd=sds, replicates=replicates)
        return campaign, None
    except (VariableError, CampaignError) as error:
        return None, str(error)


def _day0_section(design):
    ss = st.session_state
    st.subheader('Day 0 data (optional)')
    st.caption('Results you already have. A CSV or Excel table: one column per variable, one per measured value, '
               'and one row per sample (replicates of a recipe are rows of their own; with a paired variable, such as '
               'the plasmid, each category of a recipe is a row of its own). Or one row for the mean of a recipe\'s '
               'replicates, with their standard deviation and number in more columns.')
    left, right = st.columns([3, 1])
    upload = left.file_uploader('Upload day 0 data', type=['csv', 'xlsx'], key='u_day0_{}'.format(ss.uploads))
    if upload is not None and ss.get('day0_file') != upload.file_id:
        ss.day0_file = upload.file_id
        ss.inbox_day0 = (upload.name, upload.getvalue())
        st.rerun()
    measured = form.measured_values() or ['Result']
    right.download_button('Download a template', day0.template(design.variables, measured).encode('utf-8-sig'),
                          file_name='day0_template.csv', mime='text/csv', key='d_template',
                          help='A CSV with the right header for the variables below and three example rows: the '
                               'first two are a replicate pair, the third the mean of three replicates with their '
                               'standard deviation. Replace the example rows with your data.',
                          use_container_width=True)
    if ss.day0_error:
        st.error(ss.day0_error)
    if ss.day0 is None:
        st.text_input('Measured values (separate several with commas)', key='f_target', help=texts.MEASURED_HELP)
        return
    frame = ss.day0['frame']
    st.success('Day 0 data: {} ({} rows, {} columns).'.format(ss.day0['name'], len(frame), frame.shape[1]))
    columns = st.columns([2, 2, 1])
    numeric = day0.numeric_columns(frame)
    ss.f_day0_measures = [c for c in ss.get('f_day0_measures') or [] if c in numeric]
    columns[0].multiselect('Columns with measured values', numeric, key='f_day0_measures',
                           help=texts.MEASURED_DAY0_HELP)
    columns[1].button('Make the variables from the day 0 columns', key='b_from_day0', on_click=state.rows_from_day0,
                      help='Replaces the variable rows below: numeric columns with up to 10 different values '
                           'become discrete, other numeric columns continuous, text columns categorical. The '
                           'measured values and their standard deviation and replicate columns are left out.',
                      use_container_width=True)
    columns[2].button('Remove day 0 data', key='b_remove_day0', on_click=state.remove_day0, use_container_width=True)
    options = state.day0_detail_options()
    measured = state.day0_measurements()
    details = st.columns(max(len(measured), 1) + 1)
    for k, m in enumerate(measured):
        details[k].selectbox('Standard deviation of {} (optional)'.format(m), options, key=state.sd_key(m),
                             format_func=_column_name, help=texts.DAY0_SD_HELP)
    details[-1].selectbox('Number of replicates (optional)', options, key='f_day0_n', format_func=_column_name,
                          help=texts.DAY0_N_HELP)
    for column, reason in ss.day0.get('skipped') or []:
        st.caption('Column "{}" was not made a variable: {}.'.format(column, reason))
    with st.expander('Preview'):
        st.dataframe(frame.head(20), hide_index=True, use_container_width=True)
    st.toggle('Round 1 chosen by TabPFN (off: a Latin hypercube spaced around the day 0 data)', key='f_use_day0',
              help='Off (the default): round 1 is a Latin hypercube, spread evenly over the design and placed away '
                   'from the day 0 recipes; the model learns from the day 0 data from round 2. On: TabPFN learns '
                   'from the day 0 data and chooses round 1 with the exploration/exploitation settings below.')


def _column_name(column):
    """A choice of the day 0 detail columns: a column's name, or "none"."""
    return 'none' if column is None else column


def _data_summary(base):
    best = base.best()
    columns = st.columns(4)
    columns[0].metric('Rounds with results', len([r for r in base.rounds if r > 0]) or '–')
    columns[1].metric('Recipes measured', base.n_recipes)
    columns[2].metric('Samples measured', base.n_measured, help='Replicates count one each, also when a row holds '
                                                                 'their mean.')
    columns[3].metric('Best {} so far'.format(base.target), '–' if best is None else '{:.4g}'.format(best[base.target]))


def _reserved_block(design):
    """Upload of the concentrations inside the part of each sample the dispenser does not add."""
    ss = st.session_state
    sample, part = form.partial_sample()
    st.markdown('**Concentrations in the {:g} µL the dispenser does not add**'.format(part))
    warning = texts.RESERVED_WARNING.format(part='{:g}'.format(part), sample='{:g}'.format(sample),
                                            example='{:.4g}'.format(20 * part / sample))
    st.warning(warning)
    left, right = st.columns([3, 1])
    upload = left.file_uploader('Upload the concentrations in the {:g} µL'.format(part), type=['csv', 'xlsx'],
                                key='u_reserved_{}'.format(ss.uploads), help=texts.RESERVED_FORMAT)
    if upload is not None and ss.get('reserved_file_id') != upload.file_id:
        ss.reserved_file_id = upload.file_id
        ss.inbox_reserved = (upload.name, upload.getvalue())
        st.rerun()
    right.download_button('Download a template', day0.concentrations_template(design.variables).encode('utf-8-sig'),
                          file_name='concentrations_in_the_non_pipetted_volume.csv', mime='text/csv',
                          key='d_reserved_template', help=warning.replace('**', ''), use_container_width=True)
    for error in (ss.reserved_error, design.reserved_error):
        if error:
            st.error(error)
    if design.reserved is not None and ss.f_reserved_file is not None:
        numeric = [v for v in design.variables if v.numeric and v.name in design.reserved]
        st.dataframe(pd.DataFrame({
            'Variable': [v.label for v in numeric],
            'In the {:g} µL (uploaded)'.format(part): [design.reserved[v.name] for v in numeric],
            'In the {:g} µL sample'.format(sample): [design.reserved[v.name] * part / sample for v in numeric]}),
            hide_index=True, use_container_width=True)
        if design.reserved_ignored:
            st.caption('Not variables, so not used: {}.'.format(', '.join(design.reserved_ignored)))
        st.button('Remove these concentrations', key='b_remove_reserved', on_click=state.remove_reserved)
    st.caption(texts.RESERVED_RECORD)


def _liquid_section(design):
    ss = st.session_state
    st.subheader('Liquid handling')
    st.toggle('I am using liquid handling (a droplet dispenser)', key='f_lh',
              help='On: each numeric variable needs a stock concentration, recipes are kept to whole droplets '
                   'and inside the pipettable volume, and a pipetting table is made for every round.')
    if not ss.f_lh:
        return
    columns = st.columns(4)
    columns[0].number_input('Smallest droplet (nL)', min_value=0.1, format='%g', key='f_droplet')
    columns[1].number_input('Sample volume (µL)', min_value=0.1, format='%g', key='f_volume',
                            help='The final volume of one sample; concentrations are per this volume.')
    columns[2].number_input('Pipettable volume (µL)', value=None, min_value=0.1, format='%g', key='f_pipettable',
                            placeholder='whole sample',
                            help='How much of each sample the dispenser fills. Leave empty when it fills the whole '
                                 'sample. When part of every sample is taken by liquids the dispenser does not add, '
                                 'enter the rest: for 10 µL samples with 1.75 µL taken, enter 8.25. The components '
                                 'and the diluent together then fill this volume, and concentrations stay per '
                                 'sample volume.')
    columns[3].text_input('Diluent', key='f_diluent',
                          help='The liquid that tops every sample up to its pipettable volume.')
    st.caption('Enter each stock concentration in the same unit as that variable\'s values (units may differ '
               'between variables, but keep them the same from round to round). To include a fixed component '
               'that the dispenser adds, such as an extract, add a discrete variable with one step.')
    if form.partial_sample():
        _reserved_block(design)


def _variables_section(known):
    ss = st.session_state
    st.subheader('Variables')
    limit = model_spec(state.model_key()).max_variables
    st.caption('What a recipe can change. Continuous: any value between a minimum and a maximum. Discrete: a list '
               'of steps. Categorical: a list of names.')
    for position, r in enumerate(ss.rows, start=1):
        form.variable_row(r, position, bool(ss.f_lh), known)
    st.button('Add a variable', key='b_add', on_click=state.add_row, disabled=len(ss.rows) >= limit,
              help='Up to {:,} variables with this model.'.format(limit))


def _issues_section(design, campaign, message):
    """Problems and warnings; returns True when a round can be generated."""
    for problem in design.problems:
        st.warning(problem)
    if message:
        st.error(message)
    if campaign is None:
        return False
    issues = campaign.check()
    for issue in issues:
        (st.error if issue.blocking else st.warning)(issue.message)
    if campaign.liquid is not None and not any(i.blocking for i in issues):
        with st.expander('Pipetting check: what one droplet adds, and the volume each variable takes'):
            table = campaign.liquid.summary(campaign.variables)
            st.dataframe(table, hide_index=True, use_container_width=True,
                         column_config={'One droplet adds': st.column_config.NumberColumn(format='%.4g'),
                                        'Stock': st.column_config.NumberColumn(format='%.4g'),
                                        'Already in the sample': st.column_config.NumberColumn(format='%.4g'),
                                        'Volume at minimum (µL)': st.column_config.NumberColumn(format='%.3f'),
                                        'Volume at maximum (µL)': st.column_config.NumberColumn(format='%.3f')})
            share = campaign.space().feasible_fraction()
            if share < 1:
                st.caption('{:.0%} of random recipes fit in the sample volume.'.format(share))
    return not any(i.blocking for i in issues)


def _day0_results():
    """Rows with a result in the uploaded day 0 data (0 without an upload)."""
    ss = st.session_state
    measured = state.day0_measurements()
    if ss.day0 is None or not measured:
        return 0
    values = ss.day0['frame'][measured].apply(pd.to_numeric, errors='coerce')
    return int(values.notna().any(axis=1).sum())


def is_guided():
    """Whether the next round is chosen by the model (the sliders and modules) or is a Latin hypercube.

    Decided by the data and the round 1 switch only, never by how far the form is filled in,
    so the screen does not change between the two while the user types. A continued
    campaign is model-guided; a new one is a hypercube unless TabPFN is switched on for
    round 1 and the day 0 data has at least two results.
    """
    ss = st.session_state
    if ss.base is not None:
        return ss.base.can_guide()
    return bool(ss.f_use_day0) and _day0_results() >= 2


def _strategy_section(campaign, guided):
    ss = st.session_state
    st.subheader('Exploration and exploitation')
    if not guided:
        st.info(texts.LATIN_HYPERCUBE_DAY0 if ss.day0 is not None else texts.LATIN_HYPERCUBE)
    st.slider('Exploitation ratio (0 = explore, 1 = exploit)', min_value=0.0, max_value=1.0, step=0.05, key='f_exploit',
              disabled=not guided, help=texts.EXPLOIT_HELP)
    default = campaign.default_exploitation() if campaign is not None else 0.5
    st.caption(texts.EXPLOIT_DEFAULT.format(default))
    if not guided:
        return
    left, right = st.columns(2)
    with left:
        st.toggle('Distance penalty against clustered recipes', key='f_penalty_on', help=texts.PENALTY_HELP)
        st.slider('Penalty (0 = low, 1 = high)', min_value=0.0, max_value=1.0, step=0.1, key='f_penalty',
                  disabled=not ss.f_penalty_on)
    with right:
        st.toggle('Fantasy batch', key='f_fantasy', help=texts.FANTASY_HELP)
        if ss.f_fantasy and not has_gpu():
            st.caption('Without a GPU this adds {} per recipe.'.format(insight.duration(int(ss.f_pool))))


def _advanced_section(guided):
    ss = st.session_state
    with st.expander('Advanced settings'):
        columns = st.columns(4)
        columns[0].number_input('Candidate recipes to score', min_value=10, max_value=200000, step=500, key='f_pool',
                                help='Random recipes the model scores each round. More finds better recipes and '
                                     'takes longer. Default: 10,000 with a GPU, 1,000 without.')
        columns[1].number_input('TabPFN estimators', min_value=1, max_value=32, step=1, key='f_estimators',
                                help='8 is what the benchmark used. Fewer is faster and slightly less accurate.')
        columns[2].number_input('Random seed', min_value=0, max_value=10 ** 9, step=1, key='f_seed',
                                help='The same seed, data and settings give the same round.')
        columns[3].number_input('Hill-climbing: most moves per climb', min_value=1, max_value=200, step=1,
                                key='f_climb_moves')
        if guided:
            st.caption('{} A round with {:,} candidates takes {} on this computer; the first one also loads the '
                       'model.'.format('GPU found.' if has_gpu() else 'No GPU found.', int(ss.f_pool),
                                       insight.duration(int(ss.f_pool))))


def generate(campaign, guided, slot):
    """Propose the round, with a progress bar in ``slot``, and open the round screen. Returns an
    error message, or None."""
    ss = st.session_state
    options = {'n_samples': int(ss.f_samples), 'guided': guided}
    if guided:
        options.update(exploitation=float(ss.f_exploit), fantasy=bool(ss.f_fantasy), pool_size=int(ss.f_pool),
                       penalty=float(ss.f_penalty) if ss.f_penalty_on else None)
    start = 'Fitting the model (the first round also loads it)...' if guided else 'Drawing the Latin hypercube...'
    with progress_bar.shown(slot, start):           # the round is stored inside: a click meanwhile does not lose it
        try:
            proposal = campaign.propose(**options)
        except (CampaignError, VariableError) as error:
            return str(error)
        except Exception as error:      # the model's own failures (no licence, no memory) are shown, not thrown
            return 'The model could not run: {}: {}'.format(type(error).__name__, error)
        ss.round = {'campaign': campaign, 'proposal': proposal, 'climbed': None, 'replicates': int(ss.f_replicates),
                    'tables': {'plain': proposal.table}, 'edits': {'plain': 0, 'climbed': 0}, 'version': 0,
                    'staged': {}}
        ss.r_hill = False
        ss.notice = None
        state.go('round')
    return None


def _form(design, campaign, message):
    """Draw the form. Returns True when the user has just generated a round (gui/app.py then shows it)."""
    ss = st.session_state
    base = ss.base
    top = st.columns(2)
    labels = [spec.label for spec in MODELS.values()]
    top[0].selectbox('Model', labels, key='f_model', disabled=base is not None,
                     help=model_spec(state.model_key()).note)
    top[1].text_input('Campaign name', key='f_name', disabled=base is not None)
    if base is not None:
        _data_summary(base)
    else:
        _day0_section(design)
    st.subheader('Size of the round')
    size = st.columns(2)
    size[0].number_input('Recipes per round', min_value=1, max_value=MAX_SAMPLES, step=1, key='f_samples')
    size[1].number_input('Replicates of each recipe', min_value=1, max_value=MAX_REPLICATES, step=1,
                         key='f_replicates', help='Each replicate is its own well and its own row of results.')
    paired = next((v for v in design.variables if getattr(v, 'paired', False)), None)
    if paired is not None:
        k = len(paired.categories)
        st.caption('Every recipe is made with each {} ({}): {} recipes x {} x {} replicate{} = {} samples.'.format(
            paired.name, ', '.join(paired.categories), int(ss.f_samples), k, int(ss.f_replicates),
            's' if int(ss.f_replicates) != 1 else '', int(ss.f_samples) * k * int(ss.f_replicates)))
    _liquid_section(design)
    _variables_section(known_columns())
    objective_builder.render(design, campaign)
    ready = _issues_section(design, campaign, message)
    guided = is_guided()
    _strategy_section(campaign, guided)
    _advanced_section(guided)
    number = campaign.next_round if campaign is not None else (base.next_round if base is not None else 1)
    if st.button('Generate round {} data'.format(number), type='primary', key='b_generate',
                 disabled=not (ready and campaign is not None)):
        error = generate(campaign, guided, st.empty())
        if not error:
            return True
        st.error(error)
    if not design.variables and not design.problems:
        st.caption('Complete at least one variable to generate the round.')
    return False


def render():
    """The set-up screen. Returns True when the user has just generated a round.

            Without data it is only the form; with data (a workbook or day 0 upload) the form is
            the first of five tabs, followed by the PCA map, progress, importance and interactions.
    """
    ss = st.session_state
    base = ss.base
    state.ensure_pool_size(st.empty())
    design = form.read(known_columns())
    campaign, message = build_campaign(design)
    head = st.columns([6, 1])
    if ss.mode == 'tutorial':
        head[0].title('Tutorial: {}'.format(ss.f_name))
    elif base is not None:
        head[0].title('{}: set up round {}'.format(base.name, base.next_round))
    else:
        head[0].title('New campaign')
    head[1].button('Home', key='b_home_setup', on_click=state.go, args=('home',), use_container_width=True)
    if ss.mode == 'tutorial':
        with st.expander('Tutorial: what to do on this screen', expanded=True):
            if base is None:
                st.markdown(texts.TUTORIAL_SETUP)
            else:
                st.markdown(texts.TUTORIAL_NEXT.format(last=max(base.rounds), next=base.next_round,
                                                       exploit=base.default_exploitation()))
    has_data = base is not None or ss.day0 is not None
    if not has_data:
        return _form(design, campaign, message)
    tabs = st.tabs(['Round settings', 'PCA map', 'Progress', 'Importance', 'Interactions'])
    with tabs[0]:
        if _form(design, campaign, message):
            return True
    if campaign is None:
        for tab in tabs[1:]:
            tab.info('Complete the variables on the first tab to see this.')
        return False
    with tabs[1]:
        insight.pca_tab(campaign, round_number=campaign.next_round, key='setup')
    with tabs[2]:
        insight.progress_tab(campaign)
    with tabs[3]:
        insight.importance_tab(campaign, key='setup')
    with tabs[4]:
        insight.interactions_tab(campaign, key='setup')
    return False


def render_upload():
    """The "Continue a campaign" screen: the workbook uploader (the file goes to ``inbox_workbook``)."""
    ss = st.session_state
    head = st.columns([6, 1])
    head[0].title('Continue a campaign')
    head[1].button('Home', key='b_home_upload', on_click=state.go, args=('home',), use_container_width=True)
    st.write('Upload the workbook you downloaded for the last round, with the result of every row filled in.')
    upload = st.file_uploader('Workbook (.xlsx)', type=['xlsx'], key='u_workbook')
    if upload is not None and ss.get('workbook_file') != upload.file_id:
        ss.workbook_file = upload.file_id
        ss.inbox_workbook = upload.getvalue()
        st.rerun()
    if ss.upload_error:
        st.error(ss.upload_error)
    st.caption('The workbook holds the whole campaign: variables, settings and every round so far. Nothing else '
               'is needed to carry on.')


def summary_table(campaign):
    """The variables of a campaign as a small table (used on the round screen)."""
    return pd.DataFrame([{'Variable': v.label, 'Type': v.kind,
                          'Values': ('{:g} to {:g}'.format(v.low, v.high) if v.kind == 'continuous' else
                                     ', '.join('{:g}'.format(x) for x in v.levels) if v.kind == 'discrete' else
                                     ', '.join(v.categories))} for v in campaign.variables])
