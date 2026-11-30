"""What the app remembers between reruns: the screen, the form's fields and the round in progress.

Streamlit forgets a widget's value when the widget is not drawn, and the set-up form is
not drawn on the round screen. ``init`` therefore re-assigns every form key (prefixes
``f_`` and ``row``) on each run, which keeps them. Functions that change form keys run in
button callbacks, before the next run draws the widgets.
"""
import pandas as pd
import streamlit as st

from metis.campaign import DEFAULT_MODEL, MODELS, VariableError, day0, default_pool_size, tutorial
from metis.campaign import columns as col

KINDS = {'Continuous': 'continuous', 'Discrete': 'discrete', 'Categorical': 'categorical'}
KIND_LABELS = {kind: label for label, kind in KINDS.items()}
FORM_PREFIXES = ('f_', 'row')
DEFAULT_STEPS = 3


def form_defaults():
    """Default value of every ``f_`` form field."""
    return {'f_model': MODELS[DEFAULT_MODEL].label, 'f_name': 'My campaign', 'f_target': 'Result',
            'f_samples': 10, 'f_replicates': 1, 'f_lh': True, 'f_droplet': 4.0, 'f_volume': 10.0,
            'f_pipettable': None, 'f_reserved_file': None, 'f_diluent': 'Water', 'f_use_day0': False, 'f_exploit': 0.5,
            'f_penalty_on': False, 'f_penalty': 0.0, 'f_fantasy': False, 'f_estimators': 8, 'f_seed': 0,
            'f_climb_moves': 20, 'f_initials': '', 'f_objective': '', 'f_objective_name': '',
            'f_obj_template': 'log2 fold change: log2(A / B)', 'f_obj_a': None, 'f_obj_b': None}


def init():
    """Set missing session keys to their defaults and re-assign every form key.

            Re-assigning keeps a widget's value when the widget is not drawn in a run (Streamlit
            would otherwise drop it). Called at the start of every run.
    """
    ss = st.session_state
    for key, value in {'page': 'home', 'mode': None, 'rows': [], 'next_row': 1, 'base': None, 'day0': None,
                       'round': None, 'analysis': {}, 'notice': None, 'upload_error': None,
                       'day0_error': None, 'reserved_error': None, 'uploads': 0, 'scroll_top': False}.items():
        ss.setdefault(key, value)
    for key, value in form_defaults().items():
        ss.setdefault(key, value)
    for key in list(ss.keys()):
        if key.startswith(FORM_PREFIXES):
            ss[key] = ss[key]


def ensure_pool_size(slot):
    """Give the number of candidates its default. It depends on whether there is a GPU, and finding
    out imports PyTorch (seconds), so it waits until the set-up screen is first shown. The wait
    is announced in ``slot``, a place that exists on every run (see gui/round_page.py)."""
    ss = st.session_state
    if 'f_pool' not in ss:
        with slot, st.spinner('Checking for a GPU...'):
            ss.f_pool = default_pool_size(model_key())


def go(page):
    """Switch to ``page`` (home, upload, setup or round) and scroll to the top."""
    st.session_state.page = page
    st.session_state.scroll_top = True          # a new screen starts at its top (gui/app.py)


def model_key():
    """The registry key of the model chosen in the form."""
    label = st.session_state.f_model
    return next((key for key, spec in MODELS.items() if spec.label == label), DEFAULT_MODEL)


# --------------------------------------------------------------------------- the form's rows
def reset_form():
    """Delete every form key and variable row, then restore the defaults."""
    ss = st.session_state
    for key in [k for k in ss.keys() if k.startswith(FORM_PREFIXES)]:
        del ss[key]
    ss.rows, ss.next_row = [], 1
    for key, value in form_defaults().items():
        ss[key] = value


def add_row(variable=None):
    """A new variable row, empty or filled from a ``metis.campaign`` variable."""
    ss = st.session_state
    r = ss.next_row
    ss.next_row = r + 1
    ss.rows = list(ss.rows) + [r]
    ss['row{}_kind'.format(r)] = 'Continuous'
    ss['row{}_n'.format(r)] = DEFAULT_STEPS
    if variable is None:
        return r
    ss['row{}_kind'.format(r)] = KIND_LABELS[variable.kind]
    ss['row{}_name'.format(r)] = variable.name
    if variable.numeric:
        ss['row{}_unit'.format(r)] = variable.unit
        ss['row{}_stock'.format(r)] = variable.stock
    if variable.kind == 'continuous':
        ss['row{}_low'.format(r)], ss['row{}_high'.format(r)] = variable.low, variable.high
    elif variable.kind == 'discrete':
        ss['row{}_n'.format(r)] = len(variable.levels)
        for k, level in enumerate(variable.levels):
            ss['row{}_x{}'.format(r, k)] = float(level)
    else:
        ss['row{}_n'.format(r)] = len(variable.categories)
        ss['row{}_volume'.format(r)] = float(variable.volume_ul)
        for k, category in enumerate(variable.categories):
            ss['row{}_c{}'.format(r, k)] = category
    ss['row{}_hold'.format(r)], ss['row{}_held'.format(r)] = variable.held, variable.held_at
    ss['row{}_paired'.format(r)] = bool(getattr(variable, 'paired', False))
    return r


def recent_value(name, numeric):
    """The value variable ``name`` had in the most recent data (its median, or its most common
    entry): in the latest round of a running campaign, else in the day 0 data. None without it."""
    ss = st.session_state
    if ss.base is not None and name in ss.base.data.columns and len(ss.base.data):
        data = ss.base.data
        return day0.typical_value(data.loc[data[col.ROUND] == data[col.ROUND].max(), name], numeric)
    if ss.day0 is not None and name in ss.day0['frame'].columns:
        return day0.typical_value(ss.day0['frame'][name], numeric)
    return None


def prefill_held(r):
    """Switch callback: a variable that is now held starts at the value it had in the most recent data."""
    ss = st.session_state
    key = 'row{}_held'.format(r)
    if not ss.get('row{}_hold'.format(r)) or ss.get(key) not in (None, ''):
        return
    numeric = KINDS[ss.get('row{}_kind'.format(r), 'Continuous')] != 'categorical'
    value = recent_value((ss.get('row{}_name'.format(r)) or '').strip(), numeric)
    if value is not None:
        ss[key] = value


def remove_row(r):
    """Delete variable row ``r`` and all its widget keys."""
    ss = st.session_state
    ss.rows = [x for x in ss.rows if x != r]
    for key in [k for k in ss.keys() if k.startswith('row{}_'.format(r))]:
        del ss[key]


def set_rows(variables):
    """Replace the variable rows by one row per ``metis.campaign`` variable."""
    for r in list(st.session_state.rows):
        remove_row(r)
    for variable in variables:
        add_row(variable)


def rows_are_blank():
    """True when no row has a name or a value yet."""
    ss = st.session_state
    for r in ss.rows:
        prefix = 'row{}_'.format(r)
        for key in ss.keys():
            if key.startswith(prefix) and key[len(prefix):] not in ('kind', 'n', 'volume', 'hold') and \
                    ss[key] not in (None, ''):
                return False
    return True


# --------------------------------------------------------------------------- starting points
def _clear_work():
    ss = st.session_state
    ss.base, ss.day0, ss.round, ss.analysis = None, None, None, {}
    ss.notice = ss.upload_error = ss.day0_error = None


def start_new():
    """Button callback: an empty form with one variable row."""
    reset_form()
    _clear_work()
    add_row()
    st.session_state.mode = 'new'
    go('setup')


def start_upload():
    """Button callback: the "Continue a campaign" upload screen."""
    st.session_state.upload_error = None
    go('upload')


def start_tutorial():
    """Button callback: the form filled with the Borkowski design and its first plate as day 0 data."""
    ss = st.session_state
    reset_form()
    _clear_work()
    frame = tutorial.day0()
    ss.day0 = {'name': 'Borkowski et al. 2020, first plate', 'frame': frame, 'raw': frame}
    ss.f_day0_measures = [tutorial.TARGET]
    ss.f_name = tutorial.NAME
    ss.f_volume = tutorial.SAMPLE_VOLUME_UL
    set_rows(tutorial.variables())
    ss.mode = 'tutorial'
    go('setup')


def open_campaign(campaign, mode='continue'):
    """Show the set-up form for the next round of a campaign that already has data."""
    ss = st.session_state
    reset_form()
    _clear_work()
    ss.base = campaign
    ss.mode = mode
    ss.f_name, ss.f_target, ss.f_seed = campaign.name, ', '.join(campaign.measurements), campaign.seed
    if not campaign.simple:
        ss.f_objective, ss.f_objective_name = campaign.objective.text, campaign.target
    ss.f_model = MODELS[campaign.model].label
    if 'n_estimators' in campaign.model_options:
        ss.f_estimators = int(campaign.model_options['n_estimators'])
    ss.f_lh = campaign.liquid is not None
    if campaign.liquid is not None:
        ss.f_droplet, ss.f_volume = campaign.liquid.droplet_nl, campaign.liquid.sample_volume_ul
        ss.f_pipettable, ss.f_diluent = campaign.liquid.pipettable_volume_ul, campaign.liquid.diluent
        if campaign.liquid.reserved_concentrations is not None:
            known = dict(campaign.liquid.reserved_concentrations)
            numeric = [v for v in campaign.variables if v.numeric and v.name in known]
            ss.f_reserved_file = {'name': 'the workbook', 'frame': pd.DataFrame(
                [[known[v.name] for v in numeric]], columns=[v.label for v in numeric])}
    if campaign.history:
        ss.f_samples = int(campaign.history[-1].get('n_samples') or 10)
        ss.f_replicates = int(campaign.history[-1].get('replicates') or 1)
    ss.f_exploit = campaign.default_exploitation()
    set_rows(campaign.variables)
    for r, v in zip(ss.rows, campaign.variables):       # a held value starts as the one in the latest round
        value = recent_value(v.name, v.numeric) if v.held else None
        if value is not None and (v.numeric or value in v.categories):
            ss['row{}_held'.format(r)] = value
    go('setup')


# --------------------------------------------------------------------------- day 0 data
def load_day0(name, data):
    """Read an uploaded day 0 table. Columns are known by their name without the unit
    (``Mg (mM)`` -> ``Mg``); the unit goes to the variable row."""
    ss = st.session_state
    ss.day0_error = None
    try:
        raw = day0.read_table(data, name)
        names = [day0.split_header(c)[0] for c in raw.columns]
        if len(set(names)) < len(names):
            raise VariableError('Two columns have the same name.')
        frame = raw.copy()
        frame.columns = names
        numeric = day0.numeric_columns(frame)
        if not len(frame) or not numeric:
            raise VariableError('The file needs a header row, at least one row of data and a column of numbers for '
                                'the measured value.')
    except Exception as error:      # anything a broken upload can raise is shown to the user, not thrown
        ss.day0_error = 'Could not read "{}": {}'.format(name, error)
        return
    ss.day0 = {'name': name, 'frame': frame, 'raw': raw}
    sd, replicates = day0.detail_columns(frame)
    wanted = [m for m in measured_names(ss.f_target) if m in numeric]
    results = [c for c in numeric if c not in (sd, replicates) and not any(day0.sd_column(frame, m, False) == c
                                                                           for m in numeric if m != c)]
    ss.f_day0_measures = wanted or [(results or numeric)[-1]]
    ss.f_day0_n = replicates
    for m in ss.f_day0_measures:
        ss[sd_key(m)] = day0.sd_column(frame, m, len(ss.f_day0_measures) == 1)
    if rows_are_blank():
        rows_from_day0()


def measured_names(text):
    """The measured values typed into one box, separated by commas."""
    return [name for name in (' '.join(part.split()) for part in str(text or '').split(',')) if name]


def sd_key(measurement):
    """The form key of the day 0 column with a measured value's standard deviation."""
    return 'f_day0_sd::{}'.format(measurement)


def day0_measurements():
    """The day 0 columns chosen as measured values (those in the table)."""
    ss = st.session_state
    if ss.day0 is None:
        return []
    columns = list(ss.day0['frame'].columns)
    return [c for c in ss.get('f_day0_measures') or [] if c in columns]


def day0_detail_options():
    """The choices for the day 0 standard deviations and number of replicates: none or a numeric
    column that is not a measured value. A choice that is no longer offered becomes none."""
    ss = st.session_state
    frame = ss.day0['frame']
    measures = day0_measurements()
    options = [None] + [c for c in day0.numeric_columns(frame) if c not in measures]
    for m in measures:                              # a measured value just chosen: its column found by name
        if sd_key(m) not in ss:
            ss[sd_key(m)] = day0.sd_column(frame, m, len(measures) == 1)
    for key in ['f_day0_n'] + [sd_key(m) for m in measures]:
        if ss.get(key) not in options:
            ss[key] = None
    return options


def day0_details():
    """``({measured value: its standard deviation column or None}, number of replicates column or
    None)`` chosen for the day 0 data (empty without day 0 data)."""
    ss = st.session_state
    if ss.day0 is None:
        return {}, None
    measures = day0_measurements()
    columns = set(ss.day0['frame'].columns) - set(measures)

    def chosen(key):
        return ss.get(key) if ss.get(key) in columns else None

    return {m: chosen(sd_key(m)) for m in measures}, chosen('f_day0_n')


def rows_from_day0():
    """Replace the variable rows by a first guess from the day 0 columns (without the measured
    values and the columns chosen for their standard deviations and number of replicates)."""
    ss = st.session_state
    raw, frame = ss.day0['raw'], ss.day0['frame']
    names = list(frame.columns)
    sds, replicates = day0_details()
    ignore = [raw.columns[names.index(c)] for c in day0_measurements() + list(sds.values()) + [replicates]
              if c is not None]
    variables, skipped = day0.infer_variables(raw, None, ignore=ignore)
    set_rows(variables)
    ss.day0['skipped'] = skipped


def remove_day0():
    """Forget the day 0 upload (a new uploader key clears the file widget)."""
    ss = st.session_state
    ss.day0, ss.day0_error = None, None
    ss.uploads += 1             # a new key empties the file uploader


# --------------------------------------------------------------------------- the part not pipetted
def load_reserved(name, data):
    """Read an uploaded table of the concentrations inside the part of each sample the dispenser does
    not add. ``form.read`` checks it against the variables on every run."""
    ss = st.session_state
    ss.reserved_error = None
    try:
        frame = day0.read_table(data, name)
    except Exception as error:      # anything a broken upload can raise is shown to the user, not thrown
        ss.reserved_error = 'Could not read "{}": {}'.format(name, error)
        return
    ss.f_reserved_file = {'name': '"{}"'.format(name), 'frame': frame}


def remove_reserved():
    """Button callback: forget the uploaded concentrations (a new uploader key clears the file widget)."""
    ss = st.session_state
    ss.f_reserved_file, ss.reserved_error = None, None
    ss.uploads += 1
