"""The objective builder: what a campaign maximises, put together from what it measures.

The pieces are buttons (Streamlit has no drag and drop): a click adds an input (a measured
value, or a measured value with one category of the paired variable), an operator or a
function to the formula, which can also be typed or edited by hand. Templates fill in the
usual objectives (a fold change, its log2, a difference), and one button sets up an active
and an inactive plasmid. The formula is checked on every change; with data, the objective of
the first recipes is shown. Everything happens in button callbacks, before the formula box is
drawn, as Streamlit requires for a widget's value.
"""
import re

import streamlit as st

from metis.campaign import Categorical
from metis.campaign import columns as col
from metis.campaign.objective import input_names

from . import form, state, texts

TEMPLATES = {                                   # label: (formula with {a} and {b}, the objective's name)
    'log2 fold change: log2(A / B)': ('log2([{a}] / [{b}])', 'log2 fold change'),
    'Fold change: A / B': ('[{a}] / [{b}]', 'Fold change'),
    'Difference: A - B': ('[{a}] - [{b}]', 'Difference'),
    'Relative change: (A - B) / B': ('([{a}] - [{b}]) / [{b}]', 'Relative change'),
    'One value: A': ('[{a}]', ''),
}
OPERATORS = [(r'\+', '+'), (r'\-', '-'), ('×', '*'), ('÷', '/'), ('power ^', '^'), ('(', '('), (')', ')'),
             (',', ',')]                     # labels are Markdown: a lone + or - would be an empty list
FUNCTIONS = [('log2( )', 'log2('), ('log10( )', 'log10('), ('ln( )', 'ln('), ('exp( )', 'exp('),
             ('sqrt( )', 'sqrt('), ('abs( )', 'abs('), ('min( , )', 'min('), ('max( , )', 'max('),
             ('mean( , )', 'mean(')]
PLASMID = ('Plasmid', ['active', 'inactive'])   # the set-up button's paired variable
_PIECE = re.compile(r'\[[^\[\]]*\]|[A-Za-z_][A-Za-z0-9_]*\s*\(|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|\S')


# --------------------------------------------------------------------------- button callbacks
def add(piece):
    """Add ``piece`` to the end of the formula, spaced as one would type it."""
    ss = st.session_state
    current = (ss.f_objective or '').rstrip()
    joiner = '' if not current or current.endswith('(') or piece in (')', ',') else ' '
    ss.f_objective = current + joiner + piece


def undo():
    """Take the last piece off the formula."""
    ss = st.session_state
    text = (ss.f_objective or '').rstrip()
    pieces = list(_PIECE.finditer(text))
    ss.f_objective = text[:pieces[-1].start()].rstrip() if pieces else ''


def clear():
    """Empty the formula."""
    st.session_state.f_objective = ''


def use_template():
    """Put the chosen template, with the chosen inputs, into the formula (and name the objective)."""
    ss = st.session_state
    formula, name = TEMPLATES[ss.f_obj_template]
    ss.f_objective = formula.format(a=ss.f_obj_a, b=ss.f_obj_b)
    if name:
        ss.f_objective_name = name


def set_up_plasmids():
    """Add a paired variable for an active and an inactive plasmid (unless one is paired already)
    and make the objective the log2 fold change of the first measured value, active over inactive."""
    ss = st.session_state
    name, categories = PLASMID
    paired = next((r for r in ss.rows if ss.get('row{}_paired'.format(r))), None)
    if paired is None:
        state.add_row(Categorical(name, categories, paired=True))
    else:
        n = int(ss.get('row{}_n'.format(paired)) or 0)
        categories = [(ss.get('row{}_c{}'.format(paired, k)) or '').strip() for k in range(n)]
    measured = form.measured_values() or ['Result']
    inputs = list(input_names(measured[:1] if len(measured) == 1 else measured, categories))
    ss.f_objective = TEMPLATES['log2 fold change: log2(A / B)'][0].format(a=inputs[0], b=inputs[1])
    ss.f_objective_name = 'log2 fold change'


# --------------------------------------------------------------------------- drawing
def _buttons(pieces, key, per_line=9):
    """A line of buttons that add their pieces to the formula."""
    for start in range(0, len(pieces), per_line):
        columns = st.columns(per_line)
        for k, (label, piece) in enumerate(pieces[start:start + per_line]):
            columns[k].button(label, key='{}{}'.format(key, start + k), on_click=add, args=(piece,),
                              use_container_width=True)


def _templates(inputs):
    ss = st.session_state
    for key, position in (('f_obj_a', 0), ('f_obj_b', 1)):
        if ss.get(key) not in inputs:
            ss[key] = inputs[min(position, len(inputs) - 1)]
    columns = st.columns([2.6, 1.6, 1.6, 1.2])
    template = columns[0].selectbox('Start from a template', list(TEMPLATES), key='f_obj_template')
    columns[1].selectbox('A', inputs, key='f_obj_a')
    needs_b = '{b}' in TEMPLATES[template][0]
    columns[2].selectbox('B', inputs, key='f_obj_b', disabled=not needs_b)
    columns[3].markdown('&nbsp;')
    columns[3].button('Use it', key='b_obj_template', on_click=use_template, use_container_width=True)


def _preview(campaign):
    """The objective of the first recipes of the data so far, from the campaign the form describes."""
    if campaign is None or not len(campaign.data):
        return
    samples = campaign.samples().dropna(subset=[campaign.target])
    if not len(samples):
        st.caption('No recipe of the data so far has every input of the objective, so it cannot be shown yet.')
        return
    inputs = [] if campaign.simple else list(campaign.inputs)
    shown = samples[[col.ROUND, col.POINT, campaign.target] + inputs].head(5)
    st.caption('The objective of the first recipes of the data so far (each input is the mean of its replicates):')
    numbers = {name: st.column_config.NumberColumn(format='%.4g') for name in [campaign.target] + inputs}
    st.dataframe(shown, hide_index=True, use_container_width=True, column_config=numbers)


def render(design, campaign=None):
    """The Objective section of the set-up form. ``design``: the form as read (its inputs and the
    objective's problems); ``campaign``: the campaign it describes, if it is complete (for the preview)."""
    ss = st.session_state
    st.subheader('Objective: what to maximise')
    st.caption(texts.OBJECTIVE_HELP)
    inputs = list(design.inputs)
    if not inputs:
        st.info('Name the measured value first (or choose its column in the day 0 data).')
        return
    paired = next((v for v in design.variables if getattr(v, 'paired', False)), None)
    if paired is None and not design.paired_pending:
        left, right = st.columns([1.4, 3])
        left.button('Set up an active and an inactive plasmid', key='b_obj_plasmid', on_click=set_up_plasmids,
                    use_container_width=True)
        right.caption(texts.PLASMID_SETUP)
    st.markdown('**Click the pieces to build the formula** (or type it in the box below).')
    _buttons([(name, '[{}]'.format(name)) for name in inputs], 'b_obj_in_', per_line=min(max(len(inputs), 4), 6))
    _buttons(OPERATORS, 'b_obj_op_', per_line=8)
    _buttons(FUNCTIONS, 'b_obj_fn_', per_line=9)
    left, right, _ = st.columns([1, 1, 5])
    left.button('Undo', key='b_obj_undo', on_click=undo, use_container_width=True)
    right.button('Clear', key='b_obj_clear', on_click=clear, use_container_width=True)
    if len(inputs) > 1:
        _templates(inputs)
    columns = st.columns([3, 1.5])
    columns[0].text_input('Formula', key='f_objective', placeholder='for example ' + (
        'log2([{}] / [{}])'.format(inputs[0], inputs[1]) if len(inputs) > 1 else '[{}]'.format(inputs[0])),
        help=texts.FORMULA_HELP)
    columns[1].text_input('Name of the objective', key='f_objective_name',
                          placeholder='for example log2 fold change' if len(inputs) > 1 else inputs[0])
    if design.paired_pending and paired is None:
        st.info('The objective is checked once the paired variable {} is complete (see its row above).'.format(
            design.paired_pending[0]))
    elif design.objective_error:
        st.error(design.objective_error)
    elif design.formula is None:
        st.success('Maximising the measured value **{}** as it is.'.format(inputs[0]))
    else:
        name = design.objective_name or ('Objective' if len(inputs) > 1 else inputs[0])
        st.success('Maximising **{}** = {}'.format(name, design.formula))
    _preview(campaign)
