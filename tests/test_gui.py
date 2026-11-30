"""The app (gui/app.py), run headless with Streamlit's test client and a fast stand-in model.

The client cannot drive file uploaders or the editable table, so uploads are handed over
the way the uploaders do it (``inbox_workbook``, ``inbox_day0`` in the session state) and
table edits are tested through ``round_page.apply_edit``.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest  # noqa: E402

from metis.campaign import Campaign, tutorial  # noqa: E402
from metis.campaign import columns as col  # noqa: E402

from .helpers import register_fast_model  # noqa: E402
from .test_campaign_api import back_calculated, lab, measured_campaign, round_rows  # noqa: E402

FAST = register_fast_model()
FAST_LABEL = 'Fast test model'


def start():
    at = AppTest.from_file('gui/app.py', default_timeout=120)
    return ok(at.run())


def ok(at):
    """The run finished without an exception; returns the client for chaining."""
    assert not at.exception, [e.value for e in at.exception]
    return at


def keys(elements):
    return [element.key for element in elements]


def fill_row(at, r, kind, name, **values):
    """Fill variable row ``r``: ``kind`` and name, then number inputs / text inputs by their key suffix."""
    if kind != 'Continuous':
        ok(at.radio(key='row{}_kind'.format(r)).set_value(kind).run())
    at.text_input(key='row{}_name'.format(r)).set_value(name)
    if 'n' in values:
        ok(at.number_input(key='row{}_n'.format(r)).set_value(values.pop('n')).run())
    for suffix, value in values.items():
        key = 'row{}_{}'.format(r, suffix)
        (at.text_input if isinstance(value, str) else at.number_input)(key=key).set_value(value)
    return ok(at.run())


def new_campaign_with_three_variables(at):
    ok(at.button(key='b_new').click().run())
    rows = at.session_state['rows']
    fill_row(at, rows[0], 'Continuous', 'Mg', unit='mM', low=0.0, high=10.0, stock=500.0)
    ok(at.button(key='b_add').click().run())
    fill_row(at, at.session_state['rows'][1], 'Discrete', 'K', n=2, unit='mM', x0=40.0, x1=80.0, stock=4000.0)
    ok(at.button(key='b_add').click().run())
    fill_row(at, at.session_state['rows'][2], 'Categorical', 'Promoter', n=2, c0='T7', c1='T3')
    return ok(at.selectbox(key='f_model').set_value(FAST_LABEL).run())


def test_a_library_update_asks_for_a_restart():
    import metis
    at = start()
    assert not any('METIS was updated after this app started' in w.value for w in at.warning)
    loaded = metis._app_loaded_at
    metis._app_loaded_at = 0.0                  # as if every file changed after the app had loaded the library
    try:
        ok(at.run())
        assert any('METIS was updated after this app started' in w.value for w in at.warning)
    finally:
        metis._app_loaded_at = loaded
    ok(at.run())
    assert not any('METIS was updated after this app started' in w.value for w in at.warning)


def test_home_has_one_main_button_and_two_below():
    at = start()
    assert keys(at.button) == ['b_new', 'b_continue', 'b_tutorial']
    assert [b.label for b in at.button] == ['Start a new campaign', 'Continue a campaign', 'Tutorial']
    assert at.session_state['page'] == 'home' and at.title[0].value == 'METIS'


def test_generate_waits_for_one_complete_variable():
    at = start()
    ok(at.button(key='b_new').click().run())
    assert at.session_state['page'] == 'setup' and at.session_state['mode'] == 'new'
    assert at.selectbox(key='f_model').options == ['TabPFN-3.5', FAST_LABEL]
    assert at.number_input(key='f_samples').value == 10 and at.number_input(key='f_replicates').value == 1
    assert at.toggle(key='f_lh').value is True and at.number_input(key='f_droplet').value == 4.0
    assert at.slider(key='f_exploit').value == 0.5 and at.slider(key='f_exploit').disabled      # round 1 is random
    assert any('Latin hypercube' in info.value for info in at.info)
    generate = at.button(key='b_generate')
    assert generate.disabled and generate.label == 'Generate round 1 data'
    r = at.session_state['rows'][0]
    at.text_input(key='row{}_name'.format(r)).set_value('Mg')
    ok(at.number_input(key='row{}_low'.format(r)).set_value(0.0).run())
    assert at.button(key='b_generate').disabled
    assert [w.value for w in at.warning] == ['Mg: enter the minimum and the maximum.', 'Mg: enter the stock concentration.']
    at.number_input(key='row{}_high'.format(r)).set_value(10.0)
    ok(at.number_input(key='row{}_stock'.format(r)).set_value(5.0).run())
    assert at.button(key='b_generate').disabled                          # the maximum is above the stock
    assert any('above the stock concentration' in e.value for e in at.error)
    ok(at.number_input(key='row{}_stock'.format(r)).set_value(500.0).run())
    assert not at.button(key='b_generate').disabled and not at.warning and not at.error
    ok(at.button(key='b_add').click().run())                             # an untouched extra row is ignored
    assert len(at.session_state['rows']) == 2 and not at.button(key='b_generate').disabled
    ok(at.button(key='b_remove{}'.format(at.session_state['rows'][1])).click().run())
    assert len(at.session_state['rows']) == 1


def test_form_names_what_is_missing():
    at = start()
    ok(at.button(key='b_new').click().run())
    fill_row(at, at.session_state['rows'][0], 'Discrete', 'K', n=3, x0=40.0, x2=40.0, stock=4000.0)
    assert [w.value for w in at.warning] == ['K: fill in all 3 steps.']
    ok(at.number_input(key='row{}_x1'.format(at.session_state['rows'][0])).set_value(80.0).run())
    assert [w.value for w in at.warning] == ['K lists the same step twice.']
    ok(at.number_input(key='row{}_x2'.format(at.session_state['rows'][0])).set_value(120.0).run())
    assert not at.warning and not at.button(key='b_generate').disabled
    ok(at.button(key='b_add').click().run())
    r = at.session_state['rows'][1]
    fill_row(at, r, 'Categorical', 'k', n=2, c0='a')
    assert sorted(w.value for w in at.warning) == ['k: fill in all 2 categories.']
    ok(at.text_input(key='row{}_c1'.format(r)).set_value('b').run())
    assert [w.value for w in at.warning] == ['Two variables are called "k".'] and at.button(key='b_generate').disabled
    ok(at.toggle(key='f_lh').set_value(False).run())                     # without liquid handling: no stock boxes
    assert not [k for k in keys(at.number_input) if k.endswith('_stock')]


def test_new_campaign_round_one_is_a_latin_hypercube():
    at = new_campaign_with_three_variables(start())
    at.number_input(key='f_samples').set_value(6)
    ok(at.number_input(key='f_replicates').set_value(2).run())
    assert [w.value for w in at.warning] == [] and not at.button(key='b_generate').disabled
    ok(at.button(key='b_generate').click().run())
    assert at.session_state['page'] == 'round'
    rnd = at.session_state['round']
    proposal, table = rnd['proposal'], rnd['tables']['plain']
    assert not proposal.guided and proposal.round == 1 and list(table.columns) == [col.POINT, 'Mg', 'K', 'Promoter']
    assert len(table) == 6 and set(table['K']) <= {40.0, 80.0} and set(table['Promoter']) <= {'T7', 'T3'}
    assert [tab.label for tab in at.tabs] == ['Recipes', 'Pipetting information', 'PCA map']
    assert at.title[0].value == 'My campaign: round 1' and 'Latin hypercube' in at.caption[0].value
    assert 'r_hill' not in keys(at.toggle)                               # no model yet: nothing to climb
    assert set(keys(at.button)) == {'b_back', 'b_home_round'}            # the set-up screen is gone
    staged = rnd['staged']['plain']
    assert staged['error'] is None and len(staged['plan'].layout) == 12
    loaded = Campaign.from_workbook(staged['workbook'], require_results=False)
    assert len(loaded.data) == 12 and loaded.data[col.REPLICATE].tolist() == [1, 2] * 6 and loaded.name == 'My campaign'
    assert any('All volumes are in µL' in m.value for m in at.markdown)
    assert any('rows to fill in' in m.value for m in at.markdown)
    ok(at.text_input(key='f_initials').set_value('MoS').run())
    assert not at.error
    ok(at.button(key='b_back').click().run())                            # back: the form is as it was left
    assert at.session_state['page'] == 'setup' and at.number_input(key='f_samples').value == 6
    assert at.text_input(key='row{}_name'.format(at.session_state['rows'][2])).value == 'Promoter'


def filled_workbook(n=12):
    campaign = measured_campaign(n)
    return campaign, campaign.to_workbook()


def test_continue_needs_every_result_then_guides_the_next_round():
    at = start()
    ok(at.button(key='b_continue').click().run())
    assert at.session_state['page'] == 'upload'
    unfinished = measured_campaign(6)
    unfinished.add_round(unfinished.propose(4))
    at.session_state['inbox_workbook'] = unfinished.to_workbook()
    ok(at.run())
    assert at.session_state['page'] == 'upload' and '4 of the 10 rows have no value' in at.error[0].value
    at.session_state['inbox_workbook'] = b'not a workbook'
    ok(at.run())
    assert 'cannot be opened' in at.error[0].value

    campaign, data = filled_workbook()
    at.session_state['inbox_workbook'] = data
    ok(at.run())
    assert at.session_state['page'] == 'setup' and at.session_state['mode'] == 'continue'
    assert at.title[0].value == 'test: set up round 2' and at.selectbox(key='f_model').value == FAST_LABEL
    assert [tab.label for tab in at.tabs] == ['Round settings', 'PCA map', 'Progress', 'Importance', 'Interactions']
    assert len(at.session_state['rows']) == 3 and at.number_input(key='f_samples').value == 12
    slider = at.slider(key='f_exploit')
    assert (slider.value, slider.min, slider.max, slider.disabled) == (0.5, 0.0, 1.0, False)
    assert at.toggle(key='f_penalty_on').value is False and at.toggle(key='f_fantasy').value is False
    at.toggle(key='f_penalty_on').set_value(True)
    at.toggle(key='f_fantasy').set_value(True)
    ok(at.number_input(key='f_samples').set_value(5).run())
    ok(at.slider(key='f_penalty').set_value(1.0).run())
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    settings = rnd['proposal'].settings
    assert at.session_state['page'] == 'round' and rnd['proposal'].guided and rnd['proposal'].round == 2
    assert (settings['exploitation'], settings['penalty'], settings['fantasy']) == (0.5, 1.0, True)
    table = rnd['tables']['plain']
    assert list(table.columns) == [col.POINT, 'Mg', 'K', 'Promoter'] + col.prediction_columns('sfGFP')
    assert len(table) == 5 and table[col.prediction_columns('sfGFP')].notna().all().all()
    assert [tab.label for tab in at.tabs] == ['Recipes', 'Pipetting information', 'PCA map', 'Progress', 'Importance',
                                              'Interactions']
    assert 'distance penalty, fantasy batch' in at.caption[0].value

    ok(at.toggle(key='r_hill').set_value(True).run())                    # hill-climbing: computed once, kept
    rnd = at.session_state['round']
    assert rnd['climbed'] is not None and rnd['climbed'].before is rnd['proposal'] and 'climbed' in rnd['tables']
    assert 'hill-climbing' in at.caption[0].value and 'climbed' in rnd['staged']
    second = Campaign.from_workbook(rnd['staged']['climbed']['workbook'], require_results=False)
    assert second.history[-1]['settings']['hill_climb'] is True and len(second.pending) == 5
    ok(at.toggle(key='r_hill').set_value(False).run())                   # and back
    assert 'hill-climbing' not in at.caption[0].value
    first = Campaign.from_workbook(at.session_state['round']['staged']['plain']['workbook'], require_results=False)
    assert first.history[-1]['settings']['hill_climb'] is False
    assert first.data.iloc[:12][campaign.names].equals(campaign.data[campaign.names])

    ok(at.button(key='b_importance_round').click().run())
    assert at.radio(key='i_scope_round').value == 'all'                 # every pair by default
    ok(at.number_input(key='i_pairs_round').set_value(20).run())
    ok(at.button(key='b_interactions_round').click().run())
    analysis = at.session_state['analysis']
    (choice, result), = analysis['interactions'].items()
    assert set(analysis['importance'].index) == {'Mg', 'K', 'Promoter'} and choice == ('all', 3, 20)
    assert len(result['table']) == 3 and result['names'] == ['Mg', 'K', 'Promoter']
    assert result['table']['Pairs compared'].max() <= 20
    assert 'b_importance_round' not in keys(at.button) and 'b_interactions_round' not in keys(at.button)
    downloads = {button.proto.label for button in at.get('download_button')}
    assert {'Download the pairs (.csv)', 'Download the matrix (.csv)'} <= downloads
    ok(at.radio(key='i_scope_round').set_value('top').run())             # only the two most important: one pair
    assert at.number_input(key='i_top_round').value == 2 and 'b_interactions_round' in keys(at.button)
    ok(at.button(key='b_interactions_round').click().run())
    results = at.session_state['analysis']['interactions']
    top = results[('top', 2, 20)]
    assert len(results) == 2 and len(top['table']) == 1 and top['names'] == list(analysis['importance'].index[:2])
    ok(at.radio(key='i_scope_round').set_value('all').run())             # the first result is kept
    assert 'b_interactions_round' not in keys(at.button)


def test_the_interaction_matrix_chart():
    from gui import charts
    from metis.campaign import analysis
    table = pd.DataFrame({'Variable A': ['Mg', 'Mg', 'K'], 'Variable B': ['K', 'Promoter', 'Promoter'],
                          'Interaction': [0.5, 0.1, 0.25], 'Pairs compared': [12, 9, 15]})
    names = ['Mg', 'K', 'Promoter']
    spec = charts.matrix(analysis.interaction_matrix(table, names), 'Interaction',
                         analysis.interaction_matrix(table, names, 'Pairs compared')).to_dict()
    diagonal, heat = spec['layer']
    cells = pd.DataFrame(spec['datasets'][heat['data']['name']])
    assert heat['mark']['type'] == 'rect' and len(cells) == 6                       # both halves
    assert set(zip(cells['row'], cells['column'], cells['value'], cells['pairs'])) == {
        ('Mg', 'K', 0.5, 12), ('K', 'Mg', 0.5, 12), ('Mg', 'Promoter', 0.1, 9), ('Promoter', 'Mg', 0.1, 9),
        ('K', 'Promoter', 0.25, 15), ('Promoter', 'K', 0.25, 15)}
    grey = pd.DataFrame(spec['datasets'][diagonal['data']['name']])
    assert (grey['row'] == grey['column']).all() and list(grey['row']) == names    # the diagonal: grey, no value
    assert heat['encoding']['x']['sort'] == names and heat['encoding']['y']['sort'] == names


def test_a_new_variable_needs_its_value_in_the_earlier_rounds():
    at = start()
    at.session_state['inbox_workbook'] = filled_workbook()[1]
    ok(at.run())
    ok(at.button(key='b_add').click().run())
    r = at.session_state['rows'][-1]
    fill_row(at, r, 'Continuous', 'DTT', unit='mM', low=0.0, high=2.0, stock=100.0)
    assert [w.value for w in at.warning] == ['DTT: enter the value it had in the data so far.']
    assert at.button(key='b_generate').disabled
    ok(at.number_input(key='row{}_past'.format(r)).set_value(0.0).run())
    assert not at.warning and not at.button(key='b_generate').disabled
    ok(at.button(key='b_remove{}'.format(at.session_state['rows'][1])).click().run())      # drop K
    ok(at.button(key='b_generate').click().run())
    campaign = at.session_state['round']['campaign']
    assert campaign.names == ['Mg', 'Promoter', 'DTT'] and campaign.extra == ['K'] and campaign.data['DTT'].eq(0).all()
    assert list(at.session_state['round']['tables']['plain'].columns)[1:4] == ['Mg', 'Promoter', 'DTT']


DAY0 = 'Mg (mM),K (mM),Promoter,Run,sfGFP\n' + ''.join(
    '{},{},{},run{},{}\n'.format(mg, k, p, i, 1 + 0.1 * mg + (p == 'T7') * 0.5 + k / 200)
    for i, (mg, k, p) in enumerate([(1, 40, 'T7'), (1, 40, 'T7'), (3, 80, 'T3'), (5, 40, 'T3'), (7, 80, 'T7'),
                                    (9, 40, 'T7'), (2, 80, 'T3'), (8, 80, 'T3')]))


def test_day0_data_makes_the_variables_and_guides_round_one():
    at = start()
    ok(at.button(key='b_new').click().run())
    at.session_state['inbox_day0'] = ('before.csv', DAY0.encode())
    ok(at.run())
    assert at.session_state['day0']['frame'].shape == (8, 5)
    assert at.multiselect(key='f_day0_measures').value == ['sfGFP']
    rows = at.session_state['rows']
    assert [at.text_input(key='row{}_name'.format(r)).value for r in rows] == ['Mg', 'K', 'Promoter']
    assert [at.radio(key='row{}_kind'.format(r)).value for r in rows] == ['Discrete', 'Discrete', 'Categorical']
    assert at.text_input(key='row{}_unit'.format(rows[0])).value == 'mM'
    assert any('"Run" was not made a variable' in c.value for c in at.caption)
    assert sorted(w.value for w in at.warning) == ['K: enter the stock concentration.', 'Mg: enter the stock concentration.']

    def screen():
        """What the strategy part of the screen shows: (hypercube message, slider disabled, modules shown)."""
        return (any('Latin hypercube spaced around your day 0 data' in i.value for i in at.info),
                at.slider(key='f_exploit').disabled, 'f_penalty_on' in keys(at.toggle))

    assert at.toggle(key='f_use_day0').value is False and screen() == (True, True, False)   # default: the hypercube
    at.number_input(key='row{}_stock'.format(rows[0])).set_value(500.0)
    at.number_input(key='row{}_stock'.format(rows[1])).set_value(4000.0)
    ok(at.selectbox(key='f_model').set_value(FAST_LABEL).run())
    assert not at.warning and screen() == (True, True, False)           # completing the form changes nothing
    assert [tab.label for tab in at.tabs][0] == 'Round settings'
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    assert not rnd['proposal'].guided and rnd['proposal'].round == 1
    assert rnd['proposal'].settings['spaced_around_recipes'] == 7        # 8 rows, one replicate pair
    campaign = rnd['campaign']
    assert campaign.rounds == [0] and campaign.data[col.ID].tolist() == [1, 1, 2, 3, 4, 5, 6, 7]      # a replicate pair
    space = campaign.space()
    day0_keys = set(space.keys(space.encode(campaign.data[campaign.names])))
    assert not day0_keys & set(space.keys(space.encode(rnd['tables']['plain'])))   # no day 0 recipe repeated
    loaded = Campaign.from_workbook(rnd['staged']['plain']['workbook'], require_results=False)
    assert loaded.rounds == [0, 1] and loaded.target == 'sfGFP' and len(loaded.pending) == len(rnd['tables']['plain'])

    ok(at.button(key='b_back').click().run())                            # the same data, round 1 chosen by TabPFN
    ok(at.toggle(key='f_use_day0').set_value(True).run())
    assert screen() == (False, False, True) and at.slider(key='f_exploit').min == 0.0
    ok(at.number_input(key='row{}_stock'.format(rows[1])).set_value(None).run())
    assert screen() == (False, False, True) and at.button(key='b_generate').disabled    # still the model, but blocked
    ok(at.number_input(key='row{}_stock'.format(rows[1])).set_value(4000.0).run())
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    assert rnd['proposal'].guided and rnd['campaign'].rounds == [0] and len(rnd['tables']['plain']) == 10

    ok(at.button(key='b_back').click().run())
    ok(at.button(key='b_remove_day0').click().run())
    assert at.session_state['day0'] is None and at.text_input(key='f_target').value == 'Result'
    at.session_state['inbox_day0'] = ('broken.csv', b'only text\nno numbers\n')
    ok(at.run())
    assert at.session_state['day0'] is None and 'Could not read "broken.csv"' in at.error[0].value


DAY0_MEANS = ('Mg (mM),K (mM),Promoter,sfGFP,sfGFP SD,Number of replicates\n'
              '1,40,T7,1.0,,\n1,40,T7,1.2,,\n3,80,T3,2.0,0.1,3\n5,40,T3,1.5,,\n7,80,T7,2.5,0.2,2\n9,40,T7,3.0,,\n')


def test_day0_data_with_means_standard_deviations_and_replicates():
    at = start()
    ok(at.button(key='b_new').click().run())
    at.session_state['inbox_day0'] = ('means.csv', DAY0_MEANS.encode())
    ok(at.run())
    assert at.multiselect(key='f_day0_measures').value == ['sfGFP']                       # not the last numeric column
    assert (at.selectbox(key='f_day0_sd::sfGFP').value, at.selectbox(key='f_day0_n').value) == ('sfGFP SD',
                                                                                          'Number of replicates')
    rows = at.session_state['rows']
    assert [at.text_input(key='row{}_name'.format(r)).value for r in rows] == ['Mg', 'K', 'Promoter']
    at.number_input(key='row{}_stock'.format(rows[0])).set_value(500.0)
    at.number_input(key='row{}_stock'.format(rows[1])).set_value(4000.0)
    ok(at.selectbox(key='f_model').set_value(FAST_LABEL).run())
    assert not at.error and not at.button(key='b_generate').disabled
    ok(at.selectbox(key='f_day0_sd::sfGFP').set_value(None).run())                 # the means then lack a spread
    assert 'Line 4: 3 replicates but no standard deviation' in at.error[0].value
    ok(at.selectbox(key='f_day0_sd::sfGFP').set_value('sfGFP SD').run())
    assert not at.error
    ok(at.button(key='b_generate').click().run())
    campaign = at.session_state['round']['campaign']
    assert campaign.n_measured == 9 and campaign.samples()[col.N].tolist() == [2, 3, 1, 2, 1]
    assert campaign.samples()[col.SD].iloc[[1, 3]].tolist() == [0.1, 0.2] and not at.get('progress')
    ok(at.button(key='b_back').click().run())
    assert any(e.label.startswith('Results per recipe') for e in at.expander)        # the Progress tab's table

    at.session_state['inbox_workbook'] = campaign.to_workbook()                     # continue from the day 0 data
    ok(at.run())
    assert at.session_state['mode'] == 'continue' and at.metric[2].value == '9'      # measurements, replicates counted
    assert at.session_state['base'].samples()[col.N].tolist() == [2, 3, 1, 2, 1]


def formula(at):
    return at.text_input(key='f_objective').value


def test_the_objective_builder_and_an_active_and_an_inactive_plasmid():
    at = new_campaign_with_three_variables(start())
    ok(at.text_input(key='f_target').set_value('Signal').run())
    assert any('Maximising the measured value **Signal** as it is' in s.value for s in at.success)
    ok(at.button(key='b_obj_plasmid').click().run())                             # the set-up button
    rows = at.session_state['rows']
    assert len(rows) == 4 and at.text_input(key='row{}_name'.format(rows[-1])).value == 'Plasmid'
    assert at.toggle(key='row{}_paired'.format(rows[-1])).value is True
    assert formula(at) == 'log2([active] / [inactive])' and at.text_input(key='f_objective_name').value == \
        'log2 fold change'
    assert any('Maximising **log2 fold change** = log2([active] / [inactive])' in s.value for s in at.success)
    assert not at.button(key='b_generate').disabled
    ok(at.button(key='b_obj_clear').click().run())
    assert formula(at) == '' and at.button(key='b_generate').disabled
    assert any('Write the objective' in e.value for e in at.error)
    for key in ('b_obj_in_0', 'b_obj_op_3', 'b_obj_in_1'):                         # [active], /, [inactive]
        ok(at.button(key=key).click().run())
    assert formula(at) == '[active] / [inactive]' and not at.button(key='b_generate').disabled
    ok(at.button(key='b_obj_undo').click().run())
    assert formula(at) == '[active] /' and any('not complete' in e.value for e in at.error)
    for key in ('b_obj_fn_0', 'b_obj_in_1', 'b_obj_op_6'):                         # log2(, [inactive], )
        ok(at.button(key=key).click().run())
    assert formula(at) == '[active] / log2([inactive])' and not at.button(key='b_generate').disabled
    ok(at.text_input(key='f_objective').set_value('[active] / [other]').run())   # typed by hand
    assert any('no input called [other]' in e.value for e in at.error) and at.button(key='b_generate').disabled
    ok(at.selectbox(key='f_obj_template').set_value('Difference: A - B').run())
    ok(at.button(key='b_obj_template').click().run())
    assert formula(at) == '[active] - [inactive]' and at.text_input(key='f_objective_name').value == 'Difference'
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    campaign = rnd['campaign']
    assert campaign.target == 'Difference' and campaign.paired.name == 'Plasmid' and not rnd['proposal'].guided
    loaded = Campaign.from_workbook(rnd['staged']['plain']['workbook'], require_results=False)
    assert len(loaded.pending) == 20 and loaded.data['Plasmid'].tolist()[:2] == ['active', 'inactive']
    assert loaded.objective.text == '[active] - [inactive]'
    assert any('10 recipes x 2 Plasmid x 1 replicate = **20 rows to fill in**' in m.value for m in at.markdown)


DAY0_PLASMIDS = 'Mg (mM),K (mM),Plasmid,Signal\n' + ''.join(
    '{},{},{},{}\n'.format(mg, k, plasmid, (1 + k / 100) * (1 + 0.08 * mg if plasmid == 'active' else 1))
    for mg, k in [(1, 40), (3, 80), (5, 120), (7, 160), (9, 40)] for plasmid in ('active', 'inactive'))


def test_day0_data_with_an_active_and_an_inactive_plasmid():
    at = start()
    ok(at.button(key='b_new').click().run())
    at.session_state['inbox_day0'] = ('plasmids.csv', DAY0_PLASMIDS.encode())
    ok(at.run())
    assert at.multiselect(key='f_day0_measures').value == ['Signal']
    rows = at.session_state['rows']
    assert [at.text_input(key='row{}_name'.format(r)).value for r in rows] == ['Mg', 'K', 'Plasmid']
    at.number_input(key='row{}_stock'.format(rows[0])).set_value(500.0)
    at.number_input(key='row{}_stock'.format(rows[1])).set_value(4000.0)
    ok(at.selectbox(key='f_model').set_value(FAST_LABEL).run())
    assert not at.warning and not at.error                                      # Signal maximised as it is
    ok(at.toggle(key='row{}_paired'.format(rows[2])).set_value(True).run())
    assert any('Write the objective' in w.value for w in at.warning) and at.button(key='b_generate').disabled
    ok(at.button(key='b_obj_template').click().run())                           # log2 fold change, active over inactive
    assert formula(at) == 'log2([active] / [inactive])' and not at.warning and not at.error
    assert any('log2 fold change' in frame.value.columns for frame in at.dataframe)      # the preview
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    assert not rnd['proposal'].guided and rnd['proposal'].settings['spaced_around_recipes'] == 5     # recipes, not rows
    samples = rnd['campaign'].samples()
    mg = np.array([1, 3, 5, 7, 9])
    assert samples['log2 fold change'].to_numpy() == pytest.approx(np.log2(1 + 0.08 * mg))
    assert rnd['campaign'].data[col.POINT].tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_plasmids_added_to_day0_data_without_them():
    at = start()
    ok(at.button(key='b_new').click().run())
    at.session_state['inbox_day0'] = ('before.csv', DAY0.encode())                 # 8 rows, 7 recipes, no plasmid
    ok(at.run())
    rows = at.session_state['rows']
    at.number_input(key='row{}_stock'.format(rows[0])).set_value(500.0)
    at.number_input(key='row{}_stock'.format(rows[1])).set_value(4000.0)
    ok(at.selectbox(key='f_model').set_value(FAST_LABEL).run())
    ok(at.button(key='b_obj_plasmid').click().run())
    plasmid = at.session_state['rows'][-1]
    assert formula(at) == 'log2([active] / [inactive])' and at.button(key='b_generate').disabled
    assert any('checked once the paired variable Plasmid is complete' in i.value for i in at.info)
    assert not any('no input called' in e.value for e in at.error)                 # only the row's own problem
    assert any('Plasmid: enter the value it had in the data so far' in w.value for w in at.warning)
    assert 'b_obj_plasmid' not in [b.key for b in at.button]
    ok(at.text_input(key='row{}_past'.format(plasmid)).set_value('active').run())
    assert any('Maximising **log2 fold change**' in s.value for s in at.success) and not at.error
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    data = rnd['campaign'].data
    assert data['Plasmid'].eq('active').all() and rnd['campaign'].n_recipes == 7
    filled = Campaign.from_workbook(rnd['staged']['plain']['workbook'], require_results=False)
    assert len(filled.pending) == 20 and filled.n_recipes == 17
    filled.data['sfGFP'] = filled.data['sfGFP'].fillna(1.5)
    again = start()
    again.session_state['inbox_workbook'] = filled.to_workbook()
    ok(again.run())
    assert [m.value for m in again.metric[1:3]] == ['17', '28']                     # recipes; samples, both plasmids


def test_tutorial_runs_two_rounds_with_the_simulated_lab():
    at = start()
    ok(at.button(key='b_tutorial').click().run())
    assert at.session_state['mode'] == 'tutorial' and len(at.session_state['rows']) == 11
    assert at.title[0].value == 'Tutorial: Borkowski tutorial' and 'step 1 of 3' in at.expander[0].markdown[0].value
    assert at.multiselect(key='f_day0_measures').value == ['Yield'] and not at.warning and not at.error
    assert not at.button(key='b_generate').disabled and at.slider(key='f_exploit').value == 0.5
    ok(at.selectbox(key='f_model').set_value(FAST_LABEL).run())
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    assert not rnd['proposal'].guided and rnd['proposal'].round == 1 and len(rnd['tables']['plain']) == 10
    assert rnd['proposal'].settings['spaced_around_recipes'] == 99       # plate 1's recipes, all distinct
    assert 'step 2 of 3' in at.expander[0].markdown[0].value and 'b_simulate' in keys(at.button)
    ok(at.button(key='b_simulate').click().run())
    base = at.session_state['base']
    assert at.session_state['page'] == 'setup' and at.session_state['mode'] == 'tutorial'
    assert base.rounds == [0, 1] and len(base.data) == 109 and not len(base.pending)
    assert len(at.session_state['rows']) == 11 and 'step 3 of 3' in at.expander[0].markdown[0].value
    assert at.slider(key='f_exploit').value == 0.5 and at.slider(key='f_exploit').min == 0.0    # first model round
    assert not at.slider(key='f_exploit').disabled and 'f_penalty_on' in keys(at.toggle)
    assert at.button(key='b_generate').label == 'Generate round 2 data' and not at.button(key='b_generate').disabled
    assert at.metric[0].value == '1' and at.metric[2].value == '109'
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    assert rnd['proposal'].round == 2 and rnd['proposal'].guided and rnd['proposal'].settings['exploitation'] == 0.5
    simulated = tutorial.simulate(base.data[base.data[col.ROUND] == 1])
    assert simulated.tolist() == base.data.loc[base.data[col.ROUND] == 1, 'Yield'].tolist()
    ok(at.button(key='b_home_round').click().run())                      # home offers the way back to the round
    assert at.session_state['page'] == 'home' and 'b_resume' in keys(at.button)
    ok(at.button(key='b_resume').click().run())
    assert at.session_state['page'] == 'round'


def edit_script():
    """Runs inside the test client: change cells of a proposed round the way the table editor reports them."""
    import streamlit as st

    from gui import round_page
    from metis.campaign import Campaign, Categorical, Continuous, LiquidHandling
    from tests.helpers import register_fast_model

    campaign = Campaign([Continuous('a', 0, 60, unit='mM', stock=100), Continuous('b', 0, 60, unit='mM', stock=100),
                         Categorical('c', ['x', 'y'])], model=register_fast_model(),
                        liquid_handling=LiquidHandling(sample_volume_ul=10))
    campaign.add_round(campaign.propose(12))
    campaign.data['Result'] = campaign.data['a'] * 0.1 - campaign.data['b'] * 0.05 + (campaign.data['c'] == 'x')
    proposal = campaign.propose(4)
    rnd = {'campaign': campaign, 'proposal': proposal, 'climbed': None, 'replicates': 1,
           'tables': {'plain': proposal.table}, 'edits': {'plain': 0, 'climbed': 0}, 'version': 0,
           'staged': {'plain': 'kept until an edit'}}
    start = proposal.table.copy()
    log = []

    def edit(**cells):
        """Apply {column: (row, value)} and record what happened."""
        edited = rnd['tables']['plain'].copy()
        for column, (row, value) in cells.items():
            edited.loc[row, column] = value
        st.session_state.notice = None
        changed = round_page.apply_edit(rnd, 'plain', proposal, edited)
        log.append({'changed': changed, 'notice': st.session_state.notice, 'table': rnd['tables']['plain'].copy(),
                    'edits': rnd['edits']['plain'], 'version': rnd['version'], 'staged': dict(rnd['staged'])})

    edit()                                          # nothing changed
    edit(a=(0, 3.333), c=(0, 'y' if start.loc[0, 'c'] == 'x' else 'x'))      # rounded to whole droplets
    edit(a=(1, 999.0))                              # above the range: its maximum
    edit(a=(2, 60.0), b=(2, 60.0))                  # 12 uL in a 10 uL sample: undone
    edit(a=(0, 3.33))                               # rounds back to the value it has
    st.session_state.log, st.session_state.start = log, start


def test_edited_cells_are_rounded_checked_and_predicted_again():
    at = ok(AppTest.from_function(edit_script, default_timeout=120).run())
    log, start = at.session_state['log'], at.session_state['start']
    predicted = col.prediction_columns('Result')[0]
    assert log[0]['changed'] is False and log[0]['staged'] == {'plain': 'kept until an edit'}
    first = log[1]
    assert first['changed'] and first['table'].loc[0, 'a'] == 3.32 and first['table'].loc[0, 'c'] != start.loc[0, 'c']
    assert first['table'].loc[0, predicted] != start.loc[0, predicted]                    # predicted again
    assert first['table'].loc[1:, :].equals(start.loc[1:, :])                             # other recipes untouched
    assert (first['edits'], first['version'], first['staged'], first['notice']) == (1, 1, {}, None)
    assert log[2]['table'].loc[1, 'a'] == 60.0 and log[2]['edits'] == 2
    undone = log[3]
    assert undone['changed'] and undone['table'].equals(log[2]['table']) and undone['edits'] == 2
    assert 'Data point 3 would need 12 µL, more than the 10 µL sample' in undone['notice'] and undone['version'] == 3
    assert 'already the nearest' in log[4]['notice'] and log[4]['table'].equals(log[2]['table'])


def test_pipettable_volume_is_set_kept_and_used():
    at = new_campaign_with_three_variables(start())
    assert at.number_input(key='f_pipettable').value is None                    # empty: the whole sample
    ok(at.number_input(key='f_pipettable').set_value(12.0).run())
    assert [w.value for w in at.warning] == ['The pipettable volume (12 µL) cannot be more than the sample volume '
                                             '(10 µL).'] and at.button(key='b_generate').disabled
    ok(at.number_input(key='f_pipettable').set_value(8.25).run())
    upload = 'Upload the concentrations in the 1.75 µL that the dispenser does not add (under Liquid handling).'
    assert [w.value for w in at.warning][1:] == [upload] and at.button(key='b_generate').disabled
    at.session_state['inbox_reserved'] = ('nothing.csv', b'Mg (mM),K (mM)\n0,0\n')     # none of the variables in it
    ok(at.run())
    assert len(at.warning) == 1 and not at.error and not at.button(key='b_generate').disabled
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    liquid = rnd['campaign'].liquid
    assert (liquid.sample_volume_ul, liquid.pipettable_ul) == (10.0, 8.25)
    assert any('"Water" tops each well up to 8.25 µL' in m.value for m in at.markdown)
    assert any('1.75 µL that the dispenser does not add' in c.value for c in at.caption)
    sums = rnd['staged']['plain']['plan'].table(1).fillna(0).sum()
    assert sums.tolist() == pytest.approx([8.248] * 10)                       # 2062 whole droplets of 4 nL
    ok(at.button(key='b_back').click().run())                            # back: the value is kept
    assert at.number_input(key='f_pipettable').value == 8.25
    filled = Campaign.from_workbook(rnd['staged']['plain']['workbook'], require_results=False)
    filled.data[filled.target] = lab(filled.data)
    again = start()                                                      # continuing the campaign restores it
    again.session_state['inbox_workbook'] = filled.to_workbook()
    ok(again.run())
    assert again.session_state['page'] == 'setup' and again.number_input(key='f_pipettable').value == 8.25


def pipettable_edit_script():
    """Runs inside the test client: an edit that fits the 10 uL sample but not the 8.25 uL the dispenser fills
    (no non-ASCII characters here: the client saves this function to a file in the system's encoding)."""
    import streamlit as st

    from gui import round_page
    from metis.campaign import Campaign, Continuous, LiquidHandling
    from tests.helpers import register_fast_model

    campaign = Campaign([Continuous('a', 0, 60, unit='mM', stock=100), Continuous('b', 0, 60, unit='mM', stock=100)],
                        model=register_fast_model(),
                        liquid_handling=LiquidHandling(sample_volume_ul=10, pipettable_volume_ul=8.25,
                                                       reserved_concentrations={'a': 0.0, 'b': 0.0}))
    proposal = campaign.propose(3)
    rnd = {'campaign': campaign, 'proposal': proposal, 'climbed': None, 'replicates': 1,
           'tables': {'plain': proposal.table}, 'edits': {'plain': 0, 'climbed': 0}, 'version': 0, 'staged': {}}
    log = []
    for a, b in ((50.0, 40.0), (40.0, 40.0)):              # 9 uL: fits the sample, not the dispenser; then 8 uL
        edited = rnd['tables']['plain'].copy()
        edited.loc[0, 'a'], edited.loc[0, 'b'] = a, b
        st.session_state.notice = None
        round_page.apply_edit(rnd, 'plain', proposal, edited)
        log.append((st.session_state.notice, rnd['tables']['plain'].loc[0, ['a', 'b']].tolist()))
    st.session_state.log, st.session_state.start = log, proposal.table.loc[0, ['a', 'b']].tolist()


def test_an_edit_must_fit_the_pipettable_volume():
    at = ok(AppTest.from_function(pipettable_edit_script, default_timeout=120).run())
    (undone, kept), first = at.session_state['log'], at.session_state['start']
    assert undone == ('Data point 1 would need 9 µL, more than the 8.25 µL that can be pipetted into each 10 µL '
                      'sample: the change was undone.', first)
    assert kept == (None, [40.0, 40.0])


def test_concentrations_in_the_part_not_pipetted_in_the_app():
    at = new_campaign_with_three_variables(start())
    ok(at.number_input(key='f_pipettable').set_value(8.25).run())
    shown = ' '.join(w.value for w in at.warning)                        # the warning is there before any upload
    for part in ('Enter the concentrations inside the 1.75 µL that the dispenser does not add',
                 'not** the concentrations they reach in the finished 10 µL sample',
                 'for example 20 mM in the 1.75 µL gives 3.5 mM in the 10 µL sample'):
        assert part in shown
    assert at.button(key='b_generate').disabled
    at.session_state['inbox_reserved'] = ('broken.csv', b'Mg (mM)\n20\n')            # no column for K
    ok(at.run())
    assert any('The concentrations from "broken.csv" cannot be used: there is no column for K (mM).' in e.value
               for e in at.error) and at.button(key='b_generate').disabled
    at.session_state['inbox_reserved'] = ('solution.csv', b'Mg (mM),K (mM),Enzymes (U)\n20,64,5\n')
    ok(at.run())
    assert not at.error and not at.button(key='b_generate').disabled
    table = next(d.value for d in at.dataframe if 'In the 1.75 µL (uploaded)' in d.value.columns)
    assert table['Variable'].tolist() == ['Mg (mM)', 'K (mM)']
    assert table['In the 1.75 µL (uploaded)'].tolist() == [20.0, 64.0]
    assert table['In the 10 µL sample'].tolist() == pytest.approx([3.5, 11.2])     # 20 x 1.75 / 10, 64 x 1.75 / 10
    assert any('Not variables, so not used: Enzymes (U).' in c.value for c in at.caption)
    assert any('so its values start there instead of at the minimum (0 mM)' in w.value for w in at.warning)
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    staged = rnd['staged']['plain']
    assert rnd['campaign'].liquid.reserved_concentrations == (('K', 64.0), ('Mg', 20.0))
    assert (rnd['tables']['plain']['Mg'] >= 3.5).all()
    assert any('That 1.75 µL already gives Mg 3.5 mM, K 11.2 mM in each sample; this table adds the rest.' in c.value
               for c in at.caption)
    rows, back = round_rows(staged['campaign']), back_calculated(staged['plan'], staged['campaign'])
    assert np.allclose(back['Mg'], rows['Mg'], atol=1e-9) and np.allclose(back['K'], rows['K'], atol=1e-9)
    ok(at.button(key='b_back').click().run())                            # back: the upload is kept
    assert at.session_state['f_reserved_file']['name'] == '"solution.csv"' and not at.button(key='b_generate').disabled
    ok(at.button(key='b_add').click().run())                             # a variable added later needs it too
    fill_row(at, at.session_state['rows'][-1], 'Continuous', 'DTT', unit='mM', low=0.0, high=2.0, stock=100.0)
    assert any('there is no column for DTT (mM)' in e.value for e in at.error) and at.button(key='b_generate').disabled
    ok(at.button(key='b_remove{}'.format(at.session_state['rows'][-1])).click().run())
    assert not at.error and not at.button(key='b_generate').disabled
    ok(at.button(key='b_remove_reserved').click().run())                 # without the upload: blocked again
    assert at.session_state['f_reserved_file'] is None and at.button(key='b_generate').disabled
    filled = Campaign.from_workbook(staged['workbook'], require_results=False)
    filled.data[filled.target] = lab(filled.data)
    again = start()                                                      # continuing: they come back from the workbook
    again.session_state['inbox_workbook'] = filled.to_workbook()
    ok(again.run())
    assert again.session_state['f_reserved_file']['name'] == 'the workbook'
    assert not again.button(key='b_generate').disabled
    table = next(d.value for d in again.dataframe if 'In the 1.75 µL (uploaded)' in d.value.columns)
    assert table['In the 10 µL sample'].tolist() == pytest.approx([3.5, 11.2])


def test_holding_variables_in_the_app():
    at = start()
    ok(at.button(key='b_new').click().run())
    at.session_state['inbox_day0'] = ('before.csv', DAY0.encode())
    ok(at.run())
    rows = at.session_state['rows']                                      # Mg, K, Promoter from the day 0 columns
    at.number_input(key='row{}_stock'.format(rows[0])).set_value(500.0)
    at.number_input(key='row{}_stock'.format(rows[1])).set_value(4000.0)
    ok(at.selectbox(key='f_model').set_value(FAST_LABEL).run())
    ok(at.toggle(key='row{}_hold'.format(rows[0])).set_value(True).run())          # hold Mg: it starts at the median
    assert at.number_input(key='row{}_held'.format(rows[0])).value == 4.0           # of 1, 1, 2, 3, 5, 7, 8, 9
    ok(at.toggle(key='row{}_hold'.format(rows[2])).set_value(True).run())          # hold Promoter
    ok(at.selectbox(key='row{}_held'.format(rows[2])).set_value('T3').run())
    assert not at.warning and not at.button(key='b_generate').disabled
    ok(at.toggle(key='f_use_day0').set_value(True).run())                # round 1 chosen by the model
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    table, fitted = rnd['tables']['plain'], rnd['proposal'].fitted
    assert rnd['proposal'].guided and (table['Mg'] == 4.0).all() and (table['Promoter'] == 'T3').all()
    names = fitted.space.feature_names
    assert sorted(set(fitted.X[:, names.index('Mg')])) == [1, 2, 3, 5, 7, 8, 9]    # the model sees day 0's values
    assert set(fitted.X[:, names.index('Promoter = T7')]) == {0.0, 1.0}
    assert any('Promoter is not pipetted: every well gets T3, set by hand.' in c.value for c in at.caption)
    sheet = rnd['staged']['plain']['plan'].table(1).fillna(0)
    assert np.allclose(sheet.loc['Mg (500 mM stock)'], 4.0 * 10 / 500)              # Mg has a stock: pipetted
    filled = Campaign.from_workbook(rnd['staged']['plain']['workbook'], require_results=False)
    assert (filled.pending['Mg'] == 4.0).all() and (filled.pending['Promoter'] == 'T3').all()     # filled in
    filled.data['sfGFP'] = filled.data['sfGFP'].fillna(1.5)
    again = start()                                                      # continuing: still held, at the latest value
    again.session_state['inbox_workbook'] = filled.to_workbook()
    ok(again.run())
    rows = again.session_state['rows']
    assert again.toggle(key='row{}_hold'.format(rows[0])).value is True
    assert again.number_input(key='row{}_held'.format(rows[0])).value == 4.0
    assert again.selectbox(key='row{}_held'.format(rows[2])).value == 'T3'
    assert not again.button(key='b_generate').disabled


def test_a_held_variable_needs_its_value_but_no_stock():
    at = new_campaign_with_three_variables(start())
    r = at.session_state['rows'][0]                                      # Mg
    at.number_input(key='row{}_stock'.format(r)).set_value(None)
    ok(at.toggle(key='row{}_hold'.format(r)).set_value(True).run())     # no data yet: nothing to start from
    assert at.number_input(key='row{}_held'.format(r)).value is None
    assert [w.value for w in at.warning] == ['Mg: enter the value it keeps in new recipes.']
    assert at.button(key='b_generate').disabled
    ok(at.number_input(key='row{}_held'.format(r)).set_value(6.0).run())
    assert not at.warning and not at.button(key='b_generate').disabled  # held: no stock needed
    ok(at.button(key='b_generate').click().run())
    rnd = at.session_state['round']
    assert (rnd['tables']['plain']['Mg'] == 6.0).all() and rnd['tables']['plain']['K'].nunique() > 1
    assert any('Mg is not pipetted: every well gets 6 mM, set by hand.' in c.value for c in at.caption)
