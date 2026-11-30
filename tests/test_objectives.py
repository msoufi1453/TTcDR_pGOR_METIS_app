"""Measured values, a paired variable and the objective (``metis.campaign.objective``): the formula
reader, combining the inputs' predictions, the model of the objective, and campaigns with an
active and an inactive plasmid or with two measured values.

Fast stand-in models (tests/helpers.py) replace TabPFN, except in the test marked ``tabpfn``.
"""
import io
import json

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from scipy.stats import norm

from metis import progress
from metis.campaign import (Campaign, CampaignError, Categorical, Continuous, Discrete, LiquidHandling, VariableError,
                            day0)
from metis.campaign import columns as col
from metis.campaign.models import MODELS
from metis.campaign.objective import Objective, ObjectiveError, ObjectiveModel, combine, input_names, usable
from metis.surrogates import Prediction, Surrogate

from .helpers import PAIRWISE, register_fast_model, register_pairwise_model

FAST = register_fast_model()
PROBABILITIES = (np.arange(64) + 0.5) / 64


@pytest.fixture(autouse=True, scope='module')
def pairwise_model():
    """The pairwise stand-in exists only while this module runs: the app lists every registered model."""
    register_pairwise_model()
    yield
    MODELS.pop(PAIRWISE, None)


# --------------------------------------------------------------------------- the formula
def test_the_inputs_of_an_objective():
    assert input_names(['Signal']) == {'Signal': ('Signal', None)}
    assert input_names([' GFP ', 'OD600']) == {'GFP': ('GFP', None), 'OD600': ('OD600', None)}
    assert input_names(['Signal'], ['active', 'inactive']) == {'active': ('Signal', 0), 'inactive': ('Signal', 1)}
    assert input_names(['GFP', 'OD'], ['a', 'b']) == {'GFP @ a': ('GFP', 0), 'GFP @ b': ('GFP', 1),
                                                      'OD @ a': ('OD', 0), 'OD @ b': ('OD', 1)}


@pytest.mark.parametrize('formula, expected', [
    ('log2([active] / [inactive])', 1.0), ('[active] / [inactive]', 2.0), ('[active]-[inactive]', 2.0),
    ('([active] - [inactive]) / [inactive]', 1.0), ('2 * [active] ^ 2 - 3', 29.0), ('2 * [active] ** 2 - 3', 29.0),
    ('-[inactive] + 1e1', 8.0), ('ln(exp([inactive]))', 2.0), ('log10([active] * 25)', 2.0),
    ('sqrt([active]) + abs(-[inactive])', 4.0), ('min([active], [inactive], 3)', 2.0), ('max([active], 10)', 10.0),
    ('mean([active], [inactive])', 3.0), ('log([active])', np.log(4.0)), ('[ active ] / [inactive]', 2.0)])
def test_formulas_are_computed(formula, expected):
    objective = Objective(formula, ['active', 'inactive'])
    assert objective.evaluate({'active': 4.0, 'inactive': 2.0}) == pytest.approx(expected)
    many = objective.evaluate({'active': np.full((2, 3), 4.0), 'inactive': np.full((2, 3), 2.0)})
    assert many.shape == (2, 3) and np.allclose(many, expected)


def test_what_an_objective_knows_about_itself():
    ratio = Objective(' log2( [active]  /[inactive]) ', ['active', 'inactive'], name=' log2   FC ')
    assert ratio.text == 'log2( [active] /[inactive])' and ratio.name == 'log2 FC' and not ratio.is_identity
    assert ratio.references == ['active', 'inactive'] and ratio.to_dict() == {'formula': ratio.text, 'name': 'log2 FC'}
    assert Objective('[inactive] / [active]', ['active', 'inactive']).references == ['inactive', 'active']
    one = Objective('([Signal])', ['Signal'])
    assert one.is_identity and one.name == 'Signal' and one.references == ['Signal']
    assert Objective('2 * [x]', ['x']).name == 'Objective' and Objective('[x]', ['x'], 'Yield').name == 'Yield'
    values = {'a': np.array([-1.0, 1.0]), 'b': np.array([1.0, 0.0])}
    undefined = Objective('log2([a] / [b])', ['a', 'b']).evaluate(values)
    assert np.isnan(undefined[0]) and np.isinf(undefined[1])                 # log of a negative value, a division by 0


@pytest.mark.parametrize('formula, message', [
    ('', 'Write the objective'), ('[active] / [other]', r'no input called \[other\]'),
    ('[active / [inactive]', 'not closed'), ('active / [inactive]', '"active" is not something the objective knows'),
    ('2[active]', 'an operator stands between'), ('log2[active]', 'not complete'),
    ('foo([active])', '"foo" is not a function'), ('[active].real', 'may only contain'),
    ("__import__('os')", '"__import__" is not a function'), ("'text'", 'may only contain'),
    ('[active] if [inactive] else 1', 'may only contain'), ('[active] > [inactive]', 'may only contain'),
    ('lambda: [active]', 'may only contain'), ('[active][0]', r'no input called \[0\]'),
    ('log2([active], [inactive])', 'takes exactly one value'), ('min([active])', 'at least 2 values'),
    ('log2(x=[active])', 'separated by commas'), ('3 + 4', 'must use at least one input'),
    ('log2', 'is a function: write log2'), ('[active] / / [inactive]', 'not complete')])
def test_formulas_that_cannot_be_used(formula, message):
    with pytest.raises(ObjectiveError, match=message):
        Objective(formula, ['active', 'inactive'])


# --------------------------------------------------------------------------- combining the inputs
def test_two_independent_inputs_combine_as_sampling_says():
    objective = Objective('log2([a] / [b])', ['a', 'b'])
    a, b = 8 + 0.5 * norm.ppf(PROBABILITIES), 2 + 0.2 * norm.ppf(PROBABILITIES)
    mean, std, low, high = combine(objective, {'a': np.tile(a, (3, 1)), 'b': np.tile(b, (3, 1))})
    rng = np.random.default_rng(0)
    sampled = np.log2(rng.normal(8, 0.5, 400_000) / rng.normal(2, 0.2, 400_000))
    assert mean.shape == (3,) and np.allclose(mean, mean[0])
    assert mean[0] == pytest.approx(sampled.mean(), abs=0.01) and std[0] == pytest.approx(sampled.std(), rel=0.05)
    assert low[0] == pytest.approx(np.quantile(sampled, 0.1), abs=0.03)
    assert high[0] == pytest.approx(np.quantile(sampled, 0.9), abs=0.03)
    one = combine(Objective('[a]', ['a']), {'a': a[None, :]})
    assert one[0][0] == pytest.approx(8.0) and one[1][0] == pytest.approx(a.std())
    three = Objective('[a] + [b] + [c]', ['a', 'b', 'c'])
    values = {'a': a[None, :], 'b': b[None, :], 'c': np.full((1, 64), 1.0)}
    first, again = combine(three, values), combine(three, values)        # random combinations, the same each time
    assert first[0][0] == pytest.approx(11.0, abs=0.05) and first[0][0] == again[0][0]


def test_an_objective_undefined_for_most_combinations_is_undefined():
    objective = Objective('log2([a])', ['a'])
    rows = np.vstack([np.linspace(-1, 3, 64), np.linspace(-3, 1, 64)])           # a quarter, three quarters negative
    mean, std, low, high = combine(objective, {'a': rows})
    positive = rows[0][rows[0] > 0]
    assert mean[0] == pytest.approx(np.log2(positive).mean()) and np.isnan([mean[1], std[1], low[1], high[1]]).all()
    ranked = usable([1.0, np.nan, 3.0], [0.1, np.nan, 0.2])
    assert ranked.mean.tolist() == [1.0, -2.0, 3.0] and ranked.std.tolist() == [0.1, 0.0, 0.2]
    nothing = usable([np.nan, np.nan], [np.nan, np.nan])
    assert nothing.mean.tolist() == [0.0, 0.0] and nothing.std.tolist() == [0.0, 0.0]


# --------------------------------------------------------------------------- the model of the objective
class Known(Surrogate):
    """A stand-in member: mean ``X @ weights + 1``, a fixed small spread. Records its fits and calls."""

    calls, fits = [], []

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float)

    def fit(self, X, y, noise_var=None):
        Known.fits.append((np.asarray(X, dtype=float), np.asarray(y, dtype=float)))
        return self

    def predict(self, X):
        Known.calls.append(len(X))
        X = np.asarray(X, dtype=float)
        return Prediction(X @ self.weights + 1.0, np.full(len(X), 0.01))


def test_the_model_of_the_objective_asks_each_measurement_at_each_category():
    Known.calls.clear()
    Known.fits.clear()
    objective = Objective('log2([active] / [inactive])', ['active', 'inactive'])
    model = ObjectiveModel(objective, input_names(['Signal'], ['active', 'inactive']),
                           lambda: Known([2.0, 3.0, 1.0]), paired_columns=[1, 2])      # x, then the plasmid's one-hot
    training = np.array([[0.0, 1, 0], [0.0, 0, 1], [1.0, 1, 0], [1.0, 0, 1]])
    model.fit_measurements({'Signal': (training, np.array([4.0, 2.0, 6.0, 4.0]))}, base_rows=2)
    X = np.array([[0.5, 1, 0], [2.0, 0, 1], [3.0, 1, 0]])                        # the plasmid columns do not matter
    details = model.details(X)
    assert Known.calls == [6]                                            # one call: each recipe at each category
    assert np.allclose(details['inputs']['active'], 2 * X[:, 0] + 4) and np.allclose(details['inputs']['inactive'],
                                                                                    2 * X[:, 0] + 2)
    assert np.allclose(details['mean'], np.log2((2 * X[:, 0] + 4) / (2 * X[:, 0] + 2)), atol=1e-3)
    assert (details['low'] < details['mean']).all() and (details['mean'] < details['high']).all()
    prediction = model.predict(X)
    assert np.allclose(prediction.mean, details['mean']) and np.allclose(prediction.std, details['std'])
    with pytest.raises(TypeError, match='only its clones'):
        model.fit(X, np.zeros(3))

    twin, calls = model.clone(), len(Known.calls)                                # the fantasy batch's refit
    base = np.array([[0.0, 1, 0], [1.0, 1, 0]])                                  # the campaign's recipes (Fitted.X)
    twin.refit(np.vstack([base, X[[2, 0]]]), np.zeros(4))
    assert len(Known.calls) == calls                                             # pretended values from memory, no call
    X_fit, y_fit = Known.fits[-1]
    assert len(y_fit) == 4 + 2 * 2                                               # every pick with each plasmid
    assert np.allclose(y_fit[4:], [2 * 3 + 4, 2 * 0.5 + 4, 2 * 3 + 2, 2 * 0.5 + 2])
    assert (X_fit[4:6, 1:] == [1, 0]).all() and (X_fit[6:, 1:] == [0, 1]).all()
    assert model.describe()['objective'] == objective.text and set(model.describe()['members']) == {'Signal'}


# --------------------------------------------------------------------------- campaigns with plasmids
def plasmid_design(volume=0.5):
    return [Continuous('Mg', 0, 10, unit='mM', stock=500), Discrete('K', [40, 80, 120, 160], unit='mM', stock=4000),
            Categorical('Plasmid', ['active', 'inactive'], volume_ul=volume, paired=True)]


def plasmid_lab(table):
    """A made-up system: both plasmids give more signal with more K; only the active one gains from Mg."""
    base = 1 + table['K'].astype(float) / 100
    return base * np.where(table['Plasmid'] == 'active', 1 + 0.08 * table['Mg'].astype(float), 1.0)


def plasmid_day0(n=10, seed=0):
    """Day 0 data: ``n`` recipes, each made with the active and with the inactive plasmid."""
    rng = np.random.default_rng(seed)
    recipes = pd.DataFrame({'Mg': rng.uniform(0, 10, n).round(2), 'K': rng.choice([40, 80, 120, 160], n)})
    table = pd.concat([recipes.assign(Plasmid=p) for p in ('active', 'inactive')], ignore_index=True)
    table['Signal'] = plasmid_lab(table)
    return table.rename(columns={'Mg': 'Mg (mM)', 'K': 'K (mM)'})


def plasmid_campaign(model=FAST, volume=0.5):
    return Campaign(plasmid_design(volume), measurements=['Signal'], objective='log2([active] / [inactive])',
                    objective_name='log2 fold change', model=model, name='plasmids',
                    liquid_handling=LiquidHandling(sample_volume_ul=10))


def test_a_campaign_with_an_active_and_an_inactive_plasmid():
    campaign = plasmid_campaign()
    assert campaign.inputs == {'active': ('Signal', 0), 'inactive': ('Signal', 1)} and not campaign.simple
    assert campaign.target == 'log2 fold change' and campaign.paired.name == 'Plasmid'
    assert campaign.columns[-7:] == ['Predicted log2 fold change', col.LOW, col.HIGH, 'Predicted Signal', 'Signal',
                                     col.SD, col.N]
    table = plasmid_day0()
    assert campaign.add_data(table) == 20 and campaign.n_measured == 20 and campaign.can_guide()
    assert campaign.n_recipes == 10                                             # each made with both plasmids
    data = campaign.data
    assert data[col.ID].tolist() == list(range(1, 21)) and data[col.POINT].tolist() == list(range(1, 11)) * 2
    samples = campaign.samples()
    assert len(samples) == 10 and samples[col.ID].tolist() == list(range(1, 11))
    assert samples['Plasmid'].eq('active').all() and samples['active n'].eq(1).all()
    expected = np.log2(1 + 0.08 * table['Mg (mM)'].to_numpy()[:10])
    assert samples['log2 fold change'].to_numpy() == pytest.approx(expected)
    assert samples['active'].to_numpy() == pytest.approx(table['Signal'].to_numpy()[:10])
    assert campaign.best()['log2 fold change'] == pytest.approx(expected.max())
    lonely = Campaign(plasmid_design(), measurements=['Signal'], objective='[active] - [inactive]', model=FAST)
    lonely.add_data(table.iloc[[0, 1, 10]])                                      # recipe 2 only with the active plasmid
    assert np.isnan(lonely.samples()['Objective'].iloc[1]) and lonely.samples()['inactive n'].tolist() == [1, 0]


def test_a_round_with_plasmids_from_proposal_to_workbook():
    campaign = plasmid_campaign(PAIRWISE)
    campaign.add_data(plasmid_day0(12))
    reports = []
    with progress.listen(lambda done, text: reports.append(text)):
        proposal = campaign.propose(4, penalty=0.5, fantasy=True, hill_climb=True, climb_max_moves=3)
    assert proposal.guided and list(proposal.prediction.columns) == ['mean', 'std', 'low', 'high', 'active', 'inactive']
    assert list(proposal.table.columns)[-5:] == ['Predicted log2 fold change', col.LOW, col.HIGH, 'Predicted active',
                                                 'Predicted inactive']
    prediction = proposal.prediction
    assert np.isfinite(prediction.to_numpy()).all() and (prediction['low'] <= prediction['high']).all()
    assert np.allclose(prediction['mean'], np.log2(prediction['active'] / prediction['inactive']), atol=0.05)
    measured = {(round(mg, 6), k) for mg, k in campaign.samples()[['Mg', 'K']].to_numpy()}
    assert not measured & {(round(mg, 6), k) for mg, k in proposal.recipes[['Mg', 'K']].to_numpy()}
    assert any('Hill-climbing' in text for text in reports) and proposal.settings['training_rows'] == 24
    assert campaign.add_round(proposal, replicates=2) == 1 and campaign.n_recipes == 16
    rows = campaign.data[campaign.data[col.ROUND] == 1].reset_index(drop=True)
    assert len(rows) == 4 * 2 * 2 and rows[col.ID].tolist() == [n for n in range(25, 33) for _ in range(2)]
    assert rows[col.POINT].tolist() == [p for p in range(1, 5) for _ in range(4)]
    assert rows['Plasmid'].tolist() == ['active', 'active', 'inactive', 'inactive'] * 4
    assert rows[col.REPLICATE].tolist() == [1, 2] * 8 and rows[col.WELL].tolist()[:3] == ['1A', '1B', '1C']
    for point in range(4):
        mine = rows[rows[col.POINT] == point + 1]
        assert mine['Predicted log2 fold change'].eq(prediction['mean'][point]).all()
        assert mine.loc[mine['Plasmid'] == 'active', 'Predicted Signal'].eq(prediction['active'][point]).all()
        assert mine.loc[mine['Plasmid'] == 'inactive', 'Predicted Signal'].eq(prediction['inactive'][point]).all()
        assert mine[['Mg', 'K']].nunique().eq(1).all()
    book = load_workbook(io.BytesIO(campaign.to_workbook()))
    state = json.loads(''.join(row[0][5:] for row in book['State'].iter_rows(min_row=2, values_only=True)))
    assert state['format'] == 2 and state['measurements'] == ['Signal']
    assert state['objective'] == {'formula': 'log2([active] / [inactive])', 'name': 'log2 fold change'}
    assert 'made with each Plasmid' in ' '.join(c.value for (c,) in book['Instructions'].iter_rows())
    loaded = Campaign.from_workbook(campaign.to_workbook(), require_results=False)
    pd.testing.assert_frame_equal(loaded.data, campaign.data, check_dtype=False)
    assert loaded.target == 'log2 fold change' and loaded.paired.name == 'Plasmid' and len(loaded.pending) == 16
    with pytest.raises(CampaignError, match='16 of the 40 rows have no value in the "Signal" column'):
        Campaign.from_workbook(campaign.to_workbook())
    pending = campaign.data[col.ROUND] == 1
    campaign.data.loc[pending, 'Signal'] = plasmid_lab(campaign.data.loc[pending])
    finished = Campaign.from_workbook(campaign.to_workbook())
    assert finished.next_round == 2 and len(finished.samples()) == 16
    round1 = finished.samples().query('Round == 1')
    assert round1['log2 fold change'].to_numpy() == pytest.approx(np.log2(1 + 0.08 * round1['Mg'].to_numpy()))
    assert finished.propose(3).guided and len(finished.importance(repeats=1, max_rows=20)) == 2
    assert set(finished.interactions(n_pairs=10)[['Variable A', 'Variable B']].iloc[0]) == {'Mg', 'K'}


def test_the_plasmid_takes_its_volume_in_every_sample():
    small, large = plasmid_campaign(volume=0.5), plasmid_campaign(volume=9.5)
    assert large.space().feasible_fraction() < small.space().feasible_fraction() == 1.0
    recipe = pd.DataFrame({'Mg': [10.0], 'K': [160.0]})                         # 0.2 + 0.4 uL, with 9.5 uL of plasmid
    with pytest.raises(CampaignError, match='Data point 1 needs more than'):
        large.add_round(recipe)
    assert small.add_round(recipe) == 1 and len(small.data) == 2                # the plasmid column is filled in


def test_two_measured_values_and_their_ratio():
    campaign = Campaign([Continuous('Mg', 0, 10), Discrete('K', [40, 80, 120, 160])], measurements=['GFP', 'OD600'],
                        objective='[GFP] / [OD600]', objective_name='GFP per OD', model=PAIRWISE)
    assert campaign.result_columns == ['GFP', 'GFP SD', 'OD600', 'OD600 SD', col.N]
    assert campaign.inputs == {'GFP': ('GFP', None), 'OD600': ('OD600', None)}
    rng = np.random.default_rng(3)
    table = pd.DataFrame({'Mg': rng.uniform(0, 10, 12), 'K': rng.choice([40, 80, 120, 160], 12)})
    table['OD600'] = 0.5 + table['K'] / 400
    table['GFP'] = table['OD600'] * (1 + table['Mg'] / 5)
    table['GFP SD'], table['OD600 SD'], table[col.N] = np.nan, np.nan, np.nan
    table.loc[0, ['GFP SD', 'OD600 SD', col.N]] = [0.1, 0.02, 3]                # the first row: means of three
    assert campaign.add_data(table) == 12 and campaign.n_measured == 14 and campaign.n_recipes == 12
    samples = campaign.samples()
    assert samples['GFP per OD'].to_numpy() == pytest.approx((1 + table['Mg'] / 5).to_numpy())
    assert samples['GFP n'].tolist() == [3] + [1] * 11 and samples['OD600 SD'].iloc[0] == pytest.approx(0.02)
    fitted = campaign.fit()
    assert set(fitted.model.members) == {'GFP', 'OD600'} and len(fitted.model.training['GFP'][1]) == 14
    assert campaign.propose(4).prediction[['GFP', 'OD600']].notna().all().all()
    for change, message in [({'OD600 SD': [np.nan] * 12}, 'Line 2: 3 replicates but no standard deviation of OD600'),
                            ({'GFP SD': [-1.0] + [np.nan] * 11}, 'a standard deviation of GFP cannot be negative')]:
        with pytest.raises(CampaignError, match=message):
            Campaign([Continuous('Mg', 0, 10)], measurements=['GFP', 'OD600'], objective='[GFP]',
                     model=FAST).add_data(table.assign(**change))
    partial = Campaign([Continuous('Mg', 0, 10)], measurements=['GFP', 'OD600'], objective='[GFP] / [OD600]',
                       model=FAST)
    assert partial.add_data(table[['Mg', 'GFP']]) == 12                          # OD600 not measured yet: empty
    assert partial.data['OD600'].isna().all() and not partial.can_guide()
    with pytest.raises(CampaignError, match='two measured results of GFP and of OD600'):
        partial.propose(3, guided=True)


@pytest.mark.parametrize('build, error, message', [
    (lambda: Campaign(plasmid_design(), measurements=['Signal'], model=FAST), CampaignError, 'Choose the objective'),
    (lambda: Campaign(plasmid_design(), measurements=['Signal'], objective='[active]', objective_name='inactive',
                      model=FAST), CampaignError, 'a name of its own'),
    (lambda: Campaign(plasmid_design(), measurements=['Signal'], objective='[active]', objective_name='Signal',
                      model=FAST), CampaignError, 'a name of its own'),
    (lambda: Campaign(plasmid_design(), measurements=['Signal'], objective='[active] / [plasmid]', model=FAST),
     CampaignError, r'no input called \[plasmid\]'),
    (lambda: Campaign(plasmid_design() + [Categorical('Strain', ['a', 'b'], paired=True)], measurements=['Signal'],
                      objective='[active]', model=FAST), VariableError, 'Only one variable'),
    (lambda: Categorical('Plasmid', ['active', 'inactive'], held_at='active', paired=True), VariableError,
     'both held'),
    (lambda: Categorical('Plasmid', ['active'], paired=True), VariableError, 'at least two'),
    (lambda: Campaign(plasmid_design() + [Continuous('active', 0, 1)], measurements=['Signal'], objective='[active]',
                      model=FAST), VariableError, 'used for a column'),
    (lambda: Campaign([Continuous('Mg', 0, 1)], measurements=['A', 'a'], model=FAST), CampaignError,
     'Two measured values are called'),
    (lambda: Campaign([Continuous('Mg', 0, 1)], measurements=['Round'], model=FAST), VariableError,
     'name of another column')])
def test_designs_that_cannot_be_used(build, error, message):
    with pytest.raises(error, match=message):
        build()


def test_an_identity_objective_with_plasmids_and_older_workbooks():
    only_active = Campaign(plasmid_design(), measurements=['Signal'], objective='[active]', model=FAST)
    assert only_active.target == 'Objective' and not only_active.simple
    simple = Campaign(plasmid_design()[:2], target='Yield', model=FAST)
    assert simple.simple and simple.columns[-6:] == ['Predicted Yield', col.LOW, col.HIGH, 'Yield', col.SD, col.N]
    simple.add_round(simple.propose(4))
    book = load_workbook(io.BytesIO(simple.to_workbook()))
    chunks = [row[0] for row in book['State'].iter_rows(min_row=2, values_only=True)]
    state = json.loads(''.join(c[5:] for c in chunks))
    for key in ('measurements', 'objective'):                                   # as METIS writes it (format 1)
        state.pop(key)
    state['format'] = 1
    sheet = book['State']
    sheet.delete_rows(2, sheet.max_row)
    sheet.cell(row=2, column=1, value='json:' + json.dumps(state))
    out = io.BytesIO()
    book.save(out)
    old = Campaign.from_workbook(out.getvalue(), require_results=False)
    assert old.simple and old.measurements == ['Yield'] and old.target == 'Yield' and len(old.pending) == 4


def test_redesigning_the_objective_and_the_measured_values():
    campaign = plasmid_campaign()
    campaign.add_data(plasmid_day0())
    difference = campaign.redesign(plasmid_design(), objective='[active] - [inactive]', objective_name='Difference')
    assert difference.target == 'Difference' and 'Predicted Difference' in difference.columns
    assert 'Predicted log2 fold change' in difference.extra                      # the old predictions are kept
    assert difference.samples()['Difference'].to_numpy() == pytest.approx(
        (difference.samples()['active'] - difference.samples()['inactive']).to_numpy())
    with pytest.raises(CampaignError, match=r'no input called \[active\]'):     # two measured values: "Signal @ active"
        campaign.redesign(plasmid_design(), measurements=['Signal', 'OD'])
    wider = campaign.redesign(plasmid_design(), measurements=['Signal', 'OD'],
                              objective='log2([Signal @ active] / [Signal @ inactive])')
    assert wider.data['OD'].isna().all() and wider.result_columns == ['Signal', 'Signal SD', 'OD', 'OD SD', col.N]
    assert col.SD in wider.extra and wider.data['Signal'].notna().all()          # the one SD column, kept as notes
    narrower = wider.redesign(plasmid_design(), measurements=['Signal'], objective='log2([active] / [inactive])')
    assert 'OD' in narrower.extra and narrower.measurements == ['Signal']


def test_day0_columns_of_several_measured_values():
    frame = pd.DataFrame({'Mg': [1.0, 2.0], 'GFP': [3.0, 4.0], 'GFP SD': [0.1, 0.2], 'SD OD600': [0.3, 0.1],
                          'OD600': [0.5, 0.6], 'SD': [0.2, 0.2]})
    assert day0.sd_column(frame, 'GFP', alone=False) == 'GFP SD' and day0.sd_column(frame, 'OD600', False) == 'SD OD600'
    assert day0.sd_column(frame, 'Mg', alone=False) is None and day0.sd_column(frame, 'Mg', alone=True) == 'SD'
    lines = day0.template(plasmid_design(), ['GFP', 'OD600']).splitlines()
    assert lines[0] == 'Mg (mM),K (mM),Plasmid,GFP,GFP SD,OD600,OD600 SD,Number of replicates'
    assert [line.split(',')[2] for line in lines[1:]] == ['active', 'inactive', 'active', 'active']
    back = day0.read_table('\n'.join(lines).encode(), 'template.csv')
    campaign = Campaign(plasmid_design(), measurements=['GFP', 'OD600'], objective='[GFP @ active] / [GFP @ inactive]',
                        model=FAST)
    assert campaign.add_data(back) == 4 and campaign.samples()['GFP @ active n'].tolist() == [2, 3]


@pytest.mark.tabpfn
@pytest.mark.slow
def test_a_plasmid_round_with_tabpfn35():
    """The real model: each estimator reported, the objective from its own predictive distributions."""
    pytest.importorskip('tabpfn')
    campaign = plasmid_campaign()
    campaign.add_data(plasmid_day0(12))
    campaign.model, campaign.model_options = 'tabpfn35', {'n_estimators': 2, 'device': 'cpu'}
    reports = []
    try:
        with progress.listen(lambda done, text: reports.append(text)):
            proposal = campaign.propose(3, pool_size=30)
    except Exception as error:      # no licence, no weights, the v2 package: nothing this test can check
        pytest.skip('TabPFN-3.5 is not usable here: {}'.format(error))
    prediction = proposal.prediction
    assert np.isfinite(prediction.to_numpy()).all() and (prediction['low'] < prediction['high']).all()
    assert (prediction['std'] > 0).all() and any(text.endswith('estimator 2 of 2') for text in reports)
    assert proposal.settings['model_description']['members']['Signal']['version'] == 'v3.5'
