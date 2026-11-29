"""Results given as a mean with its standard deviation and number of replicates
(``metis.campaign.replicates``), and the progress reports of long computations
(``metis.progress``) with the app's progress bar (``gui.progress_bar``).

A fast stand-in model (tests/helpers.py) replaces TabPFN, except in the test marked ``tabpfn``.
"""
import io

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from metis import progress
from metis.campaign import Campaign, CampaignError, Continuous, LiquidHandling, VariableError, day0
from metis.campaign import columns as col
from metis.campaign import replicates as reps

from .helpers import register_fast_model
from .test_campaign_api import _edit, design, measured_campaign

FAST = register_fast_model()
DOT = progress.SEPARATOR


# --------------------------------------------------------------------------- the statistics
@pytest.mark.parametrize('n', range(1, 25))
def test_offsets_have_mean_zero_and_standard_deviation_one(n):
    z = reps.offsets(n)
    assert len(z) == n and abs(z.mean()) < 1e-12
    if n > 1:
        assert z.std(ddof=1) == pytest.approx(1.0, abs=1e-12) and np.all(np.diff(z) > 0)


def test_expanded_rows_keep_each_mean_and_standard_deviation():
    rows, y = reps.expand([1.0, 2.0, 5.0, 7.0], [np.nan, 0.3, 0.0, np.nan], [np.nan, 4, 2, 1])
    assert rows.tolist() == [0, 1, 1, 1, 1, 2, 2, 3]
    assert y[1:5].mean() == pytest.approx(2.0) and y[1:5].std(ddof=1) == pytest.approx(0.3)
    assert y[[0, 5, 6, 7]].tolist() == [1.0, 5.0, 5.0, 7.0]
    assert reps.counts([np.nan, 3.0, 1.0]).tolist() == [1, 3, 1]
    assert reps.expand([], [], [])[1].shape == (0,)


def test_pooled_statistics_equal_those_of_every_measurement():
    raw = np.random.default_rng(0).normal(10, 2, size=12)
    groups = np.repeat([3, 1, 2], 4)
    stats = reps.summarise(groups, raw, np.full(12, np.nan), np.full(12, np.nan))
    assert stats.index.tolist() == [1, 2, 3]
    for g in (1, 2, 3):
        x = raw[groups == g]
        assert stats.loc[g, 'n'] == 4 and stats.loc[g, 'mean'] == pytest.approx(x.mean())
        assert stats.loc[g, 'sd'] == pytest.approx(x.std(ddof=1))
    five = raw[:5]                                                      # a mean of five and two single values
    n, mean, sd = reps.combine([five.mean(), raw[5], raw[6]], [five.std(ddof=1), np.nan, np.nan], [5, np.nan, np.nan])
    assert n == 7 and mean == pytest.approx(raw[:7].mean()) and sd == pytest.approx(raw[:7].std(ddof=1))
    a, b = raw[:4], raw[4:10]                                           # two means
    n, mean, sd = reps.combine([a.mean(), b.mean()], [a.std(ddof=1), b.std(ddof=1)], [4, 6])
    assert n == 10 and mean == pytest.approx(raw[:10].mean()) and sd == pytest.approx(raw[:10].std(ddof=1))
    n, mean, sd = reps.combine([2.5], [np.nan], [np.nan])
    assert (n, mean) == (1, 2.5) and np.isnan(sd)
    assert reps.combine([], [], [])[0] == 0 and reps.summarise([], [], [], []).empty


# --------------------------------------------------------------------------- campaigns
def summary_table():
    """Recipe 1 measured in three rows, 2 as the mean of three, 3 once, 4 as the mean of two."""
    return pd.DataFrame({'Mg (mM)': [1, 1, 1, 5, 7, 9], 'K (mM)': [40, 40, 40, 80, 120, 160],
                         'Promoter': ['T7', 'T7', 'T7', 'T3', 'SP6', 'T7'], 'sfGFP': [1.0, 1.2, 0.9, 2.0, 2.5, 3.0],
                         'SD': [None, None, None, 0.2, None, '0,1'], 'n': [None, None, None, 3, None, 2]})


def test_day0_rows_can_be_means_with_their_standard_deviation():
    campaign = Campaign(design(), target='sfGFP', model=FAST, liquid_handling=LiquidHandling(sample_volume_ul=10))
    assert campaign.add_data(summary_table(), sd='SD', replicates='n') == 6
    data = campaign.data
    assert data[col.ID].tolist() == [1, 1, 1, 2, 3, 4] and data[col.N].fillna(1).tolist() == [1, 1, 1, 3, 1, 2]
    assert data[col.SD].iloc[[3, 5]].tolist() == [0.2, 0.1] and data[col.SD].iloc[[0, 4]].isna().all()
    samples = campaign.samples()
    assert samples[col.N].tolist() == [3, 3, 1, 2] and campaign.measurements == 9 and len(campaign.measured) == 6
    assert samples['sfGFP'].tolist() == pytest.approx([31 / 30, 2.0, 2.5, 3.0])
    assert samples[col.SD].iloc[0] == pytest.approx(np.std([1.0, 1.2, 0.9], ddof=1))
    assert samples[col.SD].iloc[[1, 3]].tolist() == pytest.approx([0.2, 0.1]) and np.isnan(samples[col.SD].iloc[2])
    fitted = campaign.fit()                                            # a mean of n reaches the model as n values
    assert len(fitted.y) == len(fitted.X) == 9
    assert fitted.y[3:6].mean() == pytest.approx(2.0) and fitted.y[3:6].std(ddof=1) == pytest.approx(0.2)
    assert fitted.y[7:9].mean() == pytest.approx(3.0) and fitted.y[7:9].std(ddof=1) == pytest.approx(0.1)
    assert (fitted.X[3:6] == fitted.X[3]).all() and not (fitted.X[3] == fitted.X[6]).all()
    proposal = campaign.propose(4)
    assert proposal.settings['training_rows'] == 9 and proposal.settings['best_measured'] == 3.0


def test_a_mean_counts_as_its_replicates():
    raw = pd.DataFrame({'Mg': [2, 2, 2, 8], 'K': [40, 40, 40, 160], 'Promoter': ['T7', 'T7', 'T7', 'T3'],
                        'sfGFP': [1.0, 1.4, 1.3, 2.0]})
    three = raw['sfGFP'].iloc[:3]
    summary = pd.DataFrame({'Mg': [2, 8], 'K': [40, 160], 'Promoter': ['T7', 'T3'], 'sfGFP': [three.mean(), 2.0],
                            col.SD: [three.std(ddof=1), None], col.N: [3, None]})
    one, other = Campaign(design(), target='sfGFP', model=FAST), Campaign(design(), target='sfGFP', model=FAST)
    one.add_data(raw)
    other.add_data(summary)                                            # the standard column names need no naming
    columns = ['sfGFP', col.SD, col.N]
    pd.testing.assert_frame_equal(one.samples()[columns], other.samples()[columns])
    assert one.measurements == other.measurements == 4 and len(other.data) == 2
    a, b = one.fit(), other.fit()
    assert np.array_equal(a.X, b.X) and a.y[:3].mean() == pytest.approx(b.y[:3].mean())
    assert a.y[:3].std(ddof=1) == pytest.approx(b.y[:3].std(ddof=1))
    plain = Campaign(design(), target='sfGFP', model=FAST)
    plain.add_data(summary, sd=None, replicates=None)                  # columns not used: two single values
    assert plain.measurements == 2 and plain.data[col.N].isna().all()


@pytest.mark.parametrize('change, message', [
    ({'n': [None, None, None, 2.5, None, 2]}, 'Line 5: the number of replicates must be a whole number from 1 to '
                                              '1,000, not 2.5'),
    ({'n': [None, None, None, 0, None, 2]}, 'Line 5: .*, not 0'),
    ({'n': [None, None, None, 3, None, 2000]}, 'Line 7: .*, not 2000'),
    ({'SD': [None, None, None, -0.2, None, 0.1]}, 'Line 5: a standard deviation cannot be negative'),
    ({'SD': [None, None, None, None, None, 0.1]}, 'Line 5: 3 replicates but no standard deviation'),
    ({'SD': [0.3, None, None, 0.2, None, 0.1]}, 'Line 2: a standard deviation needs the number of replicates'),
    ({'n': ['x', None, None, 3, None, 2]}, 'Line 2: "x" in the n column is not a number')])
def test_bad_standard_deviations_and_replicate_numbers(change, message):
    with pytest.raises(CampaignError, match=message):
        Campaign(design(), target='sfGFP', model=FAST).add_data(summary_table().assign(**change), sd='SD',
                                                                replicates='n')


def test_the_columns_for_the_standard_deviation_and_the_replicates():
    for options, message in [({'sd': 'missing'}, 'no "missing" column for the standard deviation'),
                             ({'sd': 'sfGFP'}, 'holds the measured value'), ({'replicates': 'Mg'}, '"Mg" is a variable'),
                             ({'sd': 'SD', 'replicates': 'SD'}, 'two different columns')]:
        with pytest.raises(CampaignError, match=message):
            Campaign(design(), target='sfGFP', model=FAST).add_data(summary_table(), **options)
    zero = summary_table().assign(SD=[0, None, None, 0.2, None, 0.1])  # an SD of 0 needs no replicate number
    assert Campaign(design(), target='sfGFP', model=FAST).add_data(zero, sd='SD', replicates='n') == 6
    spaced = summary_table().rename(columns={'SD': 'sfGFP  SD'})       # headers as they are, two spaces kept
    assert Campaign(design(), target='sfGFP', model=FAST).add_data(spaced, sd=' sfGFP  SD ', replicates='n') == 6
    for build in (lambda: Campaign([Continuous(col.SD, 0, 1)], model=FAST),
                  lambda: Campaign(design(), target='number of replicates', model=FAST),
                  lambda: Campaign(design(), target='Round', model=FAST)):
        with pytest.raises(VariableError):
            build()


def test_a_sample_can_be_entered_as_one_mean_in_the_workbook():
    campaign = measured_campaign(4, replicates=3)                       # sheet rows 2-13
    campaign.add_round(campaign.propose(3), replicates=3)               # samples 5, 6, 7 in rows 14-16, 17-19, 20-22
    data = campaign.to_workbook()
    header = [cell.value for cell in load_workbook(io.BytesIO(data))['Experiments'][1]]
    assert header[-3:] == ['sfGFP', col.SD, col.N]
    result, sd, n = (header.index(name) + 1 for name in ('sfGFP', col.SD, col.N))

    def fill(sheet, book, skip=()):
        for row, value in zip((14, 15, 16), (1.0, 1.1, 1.3)):          # sample 5: a row per replicate
            if row not in skip:
                sheet.cell(row=row, column=result, value=value)
        for column, value in ((result, 2.0), (sd, 0.1), (n, 3)):        # sample 6: the mean, in its first row
            sheet.cell(row=17, column=column, value=value)
        for column, value in ((result, 3.0), (sd, '0,05'), (n, 2)):     # sample 7: in its second row
            sheet.cell(row=21, column=column, value=value)

    loaded = Campaign.from_workbook(_edit(data, fill))
    assert len(loaded.data) == 12 + 3 + 1 + 1                           # the empty rows of samples 6 and 7 are gone
    samples = loaded.samples().set_index(col.ID)
    assert samples.loc[[5, 6, 7], col.N].tolist() == [3, 3, 2] and loaded.measurements == 12 + 8
    assert samples.loc[[6, 7], col.SD].tolist() == pytest.approx([0.1, 0.05])
    assert samples.loc[5, col.SD] == pytest.approx(np.std([1.0, 1.1, 1.3], ddof=1))
    assert loaded.data.loc[loaded.data[col.ID] == 7, col.REPLICATE].tolist() == [2]
    again = Campaign.from_workbook(loaded.to_workbook())
    pd.testing.assert_frame_equal(again.samples(), loaded.samples())
    with pytest.raises(CampaignError, match=r'1 of the 17 rows have no value in the "sfGFP" column: row 15 \(sample 5, '
                                            r'replicate 2\)'):
        Campaign.from_workbook(_edit(data, lambda sheet, book: fill(sheet, book, skip=(15,))))

    def old_format(sheet, book):                                        # a workbook from before the two columns
        sheet.delete_cols(n)
        sheet.delete_cols(sd)

    old = Campaign.from_workbook(_edit(measured_campaign(4).to_workbook(), old_format))
    assert old.samples()[col.N].tolist() == [1, 1, 1, 1] and old.data[col.SD].isna().all() and old.extra == []
    assert 'standard deviation in "Standard deviation"' in ' '.join(
        cell.value for (cell,) in load_workbook(io.BytesIO(data))['Instructions'].iter_rows())


def test_day0_templates_and_the_columns_found_by_name():
    template = day0.read_table(day0.template(design(), 'sfGFP').encode('utf-8-sig'), 'template.csv')
    assert list(template.columns)[-3:] == ['sfGFP', col.SD, col.N] and template[col.N].tolist()[2] == 3
    campaign = Campaign(design(), target='sfGFP', model=FAST)
    assert campaign.add_data(template) == 3 and campaign.measurements == 5
    frame = pd.DataFrame({'SDS (mM)': [1, 2], 'Replicate': [1, 2], 'n': [3, 3], 'sfGFP': [1.0, 2.0],
                          'Std. Dev. (a.u.)': [0.1, 0.2], 'Number of replicates': [3, 3]})
    assert day0.detail_columns(frame, 'sfGFP') == ('Std. Dev. (a.u.)', 'Number of replicates')
    for sd_name, n_name in [('sfGFP SD', 'Replicates'), ('SD sfGFP', 'sfGFP replicates'),
                            ('Standard deviation', 'No. of replicates')]:
        named = pd.DataFrame({'sfGFP': [1.0], sd_name: [0.1], n_name: [2]})
        assert day0.detail_columns(named, 'sfGFP') == (sd_name, n_name)
    assert day0.detail_columns(pd.DataFrame({'SD': [-1.0], 'Replicates': [2.5]})) == (None, None)
    variables, _ = day0.infer_variables(frame, 'sfGFP', ignore=['Std. Dev. (a.u.)', 'Number of replicates'])
    assert [v.name for v in variables] == ['SDS', 'Replicate', 'n']


# --------------------------------------------------------------------------- progress
def test_progress_parts_nest_and_never_go_back():
    assert not progress.active()
    progress.update(0.5, 'nobody listens')                              # without a listener nothing happens
    with progress.part(0.0, 1.0, 'nobody'):
        pass
    reports = []
    with progress.listen(lambda done, text: reports.append((round(done, 6), text))):
        assert progress.active()
        with progress.part(0.0, 0.5, 'first'):
            progress.update(0.5, 'half')
            with progress.part(0.5, 1.0, 'inner'):
                progress.update(0.5)
        progress.update(0.1, 'back')                                    # the bar never moves back
        with progress.part(0.5, 1.0, 'second'):
            pass
        with progress.listen(lambda done, text: pytest.fail('a second listener gets nothing')):
            progress.update(1.0, 'end')
    assert not progress.active()
    assert reports == [(0.0, 'first'), (0.25, 'first' + DOT + 'half'), (0.25, 'first' + DOT + 'inner'),
                       (0.375, 'first' + DOT + 'inner'), (0.5, 'first' + DOT + 'inner'), (0.5, 'first'),
                       (0.5, 'back'), (0.5, 'second'), (1.0, 'second'), (1.0, 'end')]
    assert progress.shares([1, 0, 3]) == [(0.0, 0.25), (0.25, 0.25), (0.25, 1.0)]
    assert progress.shares([0, 0]) == [(0.0, 0.5), (0.5, 1.0)]


def test_time_left_from_the_pace_since_the_first_step():
    clock = iter([0.0, 1.0, 2.0, 5.0])
    left = progress.TimeLeft(clock=lambda: next(clock))
    assert left(0.0) is None                                            # t = 0: nothing done yet (loading a model)
    assert left(0.1) is None                                            # t = 1: the pace counts from here
    assert left(0.11) is None                                           # t = 2: too little done to go by
    assert left(0.4) == pytest.approx(4.0 / 0.3 * 0.6)                  # t = 5: 30% in 4 s, 60% to go


def test_a_round_reports_its_progress_and_stays_the_same():
    campaign = measured_campaign(14)
    options = {'n_samples': 5, 'fantasy': True, 'hill_climb': True, 'climb_max_moves': 4}
    reports = []
    with progress.listen(lambda done, text: reports.append((done, text))):
        proposal = campaign.propose(**options)
    done = [d for d, _ in reports]
    assert done == sorted(done) and done[0] == 0.0 and done[-1] == pytest.approx(1.0)
    texts = ' | '.join(text for _, text in reports)
    for expected in ('Fitting Fast test model to 14 measurements', 'Scoring 400 candidate recipes',
                     'Fantasy batch' + DOT + 'recipe 2 of 5', 'Fantasy batch' + DOT + 'recipe 5 of 5',
                     'Predicting the 5 chosen recipes', 'Hill-climbing from the 5 best candidates' + DOT +
                     'move 1 of at most 4, 5 of 5 climbs still improving',
                     'Fantasy batch, chosen again with the climbed recipes' + DOT + 'recipe 5 of 5'):
        assert expected in texts, expected
    assert campaign.propose(**options).recipes.equals(proposal.recipes)          # listening changes nothing
    reports.clear()
    with progress.listen(lambda done, text: reports.append((done, text))):
        first = Campaign(design(), model=FAST).propose(8)
    texts = [text for _, text in reports]
    assert 'Drawing the Latin hypercube' + DOT + 'hypercube 20 of 20' in texts
    assert 'Drawing the Latin hypercube' + DOT + 'spreading the recipes out' in texts and reports[-1][0] == 1.0
    assert first.recipes.equals(Campaign(design(), model=FAST).propose(8).recipes)


@pytest.mark.tabpfn
@pytest.mark.slow
def test_tabpfn_reports_each_estimator():
    """The real model: a report after each estimator, every estimator in its own pass on a CPU."""
    pytest.importorskip('tabpfn')
    from tabpfn.settings import settings
    before = settings.tabpfn.max_batched_estimator_rows
    campaign = measured_campaign(12, liquid=False)
    campaign.model, campaign.model_options = 'tabpfn35', {'n_estimators': 2, 'device': 'cpu'}
    reports = []
    try:
        with progress.listen(lambda done, text: reports.append((done, text))):
            proposal = campaign.propose(3, pool_size=30)
    except Exception as error:      # no licence, no weights, the v2 package: nothing this test can check
        pytest.skip('TabPFN-3.5 is not usable here: {}'.format(error))
    texts = [text for _, text in reports]
    assert 'Scoring 30 candidate recipes' + DOT + 'estimator 1 of 2' in texts
    assert 'Scoring 30 candidate recipes' + DOT + 'estimator 2 of 2' in texts
    assert 'Predicting the 3 chosen recipes' + DOT + 'estimator 2 of 2' in texts
    assert settings.tabpfn.max_batched_estimator_rows == before                  # TabPFN's setting is restored
    assert proposal.settings['model_description']['one_estimator_per_pass'] is True
    assert '_iter_forward_executor' not in vars(proposal.fitted.model.model_)        # TabPFN's own method again


# --------------------------------------------------------------------------- the app's charts and progress bar
def test_the_progress_chart_draws_one_standard_deviation_either_side():
    pytest.importorskip('altair')
    from gui import charts
    samples = pd.DataFrame({col.ID: [1, 2, 3, 4], col.ROUND: [0, 0, 1, 1], 'Yield': [1.0, 2.0, 1.5, 3.0],
                            col.SD: [np.nan, 0.2, np.nan, 0.3], col.N: [1, 3, 1, 2]})
    spec = charts.progress(samples, 'Yield', col.ROUND, col.ID, sd_column=col.SD, n_column=col.N).to_dict()
    rule = spec['layer'][0]
    assert rule['mark']['type'] == 'rule' and rule['encoding']['y']['field'] == 'low'
    assert rule['encoding']['y2']['field'] == 'high' and len(spec['layer']) == 4
    bars = pd.DataFrame(spec['datasets'][rule['data']['name']])
    assert bars['low'].tolist() == pytest.approx([1.8, 2.7]) and bars['high'].tolist() == pytest.approx([2.2, 3.3])
    assert bars['text'].tolist() == ['2 (mean of 3, SD 0.2)', '3 (mean of 2, SD 0.3)']
    assert len(charts.progress(samples, 'Yield', col.ROUND, col.ID).to_dict()['layer']) == 3     # no SD: no bars
    assert charts.measured(1.23456, 0.0512, 3) == '1.235 (mean of 3, SD 0.0512)' and charts.measured(2.0) == '2'


class FakeBar:
    """Records what a Streamlit progress bar was asked to show; raises ``error`` at call ``fail_at``."""

    def __init__(self, fail_at=None, error=None):
        self.calls, self.fail_at, self.error = [], fail_at, error

    def progress(self, value, text=None):
        self.calls.append((value, text))
        if len(self.calls) == self.fail_at:
            raise self.error


class FakeSlot:
    """An ``st.empty()``: draws the bar, and counts how often it was emptied."""

    def __init__(self, bar):
        self.bar, self.emptied = bar, 0

    def progress(self, value, text=None):
        self.bar.progress(value, text)
        return self.bar

    def empty(self):
        self.emptied += 1


def test_the_progress_bar_shows_the_reports_and_holds_back_a_rerun(monkeypatch):
    pytest.importorskip('streamlit')
    from gui import progress_bar
    monkeypatch.setattr(progress_bar, 'MIN_INTERVAL', 0.0)
    slot = FakeSlot(FakeBar())
    with progress_bar.shown(slot, 'Starting...'):
        with progress.part(0.0, 1.0, 'Scoring'):
            progress.update(0.5, 'estimator 1 of 2')
            progress.update(0.5, 'estimator 1 of 2')                    # the same again: not drawn twice
        with progress.part(1.0, 1.0):                                   # a part without a text keeps the last one
            pass
    assert slot.bar.calls == [(0, 'Starting...'), (0, 'Scoring'), (50, 'Scoring' + DOT + 'estimator 1 of 2'),
                              (100, 'Scoring')] and slot.emptied == 1
    assert progress_bar.about(42) == 'about 42 s' and progress_bar.about(300) == 'about 5 min'

    class Rerun(BaseException):
        """Stands in for Streamlit's request to rerun the script (a click while the work runs)."""

    monkeypatch.setattr(progress_bar, 'HELD', (Rerun,))
    bar, finished = FakeBar(fail_at=2, error=Rerun()), []
    slot = FakeSlot(bar)
    with pytest.raises(Rerun):
        with progress_bar.shown(slot, 'Starting...'):
            progress.update(0.3, 'a')                                   # Streamlit wants to rerun: held back
            progress.update(0.6, 'b')                                   # and nothing more is drawn
            finished.append(True)                                       # the work goes on to the end
    assert finished == [True] and len(bar.calls) == 2 and not progress.active()
    slot = FakeSlot(FakeBar())
    with pytest.raises(ValueError, match='model failed'):               # an error of the work is passed on
        with progress_bar.shown(slot, 'Starting...'):
            raise ValueError('model failed')
    assert slot.emptied == 1
    bar = FakeBar(fail_at=2, error=Rerun())
    with pytest.raises(Rerun):                                          # a held rerun wins over a later error
        with progress_bar.shown(FakeSlot(bar), 'Starting...'):
            progress.update(0.3, 'a')
            raise ValueError('model failed')
