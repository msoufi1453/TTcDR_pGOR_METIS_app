"""An active-learning campaign: its variables, its data and the next round.

    from metis.campaign import Campaign, Categorical, Continuous, Discrete, LiquidHandling

    campaign = Campaign(
        [Continuous('Mg-glutamate', 0, 10, unit='mM', stock=500),
         Discrete('K-glutamate', [40, 80, 120, 160], unit='mM', stock=3000),
         Categorical('Promoter', ['T7', 'T3'])],
        target='sfGFP', liquid_handling=LiquidHandling(sample_volume_ul=10))

    batch = campaign.propose(10)            # round 1: a Latin hypercube
    campaign.add_round(batch)
    campaign.save('round1.xlsx')            # fill in the sfGFP column, then
    campaign = Campaign.load('round1.xlsx')
    batch = campaign.propose(10)            # model-guided: predictions and 80% intervals

A campaign can measure several values in every sample and maximise an objective computed
from them, and one categorical variable can be paired, so that every recipe is made once
with each of its categories (``metis.campaign.objective``)::

    campaign = Campaign(
        [Continuous('Mg-glutamate', 0, 10, unit='mM', stock=500),
         Categorical('Plasmid', ['active', 'inactive'], volume_ul=0.5, paired=True)],
        measurements=['Signal'], objective='log2([active] / [inactive])', objective_name='log2 fold change',
        liquid_handling=LiquidHandling(sample_volume_ul=10))

Rounds are numbered from 1. Round 0 is data that existed before the campaign ("day 0",
``add_data``). Replicates of a recipe share its ``Sample ID``: each in a row of its own,
or summarised in one row as their mean with the standard deviation and ``Number of
replicates`` columns (``metis.campaign.replicates``). With a paired variable, each category
of a recipe has its own Sample ID and the recipe's samples share its ``Data point``.

Long computations report how far they are through ``metis.progress``.
"""
import copy
import datetime
import math
import platform
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import hillclimb, progress
from ..acquisition import UCB
from ..optimize import suggest
from ..surrogates import Prediction
from . import analysis, workbook
from . import columns as col
from . import replicates as reps
from .batch import make_selector, penalty_radius, spacing
from .liquid import Issue, LiquidHandling, is_pipetted
from .models import DEFAULT_MODEL, MODELS, default_pool_size, make_model, model_spec
from .objective import Objective, ObjectiveError, ObjectiveModel, clean, input_names
from .pipetting import assign_wells, pipetting_plan
from .space import RecipeSpace, clean_category
from .variables import VariableError, check_variables, from_dict, paired_variable

FORMAT = 2                          # 2: measurements and an objective (format 1: one measured value) can be read
FIRST_GUIDED_EXPLOITATION = 0.5     # the schedule tuned on the replay data (docs/REPLAY.md, amendment 4):
LATER_EXPLOITATION = 1.0            # half exploration in the first model-guided round, none afterwards
MIN_FEASIBLE = 0.01                 # below this share of random recipes fitting the sample, a round is refused
CELL_LIMIT = 30000                  # Excel cells hold 32,767 characters
UNCHANGED = object()


class CampaignError(ValueError):
    """A problem with the campaign's data or settings that the user can fix."""


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def environment():
    """Versions of what produced a round, for the workbook's metadata."""
    import importlib.metadata as metadata

    import metis
    packages = {}
    for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'openpyxl', 'torch', 'tabpfn', 'streamlit'):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {'metis': metis.__version__, 'python': platform.python_version(), 'platform': platform.platform(),
            'packages': packages}


def _jsonable(value):
    """Plain Python for JSON: numpy scalars and arrays unwrapped, NaN and inf as None."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value if value is None or isinstance(value, str) else str(value)


def as_number(value):
    """A cell as a float: None for an empty cell, ValueError for anything that is not a finite number.
    A decimal comma ("1,5") is accepted."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if math.isnan(number):
            return None
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.count(',') == 1 and '.' not in text:
            text = text.replace(',', '.')
        number = float(text)
    if not math.isfinite(number):
        raise ValueError(value)
    return number


def _numbers(values, what, where):
    """Floats for a column; NaN where a cell is empty. ``where[i]`` names row ``i`` in messages."""
    out = np.full(len(values), np.nan)
    for i, value in enumerate(values):
        try:
            number = as_number(value)
        except (TypeError, ValueError):
            raise CampaignError('{}: "{}" in the {} column is not a number.'.format(where[i], value, what)) from None
        if number is not None:
            out[i] = number
    return out


def _whole(values, what, where):
    """Whole numbers for a bookkeeping column ("Round 3" is read as 3)."""
    out = []
    for i, value in enumerate(values):
        text = str(value).strip() if value is not None else ''
        if isinstance(value, str) and text.lower().startswith('round'):
            text = text[5:].strip()
        try:
            number = float(text)
        except ValueError:
            number = math.nan
        if not (math.isfinite(number) and number == int(number) and number >= 0):
            raise CampaignError('{}: the {} column needs a whole number, not "{}".'.format(
                where[i], what, '' if value is None else value))
        out.append(int(number))
    return np.array(out, dtype=np.int64)


def _check_details(results, sds, counts, where, measurement=None):
    """Check the standard deviation and number of replicates of every row with a result: a whole
    number of replicates from 1 to 1,000, a standard deviation of 0 or more, and the two together
    for a mean of two or more measurements (NaN = an empty cell). ``measurement`` names the
    value in messages when a campaign measures several."""
    of = ' of {}'.format(measurement) if measurement else ''
    for i in np.flatnonzero(~np.isnan(results)):
        n, s = counts[i], sds[i]
        if not np.isnan(n) and not (1 <= n <= reps.MAX_PER_ROW and n == int(n)):
            raise CampaignError('{}: the number of replicates must be a whole number from 1 to {:,}, not {:g}.'.format(
                where[i], reps.MAX_PER_ROW, n))
        if not np.isnan(s) and s < 0:
            raise CampaignError('{}: a standard deviation{} cannot be negative.'.format(where[i], of))
        if not np.isnan(n) and n >= 2 and np.isnan(s):
            raise CampaignError('{}: {:g} replicates but no standard deviation{}. Enter it (0 if they were all the '
                                'same), or give each replicate a row of its own.'.format(where[i], n, of))
        if (np.isnan(n) or n < 2) and s > 0:
            raise CampaignError('{}: a standard deviation{} needs the number of replicates it comes from (at least '
                                '2).'.format(where[i], of))


def _names(values, what):
    """Distinct, tidy names (measurements): a list, or one name."""
    values = [values] if isinstance(values, str) else list(values or [])
    names = [clean(v) for v in values]
    if not names or not all(names):
        raise CampaignError('Name every {}.'.format(what))
    duplicated = sorted({n for n in names if [m.lower() for m in names].count(n.lower()) > 1})
    if duplicated:
        raise CampaignError('Two {}s are called "{}".'.format(what, duplicated[0]))
    return names


@dataclass
class Fitted:
    """A model fitted to the campaign's measurements, with the space that encodes recipes for it."""
    model: object
    space: RecipeSpace
    X: np.ndarray
    y: np.ndarray


@dataclass
class _Scored:
    """Everything a model-guided proposal was chosen from; kept for hill-climbing and re-prediction."""
    fitted: Fitted
    acquisition: UCB
    pool: np.ndarray
    prediction: Prediction
    exclude: set
    best_y: float
    radius: float
    fantasy: bool

    def pick(self, pool, prediction, k):
        """Batch of ``k`` rows of ``pool`` with the round's acquisition and batch rule (no refit)."""
        space = self.fitted.space
        chosen = suggest(self.fitted.model, self.fitted.X, self.fitted.y, space.features(pool), k,
                         acquisition=self.acquisition, selector=make_selector(self.radius, self.fantasy),
                         embedding=space.embedding(pool), fit=False, prediction=prediction)
        return chosen.indices


@dataclass
class Proposal:
    """The recipes proposed for a round.

    ``recipes``: one row per recipe, a column per variable. ``prediction`` (model-guided
    rounds): the model's ``mean``, ``std`` and 80% interval (``low``, ``high``) for each.
    """
    campaign: object
    round: int
    guided: bool
    recipes: pd.DataFrame
    prediction: pd.DataFrame = None
    settings: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    before: object = None           # hill-climbing: the proposal it started from
    moves: pd.DataFrame = None      # hill-climbing: the batch recipes found by a climb, and where it began
    _scored: _Scored = None

    @property
    def fitted(self):
        """The fitted model behind a model-guided proposal (None for a Latin hypercube)."""
        return self._scored.fitted if self._scored is not None else None

    @property
    def table(self):
        """Recipes with their data point number and, when model-guided, the prediction columns."""
        return self.campaign.batch_table(self.recipes, self.prediction)

    def predict(self, recipes):
        """The model's prediction for any recipes (for example the batch after an edit by hand)."""
        if self._scored is None:
            raise CampaignError('This round was not chosen by a model, so it has no predictions.')
        return self.campaign.predict(recipes, self._scored.fitted)

    def climb(self, n_starts=None, max_steps=20):
        """The same round with hill-climbing: the best-scoring candidates move step by step to
        better-scoring neighbours, the end points join the candidates, and the batch is
        chosen again. ``before`` on the result is this proposal, to compare or go back.
        Reports its moves, the fantasy picks and the prediction through ``metis.progress``."""
        if self._scored is None:
            raise CampaignError('Hill-climbing needs a model-guided round.')
        scored, space = self._scored, self._scored.fitted.space
        n = int(self.settings['n_samples'])
        n_starts, max_steps = int(n_starts or n), int(max_steps)
        climbing, choosing, predicting = progress.shares(_climb_costs(space, scored.pool, len(scored.fitted.y), n,
                                                                      n_starts, max_steps, scored.fantasy))
        with progress.part(*climbing, 'Hill-climbing from the {} best candidates'.format(min(n_starts,
                                                                                            len(scored.pool)))):
            climbed = hillclimb.climb(space, scored.fitted.model, scored.acquisition, scored.pool, scored.prediction,
                                      scored.exclude, best_y=scored.best_y, n_starts=n_starts, max_steps=max_steps)
        pool, prediction = scored.pool, scored.prediction
        if len(climbed.new):
            pool = np.vstack([pool, climbed.new])
            prediction = Prediction(np.concatenate([prediction.mean, climbed.new_prediction.mean]),
                                    np.concatenate([prediction.std, climbed.new_prediction.std]))
        with progress.part(*choosing, 'Fantasy batch, chosen again with the climbed recipes' if scored.fantasy else
                           'Choosing the batch again'):
            chosen = scored.pick(pool, prediction, n)
        recipes = space.decode(pool[chosen])
        starts = dict(zip(reversed(space.keys(climbed.ends)), reversed(range(len(climbed.ends)))))   # first climb wins
        found = []
        for point, (index, key) in enumerate(zip(chosen, space.keys(pool[chosen])), start=1):
            if index >= len(scored.pool):
                start = starts[key]
                found.append({col.POINT: point, 'Moves': int(climbed.steps[start]),
                              **{'start ' + name: value for name, value in
                                 space.decode(climbed.starts[[start]]).iloc[0].items()}})
        settings = {**self.settings, 'hill_climb': True, 'climb_starts': n_starts, 'climb_max_moves': max_steps,
                    'climb_moves': [int(s) for s in climbed.steps], 'climb_new_recipes': int(len(climbed.new)),
                    'climbed_in_batch': len(found)}
        with progress.part(*predicting, 'Predicting the {} chosen recipes'.format(len(recipes))):
            prediction = self.campaign.predict(recipes, scored.fitted)
        return Proposal(self.campaign, self.round, True, recipes, prediction, settings, list(self.warnings),
                        before=self, moves=pd.DataFrame(found), _scored=scored)


def _climb_costs(space, pool, n_train, n, n_starts, max_steps, fantasy):
    """Rough work of hill-climbing's three parts, for the progress bar: the climbs (at most
    ``max_steps`` model calls on the climbers' neighbours), choosing the batch again (a fantasy
    batch scores every candidate once per further recipe) and predicting the batch. A model call
    costs about as much as the rows it reads, the training rows included (TabPFN)."""
    neighbours = len(space.neighbors(pool[0])) if len(pool) else 0
    climbing = max_steps * (n_train + min(n_starts, len(pool)) * neighbours)
    choosing = (n - 1) * (n_train + len(pool) + n_starts) if fantasy else 0
    return [climbing, choosing, n_train + n]


class Campaign:
    """A campaign: variables, what is measured and maximised, optional liquid handling, model,
    and one data table.

            ``measurements``: the values measured in every sample (by default one, ``target``).
            ``objective``: the formula that is maximised (``metis.campaign.objective``; by default
            the one measurement itself), labelled ``objective_name``; ``target`` is that label.
            A categorical variable with ``paired=True`` makes every recipe once with each of its
            categories; the objective's inputs are then each measurement at each category.
            ``data`` has one row per sample, or per mean of replicates, and the columns
            ``columns`` lists: bookkeeping (Sample ID, Round, Data point, Replicate, Plate, Well),
            one per variable, ``extra`` (removed variables, notes), the prediction columns, each
            measurement with its standard deviation, and the Number of replicates.
            ``history`` holds one JSON-ready record per generated round (settings, versions,
            PCA map). Typical cycle: ``propose`` -> ``add_round`` -> ``save`` -> fill in results
            -> ``load`` -> ``propose`` ... ``add_data`` adds measurements that already exist.

            ``model``: a key of ``MODELS`` ('tabpfn35'); ``model_options`` override its defaults.
            ``seed`` makes every round reproducible (each round draws from ``[seed, round]``).
    """
    def __init__(self, variables, target='Result', liquid_handling=None, model=DEFAULT_MODEL, seed=0,
                 name='campaign', model_options=None, measurements=None, objective=None, objective_name=None):
        self.name = ' '.join(str(name or '').split()) or 'campaign'
        self.model = model_spec(model).key
        self.model_options = dict(model_options or {})
        self.seed = int(seed)
        self.liquid = liquid_handling
        self.measurements = _names(measurements if measurements is not None else [target], 'measured value')
        self._set_design(variables, objective, objective_name)
        self.extra = []                 # other columns kept in the data (removed variables, notes)
        self.history = []               # one record per generated round
        self.created = _now()
        self.data = self._table({})

    def _set_design(self, variables, formula, objective_name):
        """Check the variables and build the objective from the inputs they give: sets
        ``variables``, ``objective`` and ``inputs`` (``{input: (measurement, category position)}``)."""
        variables = list(variables)
        paired = paired_variable(variables)
        inputs = input_names(self.measurements, paired.categories if paired is not None else None)
        if formula is None or not clean(formula):
            if len(inputs) != 1:
                raise CampaignError('Choose the objective: a formula of {}.'.format(
                    ', '.join('[{}]'.format(i) for i in inputs)))
            formula = '[{}]'.format(next(iter(inputs)))
        simple = len(self.measurements) == 1 and paired is None
        try:
            objective = Objective(formula, list(inputs), objective_name if clean(objective_name) or simple
                                  else 'Objective')
        except ObjectiveError as error:
            raise CampaignError(str(error)) from None
        names = list(self.measurements) + ([col.sd(m, self.measurements) for m in self.measurements]
                                           if len(self.measurements) > 1 else [])
        if not (objective.is_identity and paired is None and len(self.measurements) == 1):
            names += [n for i in inputs for n in (i, '{} SD'.format(i), '{} n'.format(i))]
            if objective.name.lower() in {n.lower() for n in names} | {col.predicted(m).lower() for m in names}:
                raise CampaignError('Give the objective a name of its own, not "{}" (a measured value or an input).'
                                    .format(objective.name))
        self.variables = check_variables(variables, list(dict.fromkeys([objective.name] + names)),
                                         model_spec(self.model).max_variables)
        self.objective, self.inputs = objective, inputs

    # ------------------------------------------------------------------ the data table
    @property
    def names(self):
        """Variable names, in order."""
        return [v.name for v in self.variables]

    @property
    def target(self):
        """The name of what is maximised (the objective's label)."""
        return self.objective.name

    @property
    def paired(self):
        """The paired variable (every recipe is made with each of its categories), or None."""
        return paired_variable(self.variables)

    @property
    def simple(self):
        """True for one measured value maximised as it is: the model then learns it directly."""
        return self.objective.is_identity and self.paired is None and len(self.measurements) == 1

    @property
    def objective_measurements(self):
        """The measurements the objective uses, in order."""
        return list(dict.fromkeys(self.inputs[name][0] for name in self.objective.references))

    def sd_column(self, measurement):
        """The standard deviation column of a measurement."""
        return col.sd(measurement, self.measurements)

    @property
    def result_columns(self):
        """Each measurement and its standard deviation, then the Number of replicates."""
        return col.result_columns(self.measurements)

    @property
    def prediction_names(self):
        """The prediction columns of ``data``: the objective's prediction and 80% interval and,
        unless the campaign is simple, each measurement the objective uses, predicted for the
        row's category."""
        names = col.prediction_columns(self.target)
        if not self.simple:
            names += [c for c in (col.predicted(m) for m in self.objective_measurements) if c not in names]
        return names

    @property
    def columns(self):
        """Every column of ``data``, in order."""
        return list(col.BOOKKEEPING) + self.names + self.extra + self.prediction_names + self.result_columns

    def _table(self, values, n=0):
        """A data table with every column, typed; columns missing from ``values`` are empty."""
        numeric = {v.name for v in self.variables if v.numeric} | set(self.prediction_names) | \
            set(self.result_columns)
        whole = {col.ID, col.ROUND, col.POINT, col.REPLICATE}
        table = {}
        for name in self.columns:
            if name in values:
                column = np.asarray(values[name], dtype=np.int64 if name in whole else float if name in numeric
                                    else object)
            elif name in whole:
                column = np.zeros(n, dtype=np.int64)
            else:
                column = np.full(n, np.nan) if name in numeric else np.full(n, None, dtype=object)
            table[name] = column
        return pd.DataFrame(table)

    def _append(self, block):
        self.data = block if not len(self.data) else pd.concat([self.data, block], ignore_index=True)

    def _rename(self, frame):
        """Columns under their variable names: ``Mg (mM)`` and `` Mg `` both become ``Mg``."""
        frame = pd.DataFrame(frame).copy()
        frame.columns = [str(c).strip() for c in frame.columns]
        labels = {v.label: v.name for v in self.variables}
        frame = frame.rename(columns={c: labels[c] for c in frame.columns if c in labels and labels[c] not in frame})
        return frame

    def _clean(self, frame, where=None, fill=None):
        """The variables' columns of ``frame``, checked: numbers for numeric variables, tidy
        text for categories. ``fill`` gives a value for variables the frame has no column for."""
        where = where or ['Row {}'.format(i + 1) for i in range(len(frame))]
        fill, out = fill or {}, {}
        for v in self.variables:
            if v.name in frame.columns:
                values = list(frame[v.name])
            elif v.name in fill:
                values = [fill[v.name]] * len(frame)
            else:
                raise CampaignError('The data has no column for {}.'.format(v.name))
            if v.numeric:
                numbers = _numbers(values, v.name, where)
                if np.isnan(numbers).any():
                    raise CampaignError('{}: {} has no value.'.format(where[int(np.flatnonzero(np.isnan(numbers))[0])],
                                                                      v.name))
                out[v.name] = numbers
            else:
                names = [clean_category(x) for x in values]
                if '' in names:
                    raise CampaignError('{}: {} has no value.'.format(where[names.index('')], v.name))
                out[v.name] = np.array(names, dtype=object)
        return pd.DataFrame(out, columns=self.names)

    def _recipes(self, frame):
        """Recipes from a table (a proposal, an edited table): the variables' columns, checked;
        the paired variable may be missing (every category is made anyway)."""
        paired = self.paired
        fill = {paired.name: paired.categories[0]} if paired is not None else None
        return self._clean(self._rename(frame).reset_index(drop=True), fill=fill)

    def _recipe_codes(self, recipes, paired=True):
        """A number per distinct recipe, in order of first appearance. ``paired=False`` leaves the
        paired variable out, so a recipe's samples with each category get the same number."""
        skip = None if paired or self.paired is None else self.paired.name
        keys = [tuple(np.float32(x) if v.numeric else x for v, x in zip(self.variables, row) if v.name != skip)
                for row in recipes.itertuples(index=False)]
        return pd.factorize(pd.Series(keys, dtype=object))[0]

    def _next_id(self):
        return int(self.data[col.ID].max()) + 1 if len(self.data) else 1

    @property
    def next_sample_id(self):
        """The Sample ID the first recipe of the next round will get; the others follow in order."""
        return self._next_id()

    # ------------------------------------------------------------------ views of the data
    @property
    def rounds(self):
        """Round numbers present in the data (0 = day 0 data)."""
        return sorted(int(r) for r in self.data[col.ROUND].unique())

    @property
    def next_round(self):
        """Number the next generated round gets (day 0 data does not count)."""
        return max([r for r in self.rounds if r > 0], default=0) + 1

    @property
    def measured(self):
        """Rows with a result (a value of at least one measurement)."""
        return self.data[self.data[self.measurements].notna().any(axis=1)]

    @property
    def n_measured(self):
        """How many samples the results stand for: one per row, or a summary row's replicates."""
        return int(reps.counts(self.measured[col.N]).sum())

    @property
    def n_recipes(self):
        """How many recipes the data holds: one per Sample ID or, with a paired variable (whose
        categories have Sample IDs of their own), one per round and data point."""
        if self.paired is None:
            return int(self.data[col.ID].nunique())
        return int(len(np.unique(self._recipe_ids(self.data))))

    @property
    def pending(self):
        """Rows still waiting for a result."""
        return self.data[self.data[self.measurements].isna().all(axis=1)]

    def _recipe_ids(self, frame):
        """A number per recipe (round and data point) for the rows of ``frame``."""
        return frame[col.ROUND].to_numpy(dtype=np.int64) * 1_000_000 + frame[col.POINT].to_numpy(dtype=np.int64)

    def samples(self):
        """One row per recipe: its Sample ID (the first one, with a paired variable), round, data
        point, variables (a paired variable at its first category) and prediction, and the
        objective (``self.target``).

        For a simple campaign the objective is the mean of the recipe's results, with their
        standard deviation (``Standard deviation``; from two measurements) and number
        (``Number of replicates``; 0 before the first). Otherwise every input (a measurement,
        at a category of the paired variable) has its mean, ``<input> SD`` and ``<input> n``,
        and the objective is computed from the inputs' means (NaN where it is undefined).
        Replicates in rows of their own and summary rows are pooled (``metis.campaign.replicates``)."""
        keep = [col.ID, col.ROUND, col.POINT] + self.names + col.prediction_columns(self.target)
        if self.simple:
            if not len(self.data):
                return pd.DataFrame(columns=keep + [self.target, col.SD, col.N])
            first = self.data.drop_duplicates(col.ID).set_index(col.ID)
            rows = self.measured
            stats = reps.summarise(rows[col.ID].to_numpy(), rows[self.target], rows[col.SD], rows[col.N])
            out = first[keep[1:]].copy()
            out[self.target] = stats['mean'].reindex(out.index)
            out[col.SD] = stats['sd'].reindex(out.index)
            out[col.N] = stats['n'].reindex(out.index).fillna(0).astype(np.int64)
            return out.reset_index()
        details = [c for i in self.inputs for c in (i, '{} SD'.format(i), '{} n'.format(i))]
        if not len(self.data):
            return pd.DataFrame(columns=keep + [self.target] + details)
        data = self.data
        groups = self._recipe_ids(data)
        first = data.loc[~pd.Series(groups).duplicated().to_numpy()]
        out = first[keep].copy()
        out.index = self._recipe_ids(first)
        paired = self.paired
        if paired is not None:
            out[paired.name] = paired.categories[0]
        rows = self.measured
        for name, (m, position) in self.inputs.items():
            mine = rows[rows[m].notna()]
            if position is not None:
                mine = mine[mine[paired.name] == paired.categories[position]]
            stats = reps.summarise(self._recipe_ids(mine), mine[m], mine[self.sd_column(m)], mine[col.N])
            out[name] = stats['mean'].reindex(out.index)
            out['{} SD'.format(name)] = stats['sd'].reindex(out.index)
            out['{} n'.format(name)] = stats['n'].reindex(out.index).fillna(0).astype(np.int64)
        value = self.objective.evaluate({name: out[name].to_numpy(dtype=float) for name in self.objective.references})
        out.insert(len(keep), self.target, np.where(np.isfinite(value), value, np.nan))
        return out[keep + [self.target] + details].reset_index(drop=True)

    def best(self):
        """The best measured recipe so far (a row of ``samples()``), or None."""
        samples = self.samples().dropna(subset=[self.target])
        return None if samples.empty else samples.loc[samples[self.target].idxmax()]

    def progress(self):
        """Per round: recipes measured, best, median and best so far (``analysis.progress``)."""
        samples = self.samples().dropna(subset=[self.target])
        return analysis.progress(samples, col.ROUND, self.target)

    def fingerprint(self):
        """A short hash of the design, the model settings and the data: equal campaigns give equal
        fingerprints, so results computed for one can be reused for the other."""
        import hashlib
        import json
        state = {key: value for key, value in self._state().items() if key not in ('saved', 'created', 'history')}
        digest = hashlib.sha1(json.dumps(state, sort_keys=True).encode())
        digest.update(self.data.to_csv(index=False, float_format='%.12g').encode())
        return digest.hexdigest()[:16]

    def copy(self):
        """An independent copy (data, history and variable list copied; variables are immutable)."""
        other = copy.copy(self)
        other.data = self.data.copy()
        other.history = copy.deepcopy(self.history)
        other.extra = list(self.extra)
        other.variables = list(self.variables)
        other.model_options = dict(self.model_options)
        return other

    # ------------------------------------------------------------------ adding data
    def _detail_column(self, frame, name, what, optional=()):
        """The column of ``frame`` called ``name`` for a standard deviation or the number of
        replicates (``what``), or None. Names in ``optional`` (the standard ones) may be absent;
        another name must exist."""
        if name is None:
            return None
        name = str(name).strip()                    # as ``_rename`` leaves the table's headers
        if name not in frame.columns:
            if name in optional:
                return None
            raise CampaignError('The data has no "{}" column for the {}.'.format(name, what))
        if name in self.measurements:
            raise CampaignError('"{}" holds a measured value, so it cannot also be the {}.'.format(name, what))
        if name in self.names:
            raise CampaignError('"{}" is a variable, so it cannot also be the {}.'.format(name, what))
        return name

    def _sd_choice(self, sd):
        """``{measurement: column or None}`` from ``add_data``'s ``sd``."""
        if sd is None:
            return {m: None for m in self.measurements}
        if isinstance(sd, dict):
            return {m: sd.get(m) for m in self.measurements}
        if sd == col.SD:
            return {m: self.sd_column(m) for m in self.measurements}
        if len(self.measurements) > 1:
            raise CampaignError('Give the standard deviation column of each measured value: sd={measurement: column}.')
        return {self.measurements[0]: sd}

    def add_data(self, frame, round_number=0, fill=None, sd=col.SD, replicates=col.N):
        """Add measurements: a table with a column per variable (named ``name`` or
        ``name (unit)``) and a column per measured value (at least one of them; a value
        missing in a row stays empty). Replicates of a recipe are separate rows, or one row
        with their mean, their standard deviation in the ``sd`` column (with several measured
        values ``{measurement: column}``) and their number in the ``replicates`` column. By
        default the columns are called "Standard deviation" (one measured value) or
        "<measurement> SD", and "Number of replicates", when the table has them; None for none.
        Rows without any result are skipped. Returns the number of rows added.

        ``round_number=0`` marks data that existed before the campaign (day 0). ``fill`` gives a
        value for variables the table has no column for. A recipe's rows with each category of
        a paired variable share its data point; each category has its own Sample ID.
        """
        frame = self._rename(frame).reset_index(drop=True)
        present = [m for m in self.measurements if m in frame.columns]
        if not present:
            raise CampaignError('The data has no {} column.'.format(
                ' or '.join('"{}"'.format(m) for m in self.measurements)))
        standard = {self.sd_column(m) for m in self.measurements} | {col.SD}
        chosen = self._sd_choice(sd)
        sd_columns = {m: self._detail_column(frame, chosen[m], 'standard deviation of {}'.format(m), standard)
                      if m in present else None for m in self.measurements}
        count = self._detail_column(frame, replicates, 'number of replicates', {col.N})
        used = [c for c in list(sd_columns.values()) + [count] if c is not None]
        if len(used) != len(set(used)):
            raise CampaignError('The standard deviations and the number of replicates need columns of their own.')
        where = ['Line {}'.format(i + 2) for i in range(len(frame))]      # line 1 is the header
        empty = np.full(len(frame), np.nan)
        counts = _numbers(list(frame[count]), count, where) if count else empty
        results, sds = {}, {}
        for m in self.measurements:
            results[m] = _numbers(list(frame[m]), m, where) if m in present else empty
            sds[m] = _numbers(list(frame[sd_columns[m]]), sd_columns[m], where) if sd_columns[m] else empty
            _check_details(results[m], sds[m], counts, where, m if len(self.measurements) > 1 else None)
        keep = np.flatnonzero(np.column_stack([~np.isnan(results[m]) for m in self.measurements]).any(axis=1))
        if not len(keep):
            raise CampaignError('No row of the data has a value in the {} column.'.format(
                ' or '.join('"{}"'.format(m) for m in present)))
        recipes = self._clean(frame.iloc[keep], [where[i] for i in keep], fill)
        codes, points = self._recipe_codes(recipes), self._recipe_codes(recipes, paired=False)
        earlier = self.data.loc[self.data[col.ROUND] == int(round_number), col.POINT]
        offset = int(earlier.max()) if len(earlier) else 0
        values = {name: recipes[name].to_numpy() for name in self.names}
        values.update({col.ID: self._next_id() + codes, col.ROUND: np.full(len(keep), int(round_number)),
                       col.POINT: offset + points + 1,
                       col.REPLICATE: pd.Series(codes).groupby(codes).cumcount().to_numpy() + 1, col.N: counts[keep]})
        for m in self.measurements:
            values[m], values[self.sd_column(m)] = results[m][keep], sds[m][keep]
        for name in self.extra:
            if name in frame.columns:
                values[name] = frame[name].to_numpy()[keep]
        self._append(self._table(values, len(keep)))
        return len(keep)

    def _table_prediction(self, table):
        """The prediction in a table of ``batch_table``'s layout, as ``Campaign.predict`` gives it
        (``mean``, ``low``, ``high`` and each input), or None without the prediction columns."""
        names = dict(zip(col.prediction_columns(self.target), ('mean', 'low', 'high')))
        if not set(names) <= set(table.columns):
            return None
        prediction = table[list(names)].rename(columns=names)
        for name in self.inputs if not self.simple else []:
            if col.predicted(name) in table.columns:
                prediction[name] = table[col.predicted(name)].to_numpy()
        return prediction.reset_index(drop=True)

    def add_round(self, batch, replicates=1, settings=None):
        """Register a round's recipes; their results come later. ``batch`` is a ``Proposal``
        or a table of recipes (optionally with ``batch_table``'s prediction columns). Each recipe
        gets ``replicates`` rows under a new ``Sample ID``; with a paired variable it is made with
        every category, each category under a Sample ID of its own, and all its rows share the
        recipe's data point. Returns the round's number.
        """
        if isinstance(batch, Proposal):
            recipes, prediction = batch.recipes, batch.prediction
            settings = batch.settings if settings is None else settings
        else:
            recipes = self._rename(batch)
            prediction = self._table_prediction(recipes)
        replicates, n = int(replicates), len(recipes)
        if n < 1 or replicates < 1:
            raise CampaignError('A round needs at least one recipe and one replicate.')
        where = ['Data point {}'.format(i + 1) for i in range(n)]
        paired = self.paired
        fill = {paired.name: paired.categories[0]} if paired is not None else None
        recipes = self._clean(recipes.reset_index(drop=True), where, fill)
        for v in self.variables if self.liquid is not None else []:
            start = self.liquid.initial(v) if v.numeric else 0.0
            if start <= 0:
                continue
            values = recipes[v.name].to_numpy(dtype=float)
            below = np.flatnonzero(values < start - 1e-9 * max(1.0, start))
            if len(below):
                raise CampaignError('{}: {} is {:g}, below the {:g} already in each sample from the {:g} µL the '
                                    'dispenser does not add.'.format(where[int(below[0])], v.name, values[below[0]],
                                                                     start, self.liquid.reserved_ul))
        categories = list(paired.categories) if paired is not None else [None]
        k = len(categories)
        recipe = np.repeat(np.arange(n), k * replicates)              # recipe, then category, then replicate
        category = np.tile(np.repeat(np.arange(k), replicates), n)
        values = {name: recipes[name].to_numpy()[recipe] for name in self.names}
        if paired is not None:
            values[paired.name] = np.array(categories, dtype=object)[category]
        space = self.space()
        over = np.flatnonzero(~space.feasible(space.encode(pd.DataFrame(values, columns=self.names))))
        if len(over):
            raise CampaignError('{} needs more than {}.'.format(where[int(recipe[over[0]])], self.liquid.limit))
        round_number = self.next_round
        values.update({col.ID: self._next_id() + recipe * k + category, col.ROUND: np.full(len(recipe), round_number),
                       col.POINT: recipe + 1, col.REPLICATE: np.tile(np.arange(1, replicates + 1), n * k)})
        if self.liquid is not None:
            wells = assign_wells(len(recipe))
            values[col.PLATE] = [plate for plate, _ in wells]
            values[col.WELL] = [well for _, well in wells]
        if prediction is not None:
            prediction = prediction.reset_index(drop=True)
            for name, key in zip(col.prediction_columns(self.target), ('mean', 'low', 'high')):
                values[name] = _numbers(list(prediction[key]), name, where)[recipe]
            for m in self.objective_measurements if not self.simple else []:
                column = col.predicted(m)
                if column in values:
                    continue
                per_row = np.full(len(recipe), np.nan)
                for name, (measurement, position) in self.inputs.items():
                    if measurement == m and name in prediction.columns:
                        rows = category == position if position is not None else np.ones(len(recipe), dtype=bool)
                        per_row[rows] = _numbers(list(prediction[name]), column, where)[recipe[rows]]
                values[column] = per_row
        self._append(self._table(values, len(recipe)))
        self.history.append(_jsonable({
            'round': round_number, 'created': _now(), 'n_samples': n, 'replicates': replicates,
            'settings': settings or {'method': 'entered by hand'},
            'variables': [v.to_dict() for v in self.variables],
            'measurements': self.measurements, 'objective': self.objective.to_dict(),
            'liquid_handling': self.liquid.to_dict() if self.liquid is not None else None,
            'model': self.model, 'model_options': self.model_options, 'seed': self.seed,
            'environment': environment(), 'pca': self.pca().to_dict()}))
        return round_number

    def redesign(self, variables, liquid_handling=UNCHANGED, fill=None, measurements=UNCHANGED, objective=UNCHANGED,
                 objective_name=UNCHANGED):
        """The same campaign with other variables, liquid handling, measured values or objective
        for the coming rounds.

        Ranges and steps can change freely: measured recipes keep their values. A variable
        that is new, or that was dropped for some rounds and comes back, needs its value in
        the rows that have none (``fill``: for example 0 if it was absent). A variable that
        is dropped stays in the data table but the model no longer sees it; to keep a
        component fixed instead, make it discrete with one step. A measured value that is new
        is empty in the rows so far; one that is dropped stays in the table as notes.
        """
        fill = fill or {}
        other = self.copy()
        if liquid_handling is not UNCHANGED:
            other.liquid = liquid_handling
        if measurements is not UNCHANGED:
            other.measurements = _names(measurements, 'measured value')
        formula = self.objective.text if objective is UNCHANGED else objective
        label = self.objective.name if objective_name is UNCHANGED else objective_name
        if objective is not UNCHANGED and objective_name is UNCHANGED and self.objective.is_identity and \
                self.objective.name == self.objective.references[0]:
            label = None                            # the default name of the old objective is not kept
        other._set_design(variables, formula, label)
        kept = set(other.names) | set(other.result_columns)
        dropped = [c for c in self.result_columns + self.prediction_names
                   if c not in kept and c not in other.prediction_names]
        other.extra = [n for n in self.names if n not in kept] + [n for n in self.extra if n not in kept] + dropped
        if len(self.data):
            data = self.data.copy()
            for v in other.variables:
                known = data[v.name].astype(object) if v.name in data.columns else \
                    pd.Series([None] * len(data), index=data.index, dtype=object)
                missing = known.isna() | known.astype(str).str.strip().eq('')
                if not missing.any():
                    continue
                value = fill.get(v.name)
                if value is None or str(value).strip() == '':
                    raise CampaignError(
                        '{} is new: enter the value it had in the rounds already measured.'.format(v.name)
                        if missing.all() else
                        '{} has no value in {} of the {} rows so far: enter the value it had there.'.format(
                            v.name, int(missing.sum()), len(data)))
                known[missing] = value
                data[v.name] = known
            where = ['Sample {}'.format(i) for i in data[col.ID]]
            cleaned = other._clean(data, where)
            for name in other.names:
                data[name] = cleaned[name].to_numpy()
            other.data = data.reindex(columns=other.columns)
        else:
            other.data = other._table({})
        return other

    # ------------------------------------------------------------------ the design
    def space(self):
        """The recipe space of the current variables; categories that only occur in the data are encoded too."""
        extra = {}
        if len(self.data):
            for v in self.variables:
                if v.kind == 'categorical':
                    seen = [c for c in dict.fromkeys(self.data[v.name]) if c not in v.categories]
                    if seen:
                        extra[v.name] = seen
        return RecipeSpace(self.variables, self.liquid, extra)

    def check(self):
        """Problems with the design: ``Issue('error', ...)`` blocks a round, warnings do not."""
        if self.liquid is None:
            return []
        issues = list(self.liquid.check(self.variables))
        if not any(i.blocking for i in issues):
            share = self.space().feasible_fraction()
            if share < MIN_FEASIBLE:
                issues.append(Issue('error', 'Fewer than 1 in 100 random recipes fit in {}, so a round cannot be '
                                    'drawn. Lower the maximums{} use more concentrated stocks.'.format(
                                        self.liquid.limit, ' or' if self.liquid.pipettable_volume_ul is None else
                                        ', make more of each sample pipettable or')))
        return issues

    def snap(self, recipes):
        """Recipes moved to the nearest allowed values: inside each range, on a step, a whole number of droplets."""
        space = self.space()
        return space.decode(space.snap(space.encode(self._recipes(recipes))))

    def volume_ul(self, recipes):
        """Volume each recipe's components take, without the diluent (liquid handling only)."""
        if self.liquid is None:
            raise CampaignError('Volumes need liquid handling.')
        space = self.space()
        return self.liquid.volume_ul(space.droplets(space.encode(self._recipes(recipes))))

    # ------------------------------------------------------------------ the model
    def _paired_columns(self, space):
        """The model-input columns of the paired variable (its one-hot), or None."""
        paired = self.paired
        return None if paired is None else dict(space.feature_groups)[paired.name]

    def _recipe_rows(self, space, frame):
        """``frame``'s recipes, encoded, with a paired variable at its first category (so a recipe
        made with every category counts once)."""
        R = space.encode(frame[self.names])
        if self.paired is not None:
            R[:, self.names.index(self.paired.name)] = 0.0          # the first category's position
        return R

    def can_guide(self):
        """True when the model has enough to learn from: two measured results (of every
        measurement the objective uses)."""
        measured = self.measured
        if self.simple:
            return len(measured) >= 2
        return all(int(measured[m].notna().sum()) >= 2 for m in self.objective_measurements)

    def fit(self):
        """Fit the campaign's model to every measurement so far. One measured value maximised as
        it is is learnt directly. Otherwise one model per measurement the objective uses learns
        that measurement (a paired variable among its inputs), and they are combined into a model
        of the objective (``objective.ObjectiveModel``); ``Fitted.X`` and ``.y`` are then the
        recipes whose objective is known, and its values."""
        measured = self.measured
        space = self.space()
        if self.simple:
            if len(measured) < 2:
                raise CampaignError('The model needs at least two measured results.')
            rows, y = reps.expand(measured[self.target], measured[col.SD], measured[col.N])    # a mean of n: n values
            X = space.features(space.encode(measured[self.names]))[rows]
            model = make_model(self.model, seed=self.seed, **self.model_options)
            model.fit(X, y)
            return Fitted(model, space, X, y)
        if not self.can_guide():
            short = next(m for m in self.objective_measurements if int(measured[m].notna().sum()) < 2)
            raise CampaignError('The model needs at least two measured values of {}.'.format(short))
        features = space.features(space.encode(measured[self.names]))
        training = {}
        for m in self.objective_measurements:
            present = measured[m].notna().to_numpy()
            part = measured[present]
            rows, y = reps.expand(part[m], part[self.sd_column(m)], part[col.N])
            training[m] = (features[present][rows], y)
        samples = self.samples()
        known = samples[self.target].notna().to_numpy()
        X = space.features(space.encode(samples.loc[known, self.names])) if known.any() else \
            np.empty((0, features.shape[1]))
        y = samples.loc[known, self.target].to_numpy(dtype=float)
        model = ObjectiveModel(self.objective, self.inputs,
                               lambda: make_model(self.model, seed=self.seed, **self.model_options),
                               self._paired_columns(space))
        model.fit_measurements(training, base_rows=len(X))
        return Fitted(model, space, X, y)

    @staticmethod
    def training_rows(fitted):
        """How many values the model learnt from (every measurement's, for an objective model)."""
        if isinstance(fitted.model, ObjectiveModel):
            return int(sum(len(y) for _, y in fitted.model.training.values()))
        return int(len(fitted.y))

    def predict(self, recipes, fitted=None):
        """``mean``, ``std`` and the 80% interval (``low``, ``high``) of the objective the model
        expects for each recipe; unless the campaign is simple, also a column per input with its
        predicted mean. NaN where the objective is undefined."""
        fitted = fitted or self.fit()
        recipes = self._recipes(recipes)
        X = fitted.space.features(fitted.space.encode(recipes))
        if isinstance(fitted.model, ObjectiveModel):
            details = fitted.model.details(X, col.INTERVAL)
            out = pd.DataFrame({key: np.asarray(details[key], dtype=float) for key in ('mean', 'std', 'low', 'high')})
            for name in self.inputs:
                if name in details['inputs']:
                    out[name] = np.asarray(details['inputs'][name], dtype=float)
            return out
        prediction, low, high = fitted.model.predict_interval(X, col.INTERVAL)
        return pd.DataFrame({'mean': np.asarray(prediction.mean, dtype=float),
                             'std': np.asarray(prediction.std, dtype=float),
                             'low': np.asarray(low, dtype=float), 'high': np.asarray(high, dtype=float)})

    def batch_table(self, recipes, prediction=None):
        """Recipes as the table shown for a round: data point, variables and, if given, the
        prediction of the objective (and of each input, "Predicted <input>")."""
        table = recipes[self.names].reset_index(drop=True).copy()
        table.insert(0, col.POINT, np.arange(1, len(table) + 1))
        if prediction is not None:
            for name, key in zip(col.prediction_columns(self.target), ('mean', 'low', 'high')):
                table[name] = np.asarray(prediction[key], dtype=float)
            for name in self.inputs if not self.simple else []:
                if name in prediction.columns:
                    table[col.predicted(name)] = np.asarray(prediction[name], dtype=float)
        return table

    def default_exploitation(self):
        """The tuned schedule: 0.5 in the first model-guided round, 1 (prediction only) afterwards."""
        guided = [r for r in self.history if (r.get('settings') or {}).get('method') == 'model']
        return LATER_EXPLOITATION if guided else FIRST_GUIDED_EXPLOITATION

    def propose(self, n_samples=10, exploitation=None, penalty=None, fantasy=False, hill_climb=False,
                pool_size=None, climb_starts=None, climb_max_moves=20, seed=None, guided=None, fitted=None):
        """Recipes for the next round.

        Without measurements (or with ``guided=False``) the round is a Latin hypercube:
        ``n_samples`` recipes spread evenly over the whole design and placed away from the
        recipes already in the data (day 0 data included). With measurements the model is
        fitted, ``pool_size`` random candidate recipes are scored with
        ``exploitation * prediction + (1 - exploitation) * uncertainty`` and the batch is
        the best of them. Optional modules: ``penalty`` (0 = low to 1 = high; None = off)
        pushes the batch's recipes apart, ``fantasy`` chooses them one by one, pretending
        each earlier pick was measured at its prediction, and ``hill_climb`` improves the
        best candidates step by step first (``Proposal.climb``).

        ``seed`` defaults to the campaign's seed and the round number, so a round is
        reproducible. The campaign is not changed: register the batch with ``add_round``.
        How far it is can be followed with ``metis.progress.listen``.
        """
        n_samples = int(n_samples)
        if n_samples < 1:
            raise CampaignError('A round needs at least one recipe.')
        blocking = [issue for issue in self.check() if issue.blocking]
        if blocking:
            raise CampaignError(blocking[0].message)
        round_number = self.next_round
        entropy = [self.seed, round_number] if seed is None else int(seed)
        rng = np.random.default_rng(entropy)
        space = fitted.space if fitted is not None else self.space()
        known = np.unique(self._recipe_rows(space, self.data), axis=0) if len(self.data) else \
            np.empty((0, space.n_vars))
        exclude = set(space.keys(known))
        can_guide = self.can_guide()
        guided = can_guide if guided is None else bool(guided)
        settings = {'round': round_number, 'n_samples': n_samples, 'seed': entropy}
        warnings = []
        if not guided:
            with progress.part(0.0, 1.0, 'Drawing the Latin hypercube'):
                recipes = space.decode(space.lhs(n_samples, rng, exclude, existing=known))
            settings['method'] = 'latin hypercube'
            settings['spaced_around_recipes'] = int(len(known))
            proposal = Proposal(self, round_number, False, recipes, None, settings, warnings)
        else:
            if not can_guide:
                raise CampaignError('A model-guided round needs at least two measured results{}.'.format(
                    '' if self.simple else ' of ' + ' and of '.join(self.objective_measurements)))
            exploitation = self.default_exploitation() if exploitation is None else float(exploitation)
            if not 0.0 <= exploitation <= 1.0:
                raise CampaignError('The exploitation ratio must be between 0 and 1.')
            if fitted is None:
                with progress.part(0.0, 0.0, 'Fitting {} to {:,} samples'.format(MODELS[self.model].label,
                                                                                self.n_measured)):
                    fitted = self.fit()
            pool_size = int(pool_size or default_pool_size(self.model))
            pool = space.sample(pool_size, rng, exclude)
            if not len(pool):
                raise CampaignError('Every recipe of this design has been measured: widen a range or add a step.')
            n_train, n_starts = self.training_rows(fitted), int(climb_starts or n_samples)
            width = 1 if self.simple else len(self.objective.references)      # rows scored per recipe
            costs = [n_train + width * len(pool), (n_samples - 1) * (n_train + width * len(pool)) if fantasy else 0,
                     n_train + width * n_samples]       # scoring, choosing and predicting: rows the model reads
            if hill_climb:
                costs.append(sum(_climb_costs(space, pool, n_train, n_samples, n_starts, int(climb_max_moves),
                                              fantasy)))
            parts = progress.shares(costs)
            with progress.part(*parts[0], 'Scoring {:,} candidate recipes'.format(len(pool))):
                prediction = fitted.model.predict(space.features(pool))
            radius, between = None, None
            if penalty is not None:
                between = spacing(space.embedding(pool))
                radius = penalty_radius(penalty, between)
            best_y = float(self.samples()[self.target].max())
            scored = _Scored(fitted, UCB(exploitation, 1.0 - exploitation), pool, prediction, exclude, best_y,
                             radius, bool(fantasy))
            with progress.part(*parts[1], 'Fantasy batch' if fantasy else 'Choosing the batch'):
                recipes = space.decode(pool[scored.pick(pool, prediction, n_samples)])
            describe = getattr(fitted.model, 'describe', dict)()
            settings.update({'method': 'model', 'model': self.model, 'model_description': describe,
                             'exploitation': exploitation, 'exploration': 1.0 - exploitation,
                             'candidates_requested': pool_size, 'candidates_scored': int(len(pool)),
                             'penalty': None if penalty is None else float(penalty), 'penalty_radius': radius,
                             'candidate_spacing': between, 'fantasy': bool(fantasy), 'hill_climb': False,
                             'training_rows': self.training_rows(fitted), 'best_measured': best_y,
                             'objective': self.objective.text})
            with progress.part(*parts[2], 'Predicting the {} chosen recipes'.format(len(recipes))):
                chosen = self.predict(recipes, fitted)
            proposal = Proposal(self, round_number, True, recipes, chosen, settings, warnings, _scored=scored)
            if hill_climb:
                with progress.part(*parts[3]):
                    proposal = proposal.climb(n_starts, climb_max_moves)
        if len(proposal.recipes) < n_samples:
            proposal.warnings.append('Only {} new recipe(s) could be drawn from this design, fewer than the {} asked '
                                     'for.'.format(len(proposal.recipes), n_samples))
        if not len(proposal.recipes):
            raise CampaignError('No new recipe can be drawn from this design: widen a range or add a step.')
        return proposal

    # ------------------------------------------------------------------ analysis
    def pca(self, recipes=None):
        """The two-dimensional map of the campaign's recipes. It is fitted to the measured
        recipes; before there are two of those, to all recipes so far or to ``recipes``."""
        space = self.space()
        samples = self.samples()
        measured = samples.dropna(subset=[self.target])
        frame = measured if len(measured) >= 2 else samples
        if len(frame) < 2 and recipes is not None and len(recipes):
            frame = recipes
        names = [name for axis in space.axes for name in
                 ([axis.name] if axis.width == 1 else axis.feature_names)]
        E = space.embedding(space.encode(frame[self.names])) if len(frame) else np.empty((0, len(names)))
        return analysis.fit_pca(E, names)

    def project(self, pca, recipes):
        """Map coordinates ``(n, 2)`` of recipes on a fitted ``PCAMap``."""
        space = self.space()
        return pca.transform(space.embedding(space.encode(self._recipes(recipes))))

    def _feature_groups(self, fitted):
        """The variables' model-input columns, without a paired variable (it is not chosen)."""
        paired = self.paired
        return [g for g in fitted.space.feature_groups if paired is None or g[0] != paired.name]

    def importance(self, fitted=None, repeats=3, max_rows=150, seed=0):
        """How much the model relies on each variable (``analysis.importance``), for the objective."""
        fitted = fitted or self.fit()
        return analysis.importance(fitted.model, fitted.X, fitted.y, self._feature_groups(fitted), repeats=repeats,
                                   max_rows=max_rows, seed=seed)

    def interactions(self, fitted=None, variables=None, n_pairs=30, seed=0):
        """How strongly pairs of variables interact in the model (``analysis.interactions``):
        every pair of the variables, or of ``variables`` (names) only; the cost grows with the
        square of their number (``analysis.interaction_rows``). ``n_pairs`` pairs of distinct
        measured recipes are compared (a recipe measured several times counts once)."""
        fitted = fitted or self.fit()
        groups = self._feature_groups(fitted)
        if variables is not None:
            groups = [g for g in groups if g[0] in set(variables)]
        recipes = np.unique(fitted.X, axis=0)
        return analysis.interactions(fitted.model, recipes, groups, n_pairs=n_pairs, seed=seed)

    # ------------------------------------------------------------------ liquid handling
    def pipetting(self, round_number=None):
        """The pipetting plan of a round (by default the latest one)."""
        if self.liquid is None:
            raise CampaignError('Pipetting needs liquid handling.')
        round_number = max(self.rounds, default=0) if round_number is None else int(round_number)
        rows = self.data[self.data[col.ROUND] == round_number]
        if not len(rows) or rows[col.WELL].isna().any():
            raise CampaignError('Round {} has no wells assigned.'.format(round_number))
        return pipetting_plan(rows.reset_index(drop=True), self.variables, self.liquid)

    # ------------------------------------------------------------------ the workbook
    def _state(self):
        return _jsonable({'format': FORMAT, 'name': self.name, 'target': self.target, 'model': self.model,
                          'measurements': self.measurements, 'objective': self.objective.to_dict(),
                          'model_options': self.model_options, 'seed': self.seed, 'created': self.created,
                          'saved': _now(), 'variables': [v.to_dict() for v in self.variables],
                          'liquid_handling': self.liquid.to_dict() if self.liquid is not None else None,
                          'extra_columns': self.extra, 'history': self.history})

    def _instructions(self):
        pending = self.pending
        round_text = 'round {}'.format(int(pending[col.ROUND].max())) if len(pending) else 'the next round'
        measurements, paired = self.measurements, self.paired
        one = len(measurements) == 1
        columns = ' and '.join('"{}"'.format(m) for m in measurements)
        lines = [
            'METIS campaign "{}": how to use this workbook'.format(self.name),
            '1. Run the experiments of {}: the rows of the "{}" sheet whose {} cell{} empty (highlighted).'.format(
                round_text, workbook.EXPERIMENTS, columns, ' is' if one else 's are'),
            '2. Type each measured value into the {} column{}. Every row is one sample: replicates of a recipe '
            'share its Sample ID and have their own rows.'.format(columns, '' if one else 's'),
            '   Or summarise a sample\'s replicates in one of its rows: their mean{}, their standard deviation in '
            '{} and how many they were in "{}". Leave its other rows empty or delete them. Leave these columns '
            'empty in rows of a single measurement.'.format(
                ' in the "{}" column'.format(measurements[0]) if one else '',
                '"{}"'.format(col.SD) if one else 'the "<value> SD" column', col.N),
            '3. Every row needs {}, except the other rows of a summarised sample. If a measurement failed, '
            'delete its whole row.'.format('a value' if one else 'a value in each of those columns'),
            '4. If what you pipetted differs from the recipe, correct the concentrations in the row (in all '
            'replicates of that Sample ID). Do not change the Sample ID, Round, Data point or Replicate columns.',
            '5. Save the file as .xlsx and upload it in the app under "Continue a campaign" (or '
            'Campaign.load in Python) to get the next round.']
        if paired is not None:
            lines.append('Every recipe is made with each {} ({}): each has its own Sample ID and rows, and the rows '
                         'of one recipe share its Data point.'.format(paired.name, ', '.join(paired.categories)))
        if not self.simple:
            lines.append('The objective "{}" = {} is computed by the app from each recipe\'s mean values; it is not a '
                         'column of this sheet.'.format(self.target, self.objective.text))
        lines += [
            'The "{}" column is the model\'s prediction of {} for the recipe and "{}" / "{}" the range it expects 80% '
            'of values to fall in{}; they are empty for rounds that were not chosen by the model.'.format(
                col.predicted(self.target), 'the objective' if not self.simple else 'the result', col.LOW, col.HIGH,
                '' if self.simple else '; "Predicted <value>" is its prediction of each measured value for the row'),
            'Concentrations are in the units given in the column headers. Wells are named column then row: 1A is '
            'column 1, row A.',
            'The "{}" sheet lists the settings of every round. Keep the "{}" sheet as it is: the app reads the '
            'campaign from it.'.format(workbook.METADATA, workbook.STATE)]
        if any(v.held for v in self.variables):
            lines.append('Held at one value in new recipes: {}. Their cells are filled in with that value; overwrite a '
                         'cell where the real value differed.'.format(', '.join(v.name for v in self.variables
                                                                                 if v.held)))
        return lines

    def _metadata(self):
        rows = [('Campaign', None), ('Name', self.name)]
        if self.simple:
            rows.append(('Result to maximise', self.target))
        else:
            rows += [('Measured values', ', '.join(self.measurements)),
                     ('Objective (maximised)', '{} = {}'.format(self.target, self.objective.text))]
        rows += [('Model', MODELS[self.model].label), ('Model options', str(self.model_options or 'defaults')),
                ('Random seed', self.seed), ('Created', self.created), ('Saved', _now()),
                ('Rounds in this workbook', ', '.join(str(r) for r in self.rounds)),
                ('Variables', None)]
        for v in self.variables:
            if v.kind == 'continuous':
                text = 'continuous, {:g} to {:g}'.format(v.low, v.high)
            elif v.kind == 'discrete':
                text = 'discrete: ' + ', '.join('{:g}'.format(x) for x in v.levels)
            else:
                text = 'categorical: ' + ', '.join(v.categories)
                if v.volume_ul:
                    text += '; {:g} µL per sample'.format(v.volume_ul)
                if v.paired:
                    text += '; every recipe is made with each category'
            if v.numeric:
                text += ' {}'.format(v.unit) if v.unit else ''
                text += '; stock {:g}{}'.format(v.stock, ' ' + v.unit if v.unit else '') if v.stock else ''
            if v.held:
                text += '; held at {} in new recipes'.format('{:g}'.format(v.held_at) if v.numeric else v.held_at)
                text += ', set by hand' if self.liquid is not None and not is_pipetted(v) else ''
            rows.append((v.name, text))
        rows.append(('Liquid handling', None))
        if self.liquid is None:
            rows.append(('Used', 'no'))
        else:
            rows += [('Sample volume (µL)', self.liquid.sample_volume_ul),
                     ('Pipettable volume (µL)', self.liquid.pipettable_ul),
                     ('Droplet size (nL)', self.liquid.droplet_nl), ('Diluent', self.liquid.diluent)]
            if self.liquid.reserved_concentrations:
                units = {v.name: ' ' + v.unit if v.unit else '' for v in self.variables if v.numeric}
                share = self.liquid.reserved_ul / self.liquid.sample_volume_ul
                rows.append(('In the {:g} µL not pipetted'.format(self.liquid.reserved_ul), '; '.join(
                    '{}: {:g}{} there, {:g}{} in the sample'.format(name, value, units.get(name, ''), value * share,
                                                                     units.get(name, ''))
                    for name, value in self.liquid.reserved_concentrations)))
        for record in self.history:
            rows.append(('Round {}'.format(record['round']), None))
            rows += [('Generated', record['created']), ('Recipes', record['n_samples']),
                     ('Replicates', record['replicates'])]
            rows += [(key.replace('_', ' ').capitalize(), value if isinstance(value, (int, float, str)) else str(value))
                     for key, value in (record.get('settings') or {}).items()
                     if value is not None and key not in ('round', 'n_samples', 'replicates')]     # listed just above
            env = record.get('environment') or {}
            rows.append(('Environment', 'METIS {}, Python {}, {}; {}'.format(
                env.get('metis'), env.get('python'), env.get('platform'),
                ', '.join('{} {}'.format(k, v) for k, v in (env.get('packages') or {}).items()))))
            pca = record.get('pca')
            if pca:
                rows.append(('PCA map: variation on axis 1, axis 2', ', '.join(
                    '{:.1%}'.format(v or 0.0) for v in pca['explained_variance_ratio'])))
                for axis, weights in enumerate(pca['components'], start=1):
                    rows.append(('PCA axis {} weights'.format(axis), ', '.join(
                        '{}: {:.4g}'.format(name, w) for name, w in zip(pca['columns'], weights))))
                rows.append(('PCA centre', ', '.join('{}: {:.4g}'.format(name, m) for name, m in
                                                     zip(pca['columns'], pca['mean']))))
        return [(key, value if not isinstance(value, str) or len(value) <= CELL_LIMIT else
                 value[:CELL_LIMIT] + ' ... (cut; the State sheet has everything)') for key, value in rows]

    def to_workbook(self):
        """The campaign as Excel workbook bytes (see ``metis.campaign.workbook``)."""
        headers = {name: name for name in self.columns}
        headers.update({v.name: v.label for v in self.variables})
        names = [c for c in self.columns if c not in (col.PLATE, col.WELL) or self.data[c].notna().any()]
        return workbook.write(self.data[names], headers, self.measurements, self._state(), self._instructions(),
                              self._metadata())

    def save(self, path):
        """Write the workbook to ``path`` (.xlsx)."""
        with open(path, 'wb') as handle:
            handle.write(self.to_workbook())

    @classmethod
    def load(cls, path, require_results=True):
        """Read a campaign from a workbook file (see ``from_workbook``)."""
        with open(path, 'rb') as handle:
            return cls.from_workbook(handle.read(), require_results)

    @classmethod
    def from_workbook(cls, source, require_results=True):
        """The campaign stored in a workbook. With ``require_results`` (the default) every
        row must have a result, as it must before the next round can be proposed."""
        table, state = workbook.read(source)
        if not isinstance(state, dict) or state.get('format') not in (1, FORMAT):     # 1: METIS, one measured value
            raise CampaignError('This workbook was written by another version of METIS and cannot be read.')
        if state.get('model') not in MODELS:
            raise CampaignError('This campaign uses the model "{}", which is not available here.'.format(
                state.get('model')))
        try:
            variables = [from_dict(v) for v in state['variables']]
            objective = state.get('objective') or {}
            campaign = cls(variables, target=state['target'],
                           liquid_handling=LiquidHandling.from_dict(state.get('liquid_handling')),
                           model=state['model'], seed=state.get('seed', 0), name=state.get('name'),
                           model_options=state.get('model_options'), measurements=state.get('measurements'),
                           objective=objective.get('formula'), objective_name=objective.get('name'))
        except (KeyError, TypeError, VariableError) as error:
            raise CampaignError('The "State" sheet of this workbook is damaged ({}).'.format(error)) from None
        campaign.created = state.get('created') or campaign.created
        campaign.history = list(state.get('history') or [])
        campaign._read_table(table, require_results)
        return campaign

    def _without_summarised(self, table, numbers, where):
        """The rows that are not covered by a summary: a sample whose replicates are summarised in
        one of its rows (results with their number of replicates) loses its rows without results."""
        present = [m for m in self.measurements if m in table.columns]
        if col.N not in table.columns or not present:
            return table, numbers, where
        ids = _whole(list(table[col.ID]), col.ID, where)
        results = np.column_stack([~np.isnan(_numbers(list(table[m]), m, where)) for m in present]).any(axis=1)
        counts = _numbers(list(table[col.N]), col.N, where)
        covered = ~results & np.isin(ids, ids[results & ~np.isnan(counts)])
        keep = np.flatnonzero(~covered)
        if len(keep) == len(table):
            return table, numbers, where
        return table.iloc[keep].reset_index(drop=True), [numbers[i] for i in keep], [where[i] for i in keep]

    def _read_table(self, table, require_results):
        numbers = table.attrs.get('rows') or list(range(2, len(table) + 2))
        table = self._rename(table)
        required = [col.ID, col.ROUND, col.POINT, col.REPLICATE] + self.names + list(self.measurements)
        missing = [name for name in required if name not in table.columns]
        if missing:
            raise CampaignError('The "{}" sheet has no "{}" column.'.format(workbook.EXPERIMENTS, missing[0]))
        if not len(table):
            raise CampaignError('The "{}" sheet has no rows.'.format(workbook.EXPERIMENTS))
        where = ['Row {}'.format(n) for n in numbers]
        table, numbers, where = self._without_summarised(table, numbers, where)
        values = {name: _whole(list(table[name]), name, where)
                  for name in (col.ID, col.ROUND, col.POINT, col.REPLICATE)}
        recipes = self._clean(table, where)
        values.update({name: recipes[name].to_numpy() for name in self.names})
        empty_column = np.full(len(table), np.nan)
        counts = _numbers(list(table[col.N]), col.N, where) if col.N in table.columns else empty_column
        one = len(self.measurements) == 1
        for m in self.measurements:
            sd = self.sd_column(m)
            values[m] = _numbers(list(table[m]), m, where)
            values[sd] = _numbers(list(table[sd]), sd, where) if sd in table.columns else empty_column
            _check_details(values[m], values[sd], counts, where, None if one else m)
        values[col.N] = counts
        lacking = np.column_stack([np.isnan(values[m]) for m in self.measurements]).any(axis=1)
        empty = np.flatnonzero(lacking)
        if require_results and len(empty):
            listed = ', '.join('row {} (sample {}, replicate {})'.format(numbers[i], values[col.ID][i],
                                                                         values[col.REPLICATE][i])
                               for i in empty[:8])
            raise CampaignError(
                '{} of the {} rows have no value in the {} column{}: {}{}. Fill in every result (or a sample\'s mean '
                'with its standard deviation and "{}" in one of its rows), or delete the rows of measurements that '
                'failed, and upload the workbook again.'.format(
                    len(empty), len(table), ' or '.join('"{}"'.format(m) for m in self.measurements),
                    '' if one else 's', listed, ' and more' if len(empty) > 8 else '', col.N))
        for name in self.prediction_names:
            if name in table.columns:
                values[name] = _numbers(list(table[name]), name, where)
        if col.PLATE in table.columns:
            plates = _numbers(list(table[col.PLATE]), col.PLATE, where)
            values[col.PLATE] = [None if math.isnan(p) else int(p) for p in plates]
        if col.WELL in table.columns:
            values[col.WELL] = [clean_category(v) or None for v in table[col.WELL]]
        known = set(required) | set(self.prediction_names) | {col.PLATE, col.WELL} | set(self.result_columns)
        self.extra = [name for name in table.columns if name not in known]
        for name in self.extra:
            values[name] = list(table[name])
        data = self._table(values, len(table))
        pairs = data[[col.ID, col.REPLICATE]].duplicated()
        if pairs.any():
            i = int(np.flatnonzero(pairs.to_numpy())[0])
            raise CampaignError('{}: sample {} already has a replicate {}.'.format(
                where[i], values[col.ID][i], values[col.REPLICATE][i]))
        codes = self._recipe_codes(data[self.names])
        mixed = pd.Series(codes).groupby(data[col.ID].to_numpy()).nunique()
        if (mixed > 1).any():
            raise CampaignError('The rows of sample {} have different recipes. Replicates share a recipe: give a '
                                'changed row its own Sample ID.'.format(int(mixed.index[mixed > 1][0])))
        self.data = data
