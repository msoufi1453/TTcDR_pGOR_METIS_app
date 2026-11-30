"""What a campaign maximises: an objective computed from the values it measures.

A campaign measures one or more values in every sample (its ``measurements``): a signal, say,
or GFP and OD600. One categorical variable can be *paired*: every recipe is then made once with
each of its categories, in separate samples (an active and an inactive plasmid, say). The
objective's *inputs* are the measurements, or, with a paired variable, each measurement with
each category: the category's name when there is one measurement ("active", "inactive"),
"measurement @ category" when there are several ("GFP @ active").

The objective is a formula of its inputs, such as ``log2([active] / [inactive])``: inputs in
square brackets, numbers, ``+ - * / ^`` and parentheses, and the functions ``log`` (natural;
also ``ln``), ``log2``, ``log10``, ``exp``, ``sqrt``, ``abs``, ``min``, ``max`` and ``mean``.
It is read with Python's parser and a whitelist of what it may contain; nothing in it is run.

The model learns the measurements, not the objective (``ObjectiveModel``): one model per
measurement the formula needs, with the paired variable among its inputs, so what all
categories share is learned from all their samples. The objective's prediction comes from
theirs: each input's predictive distribution is represented by 64 equally likely values (its
quantiles), the inputs are combined as independent (every combination for two inputs, 4,096),
and the mean, standard deviation and interval of the objective are read off the results.
Combinations for which the formula is undefined (the log of a negative value, a division by
0) are left out; an objective defined for fewer than half of them is undefined.
"""
import ast
import re
import warnings

import numpy as np

from .. import progress
from ..surrogates.base import Prediction, Surrogate

QUANTILES = 64                  # equally likely values per input's predictive distribution
MAX_COMBINATIONS = 4096         # combinations of input values per recipe (all of them for two inputs)
LEVEL_SEPARATOR = ' @ '         # "GFP @ active": a measurement with a category of the paired variable
CHUNK_ROWS = 512                # recipes combined at a time (bounds the memory)
UNARY = {'log': np.log, 'ln': np.log, 'log2': np.log2, 'log10': np.log10, 'exp': np.exp, 'sqrt': np.sqrt,
         'abs': np.abs}
VARIADIC = {'min': (2, lambda values: np.minimum.reduce(values)),
            'max': (2, lambda values: np.maximum.reduce(values)),
            'mean': (1, lambda values: np.add.reduce(values) / len(values))}
FUNCTIONS = tuple(UNARY) + tuple(VARIADIC)
OPERATORS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
_REFERENCE = re.compile(r'\[([^\[\]]*)\]')
_PLACEHOLDER = re.compile(r'^_i(\d+)$')
ALLOWED = ('numbers, [inputs] in square brackets, + - * / ^, parentheses and the functions ' +
           ', '.join(FUNCTIONS))


class ObjectiveError(ValueError):
    """An objective formula that cannot be used, with the reason."""


def clean(name):
    """A name with surrounding and repeated spaces removed."""
    return ' '.join(str('' if name is None else name).split())


def input_names(measurements, categories=None):
    """``{input: (measurement, category position or None)}``: the inputs of an objective. Without
    a paired variable the measurements; with one (``categories``), each measurement at each
    category, named after the category alone when there is one measurement."""
    measurements = [clean(m) for m in measurements]
    if not categories:
        return {m: (m, None) for m in measurements}
    if len(measurements) == 1:
        return {clean(c): (measurements[0], k) for k, c in enumerate(categories)}
    return {'{}{}{}'.format(m, LEVEL_SEPARATOR, clean(c)): (m, k) for m in measurements
            for k, c in enumerate(categories)}


def _check(node, n_inputs):
    """Raise ``ObjectiveError`` unless the parsed formula holds only what an objective may contain."""
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        _check(node.left, n_inputs)
        _check(node.right, n_inputs)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        _check(node.operand, n_inputs)
    elif isinstance(node, ast.Call):
        name = node.func.id if isinstance(node.func, ast.Name) else None
        if name not in FUNCTIONS:
            raise ObjectiveError('"{}" is not a function an objective can use. It can use {}.'.format(
                name or ast.unparse(node.func), ', '.join(FUNCTIONS)))
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            raise ObjectiveError('{}( ) takes its values separated by commas, nothing else.'.format(name))
        least = 1 if name in UNARY else VARIADIC[name][0]
        if name in UNARY and len(node.args) != 1:
            raise ObjectiveError('{}( ) takes exactly one value.'.format(name))
        if len(node.args) < least:
            raise ObjectiveError('{}( ) needs at least {} values.'.format(name, least))
        for arg in node.args:
            _check(arg, n_inputs)
    elif isinstance(node, ast.Name):
        match = _PLACEHOLDER.match(node.id)
        if not match or int(match.group(1)) >= n_inputs:
            word = node.id
            raise ObjectiveError('"{}" is not something the objective knows. Put measurements in square brackets, '
                                 'for example [{}].'.format(word, word) if word not in FUNCTIONS else
                                 '{} is a function: write {}( ... ).'.format(word, word))
    elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
        pass
    else:
        raise ObjectiveError('The objective may only contain {}.'.format(ALLOWED))


def _evaluate(node, values):
    if isinstance(node, ast.BinOp):
        return OPERATORS[type(node.op)](_evaluate(node.left, values), _evaluate(node.right, values))
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate(node.operand, values)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.Call):
        args = [_evaluate(arg, values) for arg in node.args]
        if node.func.id in UNARY:
            return UNARY[node.func.id](args[0])
        return VARIADIC[node.func.id][1](np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in args]))
    if isinstance(node, ast.Name):
        return values[int(node.id[2:])]
    return float(node.value)


class Objective:
    """A formula of the inputs (``input_names``) that a campaign maximises.

    ``name`` labels it in tables and files (by default the input itself for a formula that is
    just one input, else "Objective"). ``references`` lists the inputs it uses, in order.
    """

    def __init__(self, formula, inputs, name=None):
        self.inputs = [clean(i) for i in inputs]
        self.text = clean(formula)
        if not self.text:
            raise ObjectiveError('Write the objective: a formula of {}.'.format(
                ', '.join('[{}]'.format(i) for i in self.inputs) or 'the measurements'))
        references = []

        def placeholder(match):
            name = clean(match.group(1))
            if name not in self.inputs:
                raise ObjectiveError('There is no input called [{}]. The objective can use {}.'.format(
                    name, ', '.join('[{}]'.format(i) for i in self.inputs)))
            if name not in references:
                references.append(name)
            return ' _i{} '.format(references.index(name))

        expression = _REFERENCE.sub(placeholder, self.text)
        if '[' in expression or ']' in expression:
            raise ObjectiveError('A square bracket is not closed: write each input as [name].')
        try:
            tree = ast.parse(expression.strip().replace('^', '**'), mode='eval')
        except SyntaxError:
            raise ObjectiveError('The formula is not complete or has a typo: check the brackets and that an operator '
                                 'stands between every two values (write 2 * [x], not 2[x]).') from None
        _check(tree.body, len(references))
        if not references:
            raise ObjectiveError('The objective must use at least one input, such as [{}].'.format(
                self.inputs[0] if self.inputs else 'measurement'))
        self.references = references
        self._tree = tree.body
        self.is_identity = isinstance(self._tree, ast.Name)
        self.name = clean(name) or (references[0] if self.is_identity else 'Objective')

    def evaluate(self, values):
        """The objective for arrays of input values (``{input: array}``, broadcastable); NaN or inf
        where it is undefined."""
        arrays = [np.asarray(values[name], dtype=float) for name in self.references]
        with np.errstate(all='ignore'):
            return np.asarray(_evaluate(self._tree, arrays), dtype=float)

    def to_dict(self):
        """JSON-ready form (the inputs come from the campaign)."""
        return {'formula': self.text, 'name': self.name}

    def __repr__(self):
        return 'Objective({!r}, name={!r})'.format(self.text, self.name)


def combine(objective, quantiles, level=0.8):
    """``(mean, std, low, high)`` of the objective per recipe, from ``{input: (n, L) array}`` of
    equally likely values of each input (the inputs taken as independent). ``low`` and ``high``
    bound the central share ``level``. NaN where the objective is defined for fewer than half of
    the combinations."""
    names = objective.references
    first = np.asarray(quantiles[names[0]], dtype=float)
    n, width = first.shape
    if len(names) == 1:
        index = None
    elif width ** len(names) <= MAX_COMBINATIONS:
        index = np.indices((width,) * len(names)).reshape(len(names), -1)
    else:                                       # the same combinations for every recipe, so scores compare fairly
        index = np.random.default_rng(0).integers(0, width, size=(len(names), MAX_COMBINATIONS))
    tail = (1.0 - float(level)) / 2.0
    out = np.full((4, n), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)         # recipes for which nothing is defined
        for start in range(0, n, CHUNK_ROWS):
            stop = min(n, start + CHUNK_ROWS)
            values = {name: np.asarray(quantiles[name], dtype=float)[start:stop] for name in names}
            if index is not None:
                values = {name: values[name][:, index[j]] for j, name in enumerate(names)}
            samples = np.broadcast_to(objective.evaluate(values), (stop - start, values[names[0]].shape[1]))
            finite = np.isfinite(samples)
            usable = finite.mean(axis=1) >= 0.5
            masked = np.where(finite, samples, np.nan)
            block = np.vstack([np.nanmean(masked, axis=1), np.nanstd(masked, axis=1),
                               np.nanquantile(masked, tail, axis=1), np.nanquantile(masked, 1.0 - tail, axis=1)])
            block[:, ~usable] = np.nan
            out[:, start:stop] = block
    return out[0], out[1], out[2], out[3]


def usable(mean, std):
    """A ``Prediction`` the batch rules can rank: where the objective is undefined, a mean below
    every defined one and no uncertainty, so such a recipe is never preferred."""
    mean, std = np.array(mean, dtype=float), np.array(std, dtype=float)
    bad = ~np.isfinite(mean)
    if bad.any():
        good = mean[~bad]
        floor = (good.min() - (np.ptp(good) + 1.0)) if len(good) else 0.0
        mean[bad] = floor
    std[~np.isfinite(std) | bad] = 0.0
    return Prediction(mean, std)


class ObjectiveModel(Surrogate):
    """The models of the measurements an objective needs, presented as one model of the objective
    (the ``Surrogate`` interface: candidate scores, batch rules, hill-climbing, importance).

    ``sources``: ``{input: (measurement, category position or None)}`` (``input_names``).
    ``paired_columns``: the model-input columns of the paired variable (its one-hot), or None.
    ``make_member()``: a new, unfitted model for one measurement. ``Campaign.fit`` fits it with
    ``fit_measurements``; its inputs are recipes as model inputs, and the paired variable's
    columns are set to each category the objective needs.
    """

    name = 'objective'
    accepts_noise = False

    def __init__(self, objective, sources, make_member, paired_columns=None, quantiles=QUANTILES):
        self.objective = objective
        self.sources = dict(sources)
        self.make_member = make_member
        self.paired_columns = None if paired_columns is None else list(paired_columns)
        self.quantiles = int(quantiles)
        self.probabilities = (np.arange(self.quantiles) + 0.5) / self.quantiles
        self.members, self.training = {}, {}
        self.believed, self.base_rows, self.memory = None, 0, {}

    @property
    def measurements(self):
        """The measurements the objective needs, in order."""
        return list(dict.fromkeys(self.sources[name][0] for name in self.objective.references))

    def _positions(self, measurement):
        """The categories (positions; [None] without a paired variable) at which the objective needs it."""
        return list(dict.fromkeys(self.sources[name][1] for name in self.objective.references
                                  if self.sources[name][0] == measurement))

    def fit_measurements(self, training, base_rows=0):
        """Fit one model per measurement: ``training`` maps each to ``(X, y)``, the model inputs of
        its measured samples and their values. ``base_rows``: how many recipes the campaign's
        ``Fitted.X`` holds (the rows a fantasy batch's refit starts with)."""
        self.training = {m: (np.asarray(X, dtype=float), np.asarray(y, dtype=float)) for m, (X, y) in training.items()}
        missing = [m for m in self.measurements if m not in self.training or len(self.training[m][1]) < 2]
        if missing:
            raise ValueError('{} needs at least two measured values.'.format(missing[0]))
        self.members = {m: self.make_member().fit(*self.training[m]) for m in self.measurements}
        self.base_rows, self.memory = int(base_rows), {}
        return self

    def at(self, X, position):
        """``X`` with the paired variable set to the category at ``position`` (``X`` itself without one)."""
        if position is None or self.paired_columns is None:
            return np.asarray(X, dtype=float)
        out = np.array(X, dtype=float, copy=True)
        out[:, self.paired_columns] = 0.0
        out[:, self.paired_columns[position]] = 1.0
        return out

    def _inputs(self, X):
        """``{input: (predicted means, (n, L) equally likely values)}``: one model call per
        measurement, for all the categories it is needed at."""
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        out, measurements = {}, self.measurements
        for i, m in enumerate(measurements):
            positions = self._positions(m)
            with progress.part(i / len(measurements), (i + 1) / len(measurements),
                               m if len(measurements) > 1 else None):
                prediction, values = self.members[m].predict_distribution(
                    np.vstack([self.at(X, p) for p in positions]), self.probabilities)
            means = np.asarray(prediction.mean, dtype=float).reshape(len(positions), len(X))
            values = np.asarray(values, dtype=float).reshape(len(positions), len(X), -1)
            for j, p in enumerate(positions):
                if self.believed is None:           # remembered for the fantasy batch's pretended values
                    for row, mean in zip(np.ascontiguousarray(X, dtype=np.float32), means[j]):
                        self.memory[(m, p, row.tobytes())] = float(mean)
                for name in self.objective.references:
                    if self.sources[name] == (m, p):
                        out[name] = (means[j], values[j])
        return out

    def details(self, X, level=0.8):
        """The objective's ``mean``, ``std``, ``low`` and ``high`` (NaN where it is undefined) and
        each input's predicted mean (``inputs``)."""
        inputs = self._inputs(X)
        mean, std, low, high = combine(self.objective, {name: values for name, (_, values) in inputs.items()}, level)
        return {'mean': mean, 'std': std, 'low': low, 'high': high,
                'inputs': {name: means for name, (means, _) in inputs.items()}}

    def predict(self, X):
        """Mean and standard deviation of the objective (``usable``: never NaN)."""
        details = self.details(X)
        return usable(details['mean'], details['std'])

    def predict_interval(self, X, level=0.8):
        """The objective's interval from the combined values (NaN where it is undefined)."""
        details = self.details(X, level)
        return usable(details['mean'], details['std']), details['low'], details['high']

    def clone(self):
        """A twin for the fantasy batch: refitting it adds the pretended recipes to each
        measurement's samples, at the values this model (or the one it was cloned from) predicts."""
        twin = ObjectiveModel(self.objective, self.sources, self.make_member, self.paired_columns, self.quantiles)
        twin.training, twin.base_rows = self.training, self.base_rows
        twin.believed = self.believed or self
        return twin

    def _believed_means(self, m, position, X):
        """What the original model predicts for measurement ``m`` at ``position`` for recipes ``X``
        (remembered from scoring the candidates when it can be)."""
        source = self.believed
        keys = [row.tobytes() for row in np.ascontiguousarray(X, dtype=np.float32)]
        known = [source.memory.get((m, position, key)) for key in keys]
        missing = [i for i, value in enumerate(known) if value is None]
        if missing:
            fresh = np.asarray(source.members[m].predict(self.at(X[missing], position)).mean, dtype=float)
            for i, value in zip(missing, fresh):
                known[i] = float(value)
        return np.asarray(known, dtype=float)

    def fit(self, X, y, noise_var=None):
        """The refit of a clone (``Surrogate.refit``): the rows of ``X`` after the campaign's
        measured recipes are recipes pretended measured. Each measurement's model gets them at
        the values the original model predicts; ``y`` (objective values) is not used, because the
        measurements are what the models learn."""
        if self.believed is None:
            raise TypeError('An ObjectiveModel is fitted by Campaign.fit; only its clones are refitted.')
        X = np.asarray(X, dtype=float).reshape(len(X), -1)
        pretended = X[self.base_rows:]
        training = {}
        for m in self.measurements:
            X_m, y_m = self.training[m]
            blocks, values = [X_m], [y_m]
            for position in self._positions(m) if len(pretended) else []:
                blocks.append(self.at(pretended, position))
                values.append(self._believed_means(m, position, pretended))
            training[m] = (np.vstack(blocks), np.concatenate(values))
        self.members = {m: self.make_member().fit(*training[m]) for m in self.measurements}
        return self

    def describe(self):
        """The formula, its inputs and each measurement's model."""
        return {'name': self.name, 'objective': self.objective.text, 'objective_name': self.objective.name,
                'quantiles': self.quantiles,
                'members': {m: getattr(self.members.get(m), 'describe', dict)() for m in self.measurements}}
