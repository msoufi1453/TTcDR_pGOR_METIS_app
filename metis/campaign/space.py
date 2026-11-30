"""The recipes a campaign can propose.

A recipe is a row of numbers, one per variable: the value of a numeric variable, or the
position of the chosen category. ``RecipeSpace`` draws such rows (uniformly, or as a Latin
hypercube for a first round), keeps them on the pipettable grid and inside the sample
volume when liquid handling is on, lists a recipe's neighbours for hill-climbing, and turns
rows into model inputs and into coordinates for distances and the PCA map.

Measured recipes are encoded with the same space, so they may lie off the current grid
(after a range was changed) or use a category that is no longer offered.
"""
import math

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from .. import progress
from ..space import Factor, _auto_log
from .variables import VariableError

CLIMB_STEPS = 20          # a continuous variable moves by 1/20 of its range per hill-climbing step
PHI_P = 15                # Morris-Mitchell exponent: acts like the smallest distance, yet every close pair counts
DISTANCE_FLOOR = 1e-6     # keeps d^-p finite (at most 1e90) for recipes that nearly coincide
SWAPS_PER_ENTRY = 30      # swaps tried per recipe and variable when a hypercube is spread out
MAX_SWAPS = 20000
DRAWING_SHARE = 0.3       # of a hypercube's progress bar: drawing the designs; the rest is spreading them out


class _Axis:
    """One variable: one column of the recipe matrix."""

    width = 1             # columns it takes in the model inputs and in the embedding

    def __init__(self, variable):
        self.variable = variable
        self.name = variable.name

    def encode(self, series):
        """A column of a table as numbers (raises ``VariableError`` for non-numbers)."""
        values = pd.to_numeric(series, errors='coerce').to_numpy(dtype=float)
        bad = ~np.isfinite(values)
        if bad.any():
            raise VariableError('{}: "{}" is not a number.'.format(self.name, series.to_numpy()[bad][0]))
        return values

    def decode(self, values):
        """Numbers back to table values."""
        return np.asarray(values, dtype=float)

    def features(self, values):
        """Model-input columns for these values."""
        return np.asarray(values, dtype=float)[:, None]

    def embedding(self, values):
        """Distance coordinates for these values (unit scale)."""
        return self.unit(values)[:, None]

    def droplets(self, values):
        """Droplets each value takes (0 when not pipetted)."""
        return np.zeros(len(values), dtype=np.int64)

    @property
    def feature_names(self):
        """Names of the model-input columns."""
        return [self.name]


class _Interval(_Axis):
    """Continuous, not pipetted: any value in the range."""

    cardinality = math.inf

    def __init__(self, variable):
        super().__init__(variable)
        self.low, self.high = variable.low, variable.high

    def sample(self, n, rng):
        """Uniform values in the range."""
        return rng.uniform(self.low, self.high, size=n)

    def from_unit(self, u):
        """Unit-cube values mapped onto the range."""
        return self.low + np.asarray(u, dtype=float) * (self.high - self.low)

    def snap(self, values):
        """Values clipped into the range."""
        return np.clip(np.asarray(values, dtype=float), self.low, self.high)

    def unit(self, values):
        """Values as positions in [0, 1]."""
        return (np.asarray(values, dtype=float) - self.low) / (self.high - self.low)

    def moves(self, value):
        """Hill-climbing neighbours: one twentieth of the range down and up, clipped."""
        step = (self.high - self.low) / CLIMB_STEPS
        targets = (max(value - step, self.low), min(value + step, self.high))
        return [t for t in targets if abs(t - value) > 1e-9 * (self.high - self.low)]


class _DropletGrid(_Axis):
    """Continuous and pipetted: every whole number of droplets inside the range."""

    def __init__(self, variable, liquid):
        super().__init__(variable)
        self.liquid = liquid
        self.first, self.last = liquid.droplet_range(variable)
        if self.last < self.first:
            raise VariableError('{}: nothing between its minimum and maximum can be pipetted.'.format(self.name))
        self.cardinality = self.last - self.first + 1
        self.stride = max(1, int(round(self.cardinality / CLIMB_STEPS)))

    def _values(self, droplets):
        return self.liquid.concentration(self.variable, droplets)

    def sample(self, n, rng):
        """Uniform whole droplet counts in the range, as concentrations."""
        return self._values(rng.integers(self.first, self.last + 1, size=n))

    def from_unit(self, u):
        """Unit-cube values mapped onto droplet counts."""
        offset = np.minimum((np.asarray(u, dtype=float) * self.cardinality).astype(np.int64), self.cardinality - 1)
        return self._values(self.first + offset)

    def snap(self, values):
        """Values moved to the nearest whole droplet inside the range."""
        return self._values(np.clip(self.droplets(values), self.first, self.last))

    def unit(self, values):
        """Values as positions in [0, 1] over the variable's range."""
        return (np.asarray(values, dtype=float) - self.variable.low) / (self.variable.high - self.variable.low)

    def droplets(self, values):
        """Droplets each concentration takes."""
        return self.liquid.droplets(self.variable, values)

    def moves(self, value):
        """Hill-climbing neighbours: ``stride`` droplets down and up (about 1/20 of the range)."""
        k = int(self.droplets([value])[0])
        targets = {min(max(k + d, self.first), self.last) for d in (-self.stride, self.stride)} - {k}
        return [float(v) for v in self._values(sorted(targets))]


class _Levels(_Axis):
    """Discrete: the listed steps (rounded to whole droplets when pipetted)."""

    def __init__(self, variable, liquid=None):
        super().__init__(variable)
        self.liquid = liquid
        levels = np.asarray(variable.levels, dtype=float)
        self.levels = np.unique(liquid.snap(variable, levels) if liquid else levels)
        self.cardinality = len(self.levels)
        self._scale = Factor(variable.name, self.levels, log_scale=bool(_auto_log(self.levels)))

    def _index(self, values):
        return np.abs(np.asarray(values, dtype=float)[:, None] - self.levels[None, :]).argmin(axis=1)

    def sample(self, n, rng):
        """Uniform choice of the steps."""
        return self.levels[rng.integers(0, self.cardinality, size=n)]

    def from_unit(self, u):
        """Unit-cube values mapped onto the steps."""
        return self.levels[np.minimum((np.asarray(u, dtype=float) * self.cardinality).astype(np.int64),
                                      self.cardinality - 1)]

    def snap(self, values):
        """Values moved to the nearest step."""
        return self.levels[self._index(values)]

    def unit(self, values):
        """Values as positions in [0, 1] (log scale when the steps span two decades or more)."""
        return np.asarray(self._scale.to_unit(values), dtype=float)

    def droplets(self, values):
        """Droplets each step takes (0 without liquid handling)."""
        if self.liquid is None:
            return np.zeros(len(values), dtype=np.int64)
        return self.liquid.droplets(self.variable, values)

    def moves(self, value):
        """Hill-climbing neighbours: the step below and the step above."""
        i = int(self._index([value])[0])
        return [float(self.levels[j]) for j in (i - 1, i + 1) if 0 <= j < self.cardinality]


class _Categories(_Axis):
    """Categorical. ``extra`` categories appear in the data but are no longer proposed."""

    def __init__(self, variable, liquid=None, extra=()):
        super().__init__(variable)
        self.active = list(variable.categories)
        self.all = self.active + [c for c in dict.fromkeys(extra) if c not in self.active]
        self.width = len(self.all)
        self.cardinality = len(self.active)
        self.cost = liquid.category_droplets(variable) if liquid is not None and variable.volume_ul > 0 else 0

    def encode(self, series):
        """Category names as positions in ``all`` (raises for an unknown category)."""
        position = {c: i for i, c in enumerate(self.all)}
        names = [clean_category(v) for v in series.to_numpy()]
        unknown = [n for n in names if n not in position]
        if unknown:
            raise VariableError('{}: "{}" is not one of its categories.'.format(self.name, unknown[0]))
        return np.array([position[n] for n in names], dtype=float)

    def decode(self, values):
        """Positions back to category names."""
        return np.array([self.all[int(v)] for v in values], dtype=object)

    def features(self, values):
        """One-hot columns over every category, including ``extra`` ones."""
        return np.eye(self.width)[np.asarray(values, dtype=np.int64)]

    def embedding(self, values):
        """One-hot / sqrt(2), so two different categories are exactly 1 apart."""
        return self.features(values) / math.sqrt(2.0)     # two different categories are exactly 1 apart

    def droplets(self, values):
        """The category volume in droplets (the same for every category)."""
        return np.full(len(values), self.cost, dtype=np.int64)

    def sample(self, n, rng):
        """Uniform choice of the active categories."""
        return rng.integers(0, self.cardinality, size=n).astype(float)

    def from_unit(self, u):
        """Unit-cube values mapped onto the active categories."""
        return np.minimum((np.asarray(u, dtype=float) * self.cardinality).astype(np.int64),
                          self.cardinality - 1).astype(float)

    def snap(self, values):
        """Unchanged (positions are already valid)."""
        return np.asarray(values, dtype=float)

    def moves(self, value):
        """Hill-climbing neighbours: every other active category."""
        return [float(c) for c in range(self.cardinality) if c != int(value)]

    @property
    def feature_names(self):
        """``"<variable> = <category>"`` for every category."""
        return ['{} = {}'.format(self.name, c) for c in self.all]


class _Held(_Axis):
    """A variable held at one value (``held_at``): new recipes all keep it, so the candidate pool,
    the Latin hypercube and hill-climbing leave it alone. Measured recipes keep their own values,
    and coding, model inputs and distances are the base axis's, so the model still learns from
    them. ``liquid`` is set when the dispenser adds the held value (a numeric variable with a stock)."""

    cardinality = 1

    def __init__(self, base, value, liquid=None):
        super().__init__(base.variable)
        self.base, self.liquid, self.width = base, liquid, base.width
        self.value = float(base.encode(pd.Series([value], dtype=object))[0])   # a category's position, or the number

    def encode(self, series):
        """As the base axis (measured values keep theirs)."""
        return self.base.encode(series)

    def decode(self, values):
        """As the base axis."""
        return self.base.decode(values)

    def features(self, values):
        """As the base axis: the model sees every value the data has."""
        return self.base.features(values)

    def embedding(self, values):
        """As the base axis."""
        return self.base.embedding(values)

    def unit(self, values):
        """As the base axis."""
        return self.base.unit(values)

    @property
    def feature_names(self):
        """As the base axis."""
        return self.base.feature_names

    def droplets(self, values):
        """Droplets of the value when the dispenser adds it (or of a categorical variable's liquid)."""
        return self.liquid.droplets(self.variable, values) if self.liquid is not None else self.base.droplets(values)

    def sample(self, n, rng):
        """The held value, ``n`` times."""
        return np.full(n, self.value)

    def from_unit(self, u):
        """The held value, whatever the unit-cube position."""
        return np.full(len(u), self.value)

    def snap(self, values):
        """The held value."""
        return np.full(len(values), self.value)

    def moves(self, value):
        """None: hill-climbing does not move a held variable."""
        return []


def clean_category(value):
    """A category as text, with surrounding and repeated spaces removed (as ``Categorical`` stores it)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ''
    if isinstance(value, float) and value.is_integer():
        value = int(value)                # Excel turns the category "1" into 1.0
    return ' '.join(str(value).split())


def min_distance(E):
    """Smallest distance between two rows (inf with fewer than two rows)."""
    if len(E) < 2:
        return math.inf
    from sklearn.neighbors import NearestNeighbors
    return float(NearestNeighbors(n_neighbors=2).fit(E).kneighbors(E)[0][:, 1].min())


def _repulsion(A, B):
    """``d^-p`` for every pair of a row of ``A`` and a row of ``B`` (an ``len(A) x len(B)`` matrix)."""
    if not len(A) or not len(B):
        return np.zeros((len(A), len(B)))
    return np.maximum(cdist(A, B), DISTANCE_FLOOR) ** -PHI_P


def spacing_score(E, E_fixed=None):
    """How crowded the rows of ``E`` (new recipes, in embedding coordinates) are, among themselves
    and against ``E_fixed`` (recipes already there): the Morris-Mitchell criterion
    ``(sum of d^-p over those pairs) ** (1/p)``. Lower is more spread out. For large ``p`` it
    behaves like the smallest distance, but every close pair adds to it, so a recipe near any of
    many existing ones is penalised, not only the closest pair overall."""
    E = np.asarray(E, dtype=float)
    total = float(np.triu(_repulsion(E, E), k=1).sum()) if len(E) > 1 else 0.0
    if E_fixed is not None and len(E_fixed):
        total += float(_repulsion(E, np.asarray(E_fixed, dtype=float)).sum())
    return total ** (1.0 / PHI_P)


def _pick_spread(E, n, E_fixed=None):
    """Greedy choice of ``n`` rows of ``E`` (positions): each time the row that adds the least
    repulsion to ``E_fixed`` and the rows picked so far. The first pick, when nothing is fixed, is
    row 0 (candidates come in random order)."""
    load = _repulsion(E, E_fixed).sum(axis=1) if E_fixed is not None and len(E_fixed) else np.zeros(len(E))
    free, chosen = np.ones(len(E), dtype=bool), []
    for _ in range(min(n, len(E))):
        i = int(np.argmin(np.where(free, load, np.inf)))
        chosen.append(i)
        free[i] = False
        load = load + _repulsion(E, E[[i]])[:, 0]
    return np.array(chosen, dtype=np.int64)


class RecipeSpace:
    """The recipes a campaign can propose, as rows of numbers (one per variable).

            Each variable becomes an axis: ``_Interval`` (continuous, no liquid handling),
            ``_DropletGrid`` (continuous, whole droplets), ``_Levels`` (discrete) or
            ``_Categories``; a held variable is a ``_Held`` around its unpipetted axis.
            ``budget`` is the droplets one sample holds (None: no limit).
            ``extra_categories`` maps a categorical variable to categories that occur in the
            data but are no longer offered: they are encoded, never proposed.
    """
    def __init__(self, variables, liquid=None, extra_categories=None):
        self.variables = list(variables)
        self.liquid = liquid
        extra = extra_categories or {}
        self.axes = [self._axis(v, extra.get(v.name, ())) for v in self.variables]
        self.names = [v.name for v in self.variables]
        self.budget = liquid.budget if liquid is not None else None

    def _axis(self, variable, extra):
        if variable.held:
            return self._held_axis(variable, extra)
        if getattr(variable, 'paired', False):          # recipes are drawn at its first category, then made with each
            return _Held(_Categories(variable, self.liquid, extra), variable.categories[0])
        if variable.kind == 'categorical':
            return _Categories(variable, self.liquid, extra)
        if variable.kind == 'discrete':
            return _Levels(variable, self.liquid)
        return _DropletGrid(variable, self.liquid) if self.liquid is not None else _Interval(variable)

    def _held_axis(self, variable, extra):
        """A held variable: its range or steps scale the measured values; new recipes get the held
        value, in whole droplets when the dispenser adds it."""
        if variable.kind == 'categorical':
            return _Held(_Categories(variable, self.liquid, extra), variable.held_at)
        base = _Levels(variable) if variable.kind == 'discrete' else _Interval(variable)
        if self.liquid is None or variable.stock is None:
            return _Held(base, variable.held_at)
        return _Held(base, self.liquid.snap(variable, [variable.held_at])[0], self.liquid)

    # ------------------------------------------------------------------ basic facts
    @property
    def n_vars(self):
        """Number of variables (columns of a recipe row)."""
        return len(self.axes)

    @property
    def size(self):
        """Number of distinct recipes before the volume limit (inf with a free continuous variable)."""
        total = 1.0
        for axis in self.axes:
            total *= axis.cardinality
        return total

    def _matrix(self, R):
        R = np.asarray(R, dtype=float)
        return R.reshape(-1, self.n_vars)

    def choices(self):
        """For each variable the values a recipe may take: a list for discrete and categorical
        variables (one value for a held variable), None for continuous ones (any value in the
        range, or any whole droplet)."""
        out = {}
        for axis in self.axes:
            if isinstance(axis, _Held):
                value = axis.decode(np.array([axis.value]))[0]
                out[axis.name] = [value if axis.variable.kind == 'categorical' else float(value)]
            elif axis.variable.kind == 'categorical':
                out[axis.name] = list(axis.active)
            else:
                out[axis.name] = [float(v) for v in axis.levels] if axis.variable.kind == 'discrete' else None
        return out

    # ------------------------------------------------------------------ tables <-> rows
    def encode(self, frame):
        """A table with a column per variable as recipe rows."""
        missing = [name for name in self.names if name not in frame.columns]
        if missing:
            raise VariableError('No column for {}.'.format(', '.join(missing)))
        if not len(frame):
            return np.empty((0, self.n_vars))
        return np.column_stack([axis.encode(frame[axis.name]) for axis in self.axes])

    def decode(self, R):
        """Recipe rows as a table (category names restored)."""
        R = self._matrix(R)
        return pd.DataFrame({axis.name: axis.decode(R[:, j]) for j, axis in enumerate(self.axes)})

    # ------------------------------------------------------------------ model inputs and distances
    def features(self, R):
        """Model inputs: numeric values as is, categories one-hot."""
        R = self._matrix(R)
        return np.hstack([axis.features(R[:, j]) for j, axis in enumerate(self.axes)])

    @property
    def feature_names(self):
        """Names of the model-input columns."""
        return [name for axis in self.axes for name in axis.feature_names]

    @property
    def feature_groups(self):
        """``[(variable name, its columns in the model inputs)]``."""
        groups, start = [], 0
        for axis in self.axes:
            groups.append((axis.name, list(range(start, start + axis.width))))
            start += axis.width
        return groups

    def embedding(self, R):
        """Coordinates for distances: numeric variables on [0, 1] over their range, categories 1 apart."""
        R = self._matrix(R)
        return np.hstack([axis.embedding(R[:, j]) for j, axis in enumerate(self.axes)])

    # ------------------------------------------------------------------ volume
    def droplets(self, R):
        """Total droplets per recipe."""
        R = self._matrix(R)
        total = np.zeros(len(R), dtype=np.int64)
        for j, axis in enumerate(self.axes):
            total += axis.droplets(R[:, j])
        return total

    def feasible(self, R):
        """True for recipes that fit in the sample (always True without liquid handling)."""
        R = self._matrix(R)
        if self.budget is None:
            return np.ones(len(R), dtype=bool)
        return self.droplets(R) <= self.budget

    def feasible_fraction(self, rng=None, probe=4000):
        """Share of uniformly drawn recipes that fit in the sample volume."""
        if self.budget is None:
            return 1.0
        return float(self.feasible(self._draw(probe, rng or np.random.default_rng(0))).mean())

    # ------------------------------------------------------------------ identity, snapping, neighbours
    def keys(self, R):
        """Hashable row keys. Single precision, so values that differ only by rounding noise match."""
        rows = np.ascontiguousarray(self._matrix(R) + 0.0, dtype=np.float32)     # + 0.0 turns -0.0 into 0.0
        return [row.tobytes() for row in rows]

    def snap(self, R):
        """Nearest allowed value of every entry: inside the range, on a step, a whole number of droplets."""
        R = self._matrix(R)
        return np.column_stack([axis.snap(R[:, j]) for j, axis in enumerate(self.axes)]) if len(R) else R

    def neighbors(self, row):
        """Recipes one move away: a numeric variable one step up or down, or another category."""
        row = np.asarray(row, dtype=float)
        out = []
        for j, axis in enumerate(self.axes):
            for value in axis.moves(float(row[j])):
                neighbour = row.copy()
                neighbour[j] = value
                out.append(neighbour)
        out = np.array(out, dtype=float).reshape(-1, self.n_vars)
        return out[self.feasible(out)]

    # ------------------------------------------------------------------ sampling
    def _draw(self, m, rng):
        return np.column_stack([axis.sample(m, rng) for axis in self.axes])

    def _new(self, R, seen):
        """Rows of ``R`` whose key is not in ``seen`` (first occurrence only); ``seen`` is updated."""
        keep = []
        for i, key in enumerate(self.keys(R)):
            if key not in seen:
                seen.add(key)
                keep.append(i)
        return R[keep]

    def sample(self, n, rng, exclude=(), max_draws=2_000_000):
        """``n`` distinct recipes that fit the sample volume, uniform per variable.

        ``exclude``: keys that must not come back (measured recipes). Fewer than ``n`` rows
        return only when the space has no more.
        """
        seen, chosen, drawn, idle, rate = set(exclude), [], 0, 0, 1.0
        count = 0
        while count < n and drawn < max_draws and idle < 20:
            m = int(min(max(2 * (n - count) / max(rate, 1e-3), 64), 200_000))
            draw = self._draw(m, rng)
            drawn += m
            fits = draw[self.feasible(draw)]
            rate = max(len(fits) / m, 0.5 * rate)
            fresh = self._new(fits, seen)[:n - count]
            idle = 0 if len(fresh) else idle + 1
            chosen.append(fresh)
            count += len(fresh)
        return np.vstack(chosen) if chosen else np.empty((0, self.n_vars))

    def lhs(self, n, rng, exclude=(), n_designs=20, existing=None):
        """A Latin hypercube of ``n`` recipes: every variable's range is cut into ``n`` slices
        and each slice is used once (each step or category about equally often), so the recipes
        spread evenly over the whole space.

        ``existing``: recipes already measured (day 0 data, earlier rounds). The hypercube is then
        placed around them: of ``n_designs`` random hypercubes the one with the lowest
        ``spacing_score`` against each other and ``existing`` wins, and ``spread_out`` improves it
        by swapping values between its recipes, which keeps it a Latin hypercube. Without
        ``existing`` the same happens with the recipes' spacing among themselves. ``exclude``:
        keys of recipes that must not be proposed again.

        When some recipes do not fit the sample volume, a larger hypercube is drawn and the
        fitting recipes are picked one by one, each the one that crowds the others least; the
        batch is then only approximately a Latin hypercube.
        """
        exclude = set(exclude)
        existing = self._matrix(existing if existing is not None else np.empty((0, self.n_vars)))
        E_fixed = self.embedding(existing) if len(existing) else None
        rate = self.feasible_fraction(rng)
        if n < 1 or rate <= 0.0:
            return np.empty((0, self.n_vars))
        m = n if rate >= 1.0 else int(math.ceil(2.0 * n / rate))
        best, best_score = None, math.inf
        for d in range(n_designs):
            U = qmc.LatinHypercube(d=self.n_vars, seed=int(rng.integers(2 ** 31 - 1))).random(m)
            R = np.column_stack([axis.from_unit(U[:, j]) for j, axis in enumerate(self.axes)])
            seen = set(exclude)
            R = self._new(R[self.feasible(R)], seen)
            if len(R) < n:
                extra = self.sample(n - len(R), rng, exclude=seen)
                R = np.vstack([R, extra]) if len(extra) else R
            if len(R) > n:
                R = R[_pick_spread(self.embedding(R), n, E_fixed)]
            score = spacing_score(self.embedding(R), E_fixed)
            if best is None or len(R) > len(best) or (len(R) == len(best) and score < best_score):
                best, best_score = R, score
            progress.update(DRAWING_SHARE * (d + 1) / n_designs, 'hypercube {} of {}'.format(d + 1, n_designs))
        with progress.part(DRAWING_SHARE, 1.0, 'spreading the recipes out'):
            return self.spread_out(best, rng, existing, exclude)

    def spread_out(self, R, rng, existing=None, exclude=()):
        """Recipes ``R`` made less crowded, among themselves and against ``existing``, by swapping
        one variable's values between two recipes whenever that lowers ``spacing_score``.

        Every variable keeps exactly the values it had, so a Latin hypercube stays one and its
        even spread along each variable is untouched (no drift to the edges). A swap is skipped
        when a recipe would no longer fit the sample, or would equal an ``existing`` recipe, a
        recipe in ``exclude`` (keys) or another recipe of ``R``. Deterministic for a given ``rng``.
        """
        R = self._matrix(R).copy()
        n = len(R)
        if n < 2:
            return R
        existing = self._matrix(existing if existing is not None else np.empty((0, self.n_vars)))
        E = self.embedding(R)
        F = self.embedding(existing) if len(existing) else np.empty((0, E.shape[1]))
        blocks, start = [], 0                       # each variable's columns in the embedding
        for j, axis in enumerate(self.axes):
            width = axis.embedding(R[:1, j]).shape[1]
            blocks.append(slice(start, start + width))
            start += width
        drops = np.column_stack([axis.droplets(R[:, j]) for j, axis in enumerate(self.axes)])
        taken = set(exclude) | set(self.keys(existing))
        keys = self.keys(R)
        current = set(keys)
        T = _repulsion(E, E)
        np.fill_diagonal(T, 0.0)
        U = _repulsion(E, F)
        columns = [j for j in range(self.n_vars) if len(np.unique(R[:, j])) > 1]
        tries = min(MAX_SWAPS, SWAPS_PER_ENTRY * n * len(columns))
        for t in range(tries):
            if t % 256 == 0:
                progress.update(t / tries)
            j = columns[int(rng.integers(len(columns)))]
            a, b = (int(i) for i in rng.choice(n, size=2, replace=False))
            if R[a, j] == R[b, j]:
                continue
            if self.budget is not None:
                fits_a = drops[a].sum() - drops[a, j] + drops[b, j] <= self.budget
                fits_b = drops[b].sum() - drops[b, j] + drops[a, j] <= self.budget
                if not (fits_a and fits_b):
                    continue
            rows = R[[a, b]].copy()
            rows[0, j], rows[1, j] = R[b, j], R[a, j]
            new_keys = self.keys(rows)
            if any(k in current or k in taken for k in new_keys):
                continue
            pair = E[[a, b]].copy()
            pair[0, blocks[j]], pair[1, blocks[j]] = E[b, blocks[j]], E[a, blocks[j]]
            others = np.ones(n, dtype=bool)
            others[[a, b]] = False                  # the distance between a and b does not change
            before = T[a, others].sum() + T[b, others].sum() + U[a].sum() + U[b].sum()
            after_new = _repulsion(pair, E[others])
            after_old = _repulsion(pair, F)
            after = after_new.sum() + after_old.sum()
            if not after < before * (1.0 - 1e-12):
                continue
            R[[a, b]], E[[a, b]] = rows, pair
            drops[a, j], drops[b, j] = drops[b, j], drops[a, j]
            current.difference_update((keys[a], keys[b]))
            keys[a], keys[b] = new_keys
            current.update(new_keys)
            for row, i in ((0, a), (1, b)):
                T[i, others] = T[others, i] = after_new[row]
                U[i] = after_old[row]
        return R
