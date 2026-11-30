"""Variables of a campaign: what a recipe can change.

* ``Continuous``: any value between ``low`` and ``high``.
* ``Discrete``: one of up to 100 numeric ``levels``. One level makes a fixed component.
* ``Categorical``: one of up to 100 named ``categories`` (a strain, a promoter, ...).

Numeric variables carry a ``unit`` (free text; it only has to stay the same from round to
round) and, for liquid handling, the ``stock`` concentration in that unit.

Any variable can be held at one value (``held_at``): for one that cannot be changed
reliably, such as an extract batch or a temperature. New recipes all keep that value, so
the candidate recipes, the Latin hypercube and hill-climbing leave it alone, while the
model still learns from the values it had in the data. A held numeric variable needs a
stock only if the dispenser adds it.

A categorical variable can be *paired* (``paired=True``): every recipe is then made once with
each of its categories, in separate samples, for example with an active and with an inactive
plasmid. The objective can then compare them (``metis.campaign.objective``). At most one
variable is paired.
"""
import math
from dataclasses import dataclass
from typing import ClassVar

from . import columns

MAX_LEVELS = 100


class VariableError(ValueError):
    """A problem with a variable or with the set of variables that the user can fix."""


def _name(value):
    name = ' '.join(str('' if value is None else value).split())
    if not name:
        raise VariableError('Every variable needs a name.')
    return name


def _number(value, what):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise VariableError('{} must be a number (got {!r}).'.format(what, value)) from None
    if not math.isfinite(number):
        raise VariableError('{} must be a finite number.'.format(what))
    return number


def _stock(value, name):
    if value is None:
        return None
    stock = _number(value, 'The stock concentration of {}'.format(name))
    if stock <= 0:
        raise VariableError('The stock concentration of {} must be above 0.'.format(name))
    return stock


def _set(obj, **values):
    for key, value in values.items():
        object.__setattr__(obj, key, value)


def _held_number(value, name):
    """``held_at`` of a numeric variable: None, or a finite number."""
    return None if value is None else _number(value, 'The value of {} in new recipes'.format(name))


def _with_held(data, held_at):
    """``to_dict`` output, with ``held_at`` only when it is set (older versions can still read it)."""
    if held_at is not None:
        data['held_at'] = held_at
    return data


@dataclass(frozen=True)
class Continuous:
    """Any value between ``low`` and ``high`` (whole droplets only, when pipetted); with
    ``held_at``, every new recipe keeps that value."""
    name: str
    low: float
    high: float
    unit: str = ''
    stock: float = None
    held_at: float = None
    kind: ClassVar[str] = 'continuous'
    numeric: ClassVar[bool] = True

    def __post_init__(self):
        name = _name(self.name)
        low = _number(self.low, 'The minimum of {}'.format(name))
        high = _number(self.high, 'The maximum of {}'.format(name))
        if not low < high:
            raise VariableError('The minimum of {} must be below its maximum.'.format(name))
        _set(self, name=name, low=low, high=high, unit=str(self.unit or '').strip(), stock=_stock(self.stock, name),
             held_at=_held_number(self.held_at, name))

    @property
    def label(self):
        """``"name (unit)"``, or the name when there is no unit: the column header in files."""
        return '{} ({})'.format(self.name, self.unit) if self.unit else self.name

    @property
    def held(self):
        """True when new recipes keep one value (``held_at``)."""
        return self.held_at is not None

    @property
    def varies(self):
        """True unless the variable is held at one value."""
        return not self.held

    def to_dict(self):
        """JSON-ready description (``from_dict`` reverses it)."""
        return _with_held({'type': self.kind, 'name': self.name, 'low': self.low, 'high': self.high,
                           'unit': self.unit, 'stock': self.stock}, self.held_at)


@dataclass(frozen=True)
class Discrete:
    """One of 1 to 100 numeric ``levels`` (sorted on construction). One level: a fixed component.
    With ``held_at``, every new recipe keeps that value (it need not be one of the levels)."""
    name: str
    levels: tuple
    unit: str = ''
    stock: float = None
    held_at: float = None
    kind: ClassVar[str] = 'discrete'
    numeric: ClassVar[bool] = True

    def __post_init__(self):
        name = _name(self.name)
        try:
            raw = list(self.levels)
        except TypeError:
            raise VariableError('{} needs a list of levels.'.format(name)) from None
        levels = [_number(v, 'Every step of {}'.format(name)) for v in raw]
        if not 1 <= len(levels) <= MAX_LEVELS:
            raise VariableError('{} needs between 1 and {} steps.'.format(name, MAX_LEVELS))
        if len(set(levels)) != len(levels):
            raise VariableError('{} lists the same step twice.'.format(name))
        _set(self, name=name, levels=tuple(sorted(levels)), unit=str(self.unit or '').strip(),
             stock=_stock(self.stock, name), held_at=_held_number(self.held_at, name))

    @property
    def label(self):
        """``"name (unit)"``, or the name when there is no unit."""
        return '{} ({})'.format(self.name, self.unit) if self.unit else self.name

    @property
    def low(self):
        """The lowest step."""
        return self.levels[0]

    @property
    def high(self):
        """The highest step."""
        return self.levels[-1]

    @property
    def held(self):
        """True when new recipes keep one value (``held_at``)."""
        return self.held_at is not None

    @property
    def varies(self):
        """True when there is more than one step and the variable is not held."""
        return len(self.levels) > 1 and not self.held

    def to_dict(self):
        """JSON-ready description."""
        return _with_held({'type': self.kind, 'name': self.name, 'levels': list(self.levels), 'unit': self.unit,
                           'stock': self.stock}, self.held_at)


@dataclass(frozen=True)
class Categorical:
    """``volume_ul``: with liquid handling, the volume dispensed per sample of the chosen
    category's own liquid. 0 means the category is not pipetted (set by hand). With
    ``held_at`` (one of the categories), every new recipe keeps that category. With
    ``paired``, every recipe is made once with each category (at least two)."""
    name: str
    categories: tuple
    volume_ul: float = 0.0
    held_at: str = None
    paired: bool = False
    kind: ClassVar[str] = 'categorical'
    numeric: ClassVar[bool] = False

    def __post_init__(self):
        name = _name(self.name)
        if isinstance(self.categories, str):
            raise VariableError('{} needs a list of categories.'.format(name))
        try:
            raw = list(self.categories)
        except TypeError:
            raise VariableError('{} needs a list of categories.'.format(name)) from None
        categories = [' '.join(str('' if c is None else c).split()) for c in raw]
        if not 1 <= len(categories) <= MAX_LEVELS:
            raise VariableError('{} needs between 1 and {} categories.'.format(name, MAX_LEVELS))
        if any(not c for c in categories):
            raise VariableError('Every category of {} needs a name.'.format(name))
        if len(set(categories)) != len(categories):
            raise VariableError('{} lists the same category twice.'.format(name))
        volume = _number(0.0 if self.volume_ul is None else self.volume_ul, 'The volume of {}'.format(name))
        if volume < 0:
            raise VariableError('The volume of {} cannot be negative.'.format(name))
        held = None if self.held_at is None else ' '.join(str(self.held_at).split())
        if held is not None and held not in categories:
            raise VariableError('{} is held at "{}", which is not one of its categories: add it to them.'.format(
                name, held))
        paired = bool(self.paired)
        if paired and held is not None:
            raise VariableError('{} cannot be both held at one category and made with every category.'.format(name))
        if paired and len(categories) < 2:
            raise VariableError('{} is made with every category, so it needs at least two.'.format(name))
        _set(self, name=name, categories=tuple(categories), volume_ul=volume, held_at=held, paired=paired)

    unit = ''
    stock = None

    @property
    def label(self):
        """The name (categories have no unit)."""
        return self.name

    @property
    def held(self):
        """True when new recipes keep one category (``held_at``)."""
        return self.held_at is not None

    @property
    def varies(self):
        """True when new recipes choose among its categories: more than one, not held and not
        paired (a paired variable is not chosen: every recipe is made with each category)."""
        return len(self.categories) > 1 and not self.held and not self.paired

    def to_dict(self):
        """JSON-ready description (``paired`` only when set)."""
        data = _with_held({'type': self.kind, 'name': self.name, 'categories': list(self.categories),
                           'volume_ul': self.volume_ul}, self.held_at)
        if self.paired:
            data['paired'] = True
        return data


KINDS = {cls.kind: cls for cls in (Continuous, Discrete, Categorical)}


def from_dict(data):
    """A variable from ``to_dict`` output (``type`` picks the class)."""
    data = dict(data)
    kind = data.pop('type', None)
    if kind not in KINDS:
        raise VariableError('Unknown variable type {!r}.'.format(kind))
    return KINDS[kind](**data)


def paired_variable(variables):
    """The paired variable (every recipe is made with each of its categories), or None."""
    return next((v for v in variables if getattr(v, 'paired', False)), None)


def check_variables(variables, target, max_variables=None):
    """Raise ``VariableError`` unless the variables form a usable design. ``target``: the name of
    the measured value, or a list of every name the data table uses for results (measurements,
    the objective, its inputs), which no variable may take."""
    variables = list(variables)
    if not variables:
        raise VariableError('Add at least one variable.')
    if max_variables is not None and len(variables) > max_variables:
        raise VariableError('{} variables, but this model takes at most {:,}.'.format(len(variables), max_variables))
    targets = [target] if isinstance(target, str) or target is None else list(target)
    targets = [' '.join(str(t or '').split()) for t in targets]
    if not targets or not all(targets):
        raise VariableError('Name the value you measure (the result to maximise).')
    taken = {n.lower() for n in columns.BOOKKEEPING + columns.RESULT_DETAILS + (columns.LOW, columns.HIGH)}
    for name in targets:
        if name.lower() in taken:
            raise VariableError('"{}" is the name of another column of the data table; give the measured value '
                                'another name.'.format(name))
    reserved = set().union(*(columns.reserved(name) for name in targets))
    paired = [v for v in variables if getattr(v, 'paired', False)]
    if len(paired) > 1:
        raise VariableError('Only one variable can be made with every category: {} and {} both are.'.format(
            paired[0].name, paired[1].name))
    taken, labels = {}, {}
    for variable in variables:
        key = variable.name.lower()
        if key in reserved:
            raise VariableError('"{}" is used for a column of the data table; choose another name.'.format(
                variable.name))
        if key in taken:
            raise VariableError('Two variables are called "{}".'.format(variable.name))
        if variable.label.lower() in labels or variable.label.lower() in taken or key in labels:
            raise VariableError('"{}" would be confused with another variable; rename one of them.'.format(
                variable.label))
        taken[key] = variable
        labels[variable.label.lower()] = variable
    if not any(v.varies for v in variables):
        raise VariableError('At least one variable needs more than one possible value in new recipes (a held '
                            'variable keeps one).')
    return variables
