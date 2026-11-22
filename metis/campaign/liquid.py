"""Liquid handling: which concentrations a dispenser can make and the volume they take.

A dispenser adds whole droplets. With a stock of concentration ``S`` (in the variable's
own unit), droplets of ``d`` nL and a sample of ``V`` µL, one droplet adds
``S * d / (1000 * V)`` to the sample, so only multiples of that step can be pipetted. A
recipe fits when its droplets together are at most the pipettable volume ``P``; the rest
of ``P`` is topped up with the diluent. ``P`` is the whole sample unless part of every
sample is taken by liquids the dispenser does not add: with 1.75 µL of a 10 µL sample
taken, ``P`` = 8.25 µL. Concentrations are always per the whole sample ``V``.

The part the dispenser does not add (``R = V - P``) may already contain some of the
variables. ``reserved_concentrations`` gives their concentrations inside that liquid (its
own recipe, not what they reach in the sample). A variable then starts at
``b = C_R * R / V`` in every sample, and its pipettable values are ``b + k * step``.
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .variables import VariableError

DEFAULT_DROPLET_NL = 4.0
TOLERANCE = 1e-9
FEW_LEVELS = 3              # fewer pipettable values than this in a continuous range draws a warning
ROUNDING_NOTICE = 0.001     # a discrete step moved by more than 0.1% draws a warning


@dataclass(frozen=True)
class Issue:
    """A design problem: ``level`` "error" (blocks a round) or "warning", a message, and the variable."""
    level: str              # 'error' (blocks a round) or 'warning'
    message: str
    variable: str = None

    @property
    def blocking(self):
        """True for errors."""
        return self.level == 'error'


def _fmt(value):
    return '{:.4g}'.format(float(value))


def is_pipetted(variable):
    """Whether the dispenser adds this variable: a numeric one from its stock, unless it is held at
    a value without a stock (set by hand); a categorical one when it has a volume."""
    if variable.numeric:
        return not (variable.held and variable.stock is None)
    return variable.volume_ul > 0


@dataclass(frozen=True)
class LiquidHandling:
    """A dispenser setting: sample volume (uL), droplet size (nL, default 4), diluent name, the
    pipettable volume (uL; None: the whole sample) and ``reserved_concentrations``: for the
    part of each sample the dispenser does not add, the concentration of each variable inside
    that liquid (a dict ``{variable name: concentration}``, in the variable's unit).

            Validated on construction (positive numbers, a pipettable volume no larger than
            the sample, a droplet smaller than the pipettable volume, concentrations of 0 or
            more and only with a pipettable volume below the sample). A pipettable volume
            equal to the sample is stored as None; the concentrations as sorted (name, value)
            pairs, so the setting stays hashable.
    """
    sample_volume_ul: float
    droplet_nl: float = DEFAULT_DROPLET_NL
    diluent: str = 'Water'
    pipettable_volume_ul: float = None
    reserved_concentrations: tuple = None

    def __post_init__(self):
        for name, label in (('sample_volume_ul', 'The sample volume'), ('droplet_nl', 'The droplet size')):
            try:
                value = float(getattr(self, name))
            except (TypeError, ValueError):
                raise VariableError('{} must be a number.'.format(label)) from None
            if not (math.isfinite(value) and value > 0):
                raise VariableError('{} must be above 0.'.format(label))
            object.__setattr__(self, name, value)
        if self.droplet_nl > self.sample_volume_ul * 1000.0:
            raise VariableError('One droplet is larger than the sample.')
        if self.pipettable_volume_ul is not None:
            try:
                value = float(self.pipettable_volume_ul)
            except (TypeError, ValueError):
                raise VariableError('The pipettable volume must be a number.') from None
            if not (math.isfinite(value) and value > 0):
                raise VariableError('The pipettable volume must be above 0.')
            if value > self.sample_volume_ul * (1 + TOLERANCE):
                raise VariableError('The pipettable volume ({} µL) cannot be more than the sample volume ({} µL).'
                                    .format(_fmt(value), _fmt(self.sample_volume_ul)))
            object.__setattr__(self, 'pipettable_volume_ul',
                               None if value >= self.sample_volume_ul * (1 - TOLERANCE) else value)
            if self.droplet_nl > self.pipettable_ul * 1000.0:
                raise VariableError('One droplet is larger than the pipettable volume.')
        if self.reserved_concentrations is not None:
            object.__setattr__(self, 'reserved_concentrations', self._clean_concentrations())
        object.__setattr__(self, 'diluent', ' '.join(str(self.diluent or '').split()) or 'Water')

    def _clean_concentrations(self):
        """``reserved_concentrations`` checked and stored as sorted (name, value) pairs."""
        given = self.reserved_concentrations
        pairs = list(given.items() if isinstance(given, dict) else given)
        if self.pipettable_volume_ul is None:
            raise VariableError('Concentrations in the part of the sample the dispenser does not add need a '
                                'pipettable volume below the sample volume.')
        clean = {}
        for name, value in pairs:
            name = ' '.join(str(name).split())
            if name in clean:
                raise VariableError('{} is listed twice in the volume the dispenser does not add.'.format(name))
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = math.nan
            if not (math.isfinite(number) and number >= 0):
                raise VariableError('The concentration of {} in the {} µL the dispenser does not add must be a '
                                    'number of 0 or more (got {!r}).'.format(name, _fmt(self.reserved_ul), value))
            clean[name] = number
        return tuple(sorted(clean.items()))

    # ------------------------------------------------------------------ volumes
    @property
    def pipettable_ul(self):
        """Volume the dispenser fills in each sample (µL): the pipettable volume, or the whole sample."""
        return self.sample_volume_ul if self.pipettable_volume_ul is None else self.pipettable_volume_ul

    @property
    def reserved_ul(self):
        """Volume of each sample the dispenser does not fill (µL; 0 when it fills the whole sample)."""
        return self.sample_volume_ul - self.pipettable_ul

    def initial(self, variable):
        """Concentration of ``variable`` in each sample before dispensing: its concentration inside
        the volume the dispenser does not add, diluted into the whole sample (0 when not listed, and
        for a variable the dispenser does not add)."""
        if not self.reserved_concentrations or not (variable.numeric and is_pipetted(variable)):
            return 0.0
        inside = dict(self.reserved_concentrations).get(variable.name, 0.0)
        return inside * self.reserved_ul / self.sample_volume_ul

    @property
    def limit(self):
        """What a recipe must fit in, for messages: "the 10 µL sample" or "the 8.25 µL that can be
        pipetted into each 10 µL sample"."""
        if self.pipettable_volume_ul is None:
            return 'the {} µL sample'.format(_fmt(self.sample_volume_ul))
        return 'the {} µL that can be pipetted into each {} µL sample'.format(
            _fmt(self.pipettable_ul), _fmt(self.sample_volume_ul))

    # ------------------------------------------------------------------ droplets
    @property
    def budget(self):
        """Whole droplets the dispenser can add to one sample: components and diluent together."""
        return int(math.floor(self.pipettable_ul * 1000.0 / self.droplet_nl + TOLERANCE))

    def step(self, variable):
        """Concentration one droplet of the variable's stock adds to a sample (per the whole
        sample volume, also when only part of it is pipettable)."""
        if variable.stock is None:
            raise VariableError('Enter the stock concentration of {}.'.format(variable.name))
        return variable.stock * self.droplet_nl / (self.sample_volume_ul * 1000.0)

    def droplets(self, variable, values):
        """Nearest whole number of droplets for each concentration (on top of what is already in
        the sample; negative for a value below that)."""
        values = np.asarray(values, dtype=float) - self.initial(variable)
        return np.rint(values / self.step(variable)).astype(np.int64)

    def concentration(self, variable, droplets):
        """Concentration made by ``droplets`` droplets plus what is already in the sample, rounded
        to hide floating-point noise."""
        step = self.step(variable)
        decimals = max(0, 12 - int(math.floor(math.log10(step))))
        return np.round(self.initial(variable) + np.asarray(droplets, dtype=float) * step, decimals)

    def snap(self, variable, values):
        """Concentrations moved to the nearest whole number of droplets (0 droplets at least: nothing
        below what is already in the sample)."""
        return self.concentration(variable, np.maximum(self.droplets(variable, values), 0))

    def droplet_range(self, variable):
        """First and last droplet count inside a continuous variable's range (last < first: none).
        Values below what is already in the sample cannot be made, so the first count is at least 0."""
        step, start = self.step(variable), self.initial(variable)
        return (max(0, int(math.ceil((variable.low - start) / step - TOLERANCE))),
                int(math.floor((variable.high - start) / step + TOLERANCE)))

    def category_droplets(self, variable):
        """Droplets of a categorical variable's own liquid per sample."""
        return int(round(variable.volume_ul * 1000.0 / self.droplet_nl))

    def volume_ul(self, droplets):
        """Droplet counts as volumes in uL."""
        return np.asarray(droplets, dtype=float) * self.droplet_nl / 1000.0

    # ------------------------------------------------------------------ persistence
    def to_dict(self):
        """JSON-ready settings. The pipettable volume and the concentrations are only listed when
        they are set, so a workbook without them can still be read by versions that do not know them."""
        data = {'sample_volume_ul': self.sample_volume_ul, 'droplet_nl': self.droplet_nl, 'diluent': self.diluent}
        if self.pipettable_volume_ul is not None:
            data['pipettable_volume_ul'] = self.pipettable_volume_ul
        if self.reserved_concentrations is not None:
            data['reserved_concentrations'] = dict(self.reserved_concentrations)
        return data

    @classmethod
    def from_dict(cls, data):
        """Settings from ``to_dict`` output (None or empty: no liquid handling)."""
        return cls(**data) if data else None

    # ------------------------------------------------------------------ checks
    def _extremes(self, variable):
        """(fewest, most) droplets the variable can take per sample."""
        if variable.kind == 'categorical':
            k = self.category_droplets(variable)
            return k, k
        if variable.held:
            k = int(self.droplets(variable, [variable.held_at])[0])
            return k, k
        if variable.kind == 'continuous':
            return self.droplet_range(variable)
        k = self.droplets(variable, variable.levels)
        return int(k.min()), int(k.max())

    def _check_numeric(self, v):
        unit = ' ' + v.unit if v.unit else ''
        if v.stock is None:
            return [Issue('error', 'Enter the stock concentration of {}.'.format(v.name), v.name)]
        if (v.held_at if v.held else v.low) < 0:
            return [Issue('error', '{}: a concentration cannot be negative when it is pipetted.'.format(v.name), v.name)]
        step, start, issues = self.step(v), self.initial(v), []
        margin = TOLERANCE * max(1.0, start)
        already = '{}{} is already in each sample (from the {} µL the dispenser does not add)'.format(
            _fmt(start), unit, _fmt(self.reserved_ul))
        if v.held:
            return self._check_held(v, unit, step, start, margin, already)
        if start > 0 and v.high < start - margin:
            return [Issue('error', '{}: {}, more than the maximum ({}{}). Raise the maximum.'.format(
                v.name, already, _fmt(v.high), unit), v.name)]
        if v.high > (start + v.stock) * (1 + TOLERANCE):
            reach = ('the stock concentration ({}{})'.format(_fmt(v.stock), unit) if start == 0 else
                     'the stock concentration plus what is already in each sample ({}{})'.format(
                         _fmt(start + v.stock), unit))
            return [Issue('error', '{}: the maximum ({}{}) is above {}, so no volume of stock can reach it. Use a more '
                          'concentrated stock or lower the maximum.'.format(v.name, _fmt(v.high), unit, reach), v.name)]
        if v.kind == 'continuous':
            if v.low < start - margin:
                issues.append(Issue('warning', '{}: {}, so its values start there instead of at the minimum ({}{}).'
                                    .format(v.name, already, _fmt(v.low), unit), v.name))
            first, last = self.droplet_range(v)
            if last < first:
                issues.append(Issue('error', '{}: one droplet ({} nL) already adds {}{}, so nothing between {} and {} '
                                    'can be pipetted{}. Use a more dilute stock or widen the range.'.format(
                                        v.name, _fmt(self.droplet_nl), _fmt(step), unit, _fmt(v.low), _fmt(v.high),
                                        ' on top of the {}{} already in each sample'.format(_fmt(start), unit)
                                        if start > 0 else ''), v.name))
            elif last - first + 1 < FEW_LEVELS:
                issues.append(Issue('warning', '{}: only {} pipettable value(s) between {} and {}{} (one droplet adds '
                                    '{}). Use a more dilute stock for finer steps.'.format(
                                        v.name, last - first + 1, _fmt(v.low), _fmt(v.high), unit, _fmt(step)), v.name))
            return issues
        levels = np.asarray(v.levels, dtype=float)
        below = levels[levels < start - margin]
        if len(below):
            return [Issue('error', '{}: the step {}{} cannot be made: {}. Raise or remove that step.'.format(
                v.name, _fmt(below[0]), unit, already), v.name)]
        k = self.droplets(v, levels)
        lost = levels[(k == 0) & (levels > start + margin)]
        if len(lost):
            return [Issue('error', '{}: the step {}{} is less than half a droplet{} (one droplet adds {}{}), so it '
                          'would become {}{}. Use a more dilute stock.'.format(
                              v.name, _fmt(lost[0]), unit,
                              ' above the {}{} already in each sample'.format(_fmt(start), unit) if start > 0 else '',
                              _fmt(step), unit, _fmt(start), '' if start == 0 else unit), v.name)]
        if len(np.unique(k)) < len(k):
            same = levels[np.flatnonzero(np.diff(k) == 0)[0]:][:2]
            return [Issue('error', '{}: the steps {} and {}{} would be the same number of droplets (one droplet adds '
                          '{}{}). Use a more dilute stock or move the steps apart.'.format(
                              v.name, _fmt(same[0]), _fmt(same[1]), unit, _fmt(step), unit), v.name)]
        snapped = self.concentration(v, k)
        moved = np.abs(snapped - levels) > ROUNDING_NOTICE * np.abs(levels)
        if moved.any():
            changes = ', '.join('{} -> {}'.format(_fmt(a), _fmt(b)) for a, b in
                                list(zip(levels[moved], snapped[moved]))[:5])
            issues.append(Issue('warning', '{}: steps are rounded to whole droplets ({}{}).'.format(
                v.name, changes, unit), v.name))
        return issues

    def _check_held(self, v, unit, step, start, margin, already):
        """A pipetted variable held at one value: only that value has to be pipettable."""
        value = v.held_at
        if value < start - margin:
            return [Issue('error', '{}: it is held at {}{}, which cannot be made: {}.'.format(
                v.name, _fmt(value), unit, already), v.name)]
        if value > (start + v.stock) * (1 + TOLERANCE):
            return [Issue('error', '{}: it is held at {}{}, above what the stock ({}{}) can reach. Use a more '
                          'concentrated stock.'.format(v.name, _fmt(value), unit, _fmt(v.stock), unit), v.name)]
        k = int(self.droplets(v, [value])[0])
        if k == 0 and value > start + margin:
            return [Issue('error', '{}: it is held at {}{}, less than half a droplet (one droplet adds {}{}). Use a '
                          'more dilute stock.'.format(v.name, _fmt(value), unit, _fmt(step), unit), v.name)]
        snapped = float(self.concentration(v, [k])[0])
        if abs(snapped - value) > ROUNDING_NOTICE * abs(value):
            return [Issue('warning', '{}: the value it is held at is rounded to whole droplets ({} -> {}{}).'.format(
                v.name, _fmt(value), _fmt(snapped), unit), v.name)]
        return []

    def check(self, variables):
        """Problems with pipetting these variables: errors block a round, warnings do not."""
        issues, extremes = [], {}
        if self.reserved_ul > 0:
            known = dict(self.reserved_concentrations or ())
            numeric = [v.name for v in variables if v.numeric and is_pipetted(v)]
            missing = [name for name in numeric if name not in known]
            if missing:
                return [Issue('error', 'Part of each sample ({} µL) is not added by the dispenser: give the '
                              'concentration of every numeric variable inside it (0 if it has none). Missing: {}.'
                              .format(_fmt(self.reserved_ul), ', '.join(missing)))]
            unknown = [name for name in known if name not in numeric]
            if unknown:
                issues.append(Issue('warning', 'The {} µL the dispenser does not add lists {}, which {} not a pipetted '
                                    'numeric variable: {} concentration is not used.'.format(
                                        _fmt(self.reserved_ul), ', '.join(unknown),
                                        'is' if len(unknown) == 1 else 'are', 'its' if len(unknown) == 1 else 'their')))
        for v in variables:
            if v.numeric and not is_pipetted(v):
                continue                        # held at a value and set by hand: nothing to pipette
            if v.numeric:
                found = self._check_numeric(v)
                issues += found
                if not any(i.blocking for i in found):
                    extremes[v.name] = self._extremes(v)
            elif v.volume_ul > 0:
                k = self.category_droplets(v)
                if k == 0:
                    issues.append(Issue('error', '{}: {} µL is less than half a droplet.'.format(
                        v.name, _fmt(v.volume_ul)), v.name))
                    continue
                if abs(k * self.droplet_nl / 1000.0 - v.volume_ul) > 1e-9:
                    issues.append(Issue('warning', '{}: the volume is rounded to whole droplets ({} µL).'.format(
                        v.name, _fmt(k * self.droplet_nl / 1000.0)), v.name))
                extremes[v.name] = (k, k)
        if any(i.blocking for i in issues) or not extremes:
            return issues
        least = sum(lo for lo, _ in extremes.values())
        most = sum(hi for _, hi in extremes.values())
        if least > self.budget:
            # A larger sample does not help: the volumes a concentration needs grow with the sample.
            issues.append(Issue('error', 'Even at their lowest values the components need {} µL together, more than '
                                '{}. Use more concentrated stocks{} lower the minimums.'.format(
                                    _fmt(self.volume_ul(least)), self.limit,
                                    ' or' if self.pipettable_volume_ul is None else ', make more of each sample '
                                    'pipettable or')))
        elif most > self.budget:
            top = sorted(extremes.items(), key=lambda item: -item[1][1])[:5]
            listing = ', '.join('{} ({} µL)'.format(name, _fmt(self.volume_ul(hi))) for name, (_, hi) in top)
            issues.append(Issue('warning', 'At their maximum values the components need {} µL together, more than '
                                '{}, so the highest values cannot all be combined (recipes that do not fit are never '
                                'proposed). To make room, lower the maximum or raise the stock concentration of the '
                                'largest volumes: {}.'.format(_fmt(self.volume_ul(most)), self.limit, listing)))
        return issues

    def summary(self, variables):
        """One row per pipetted variable: the droplet step, how many values it allows and the volumes
        (with concentrations for the part the dispenser does not add, also what is already in the sample)."""
        rows = []
        for v in variables:
            if v.numeric:
                if v.stock is None or v.low < 0:
                    continue
                first, last = self._extremes(v)
                count = 1 if v.held else max(last - first + 1, 0) if v.kind == 'continuous' else len(v.levels)
                rows.append({'Variable': v.label, 'Stock': v.stock, 'Already in the sample': self.initial(v),
                             'One droplet adds': self.step(v), 'Pipettable values': count,
                             'Volume at minimum (µL)': float(self.volume_ul(max(first, 0))),
                             'Volume at maximum (µL)': float(self.volume_ul(max(last, 0)))})
            elif v.volume_ul > 0:
                k = self.category_droplets(v)
                rows.append({'Variable': v.label, 'Stock': np.nan, 'Already in the sample': np.nan,
                             'One droplet adds': np.nan, 'Pipettable values': len(v.categories),
                             'Volume at minimum (µL)': float(self.volume_ul(k)),
                             'Volume at maximum (µL)': float(self.volume_ul(k))})
        columns = ['Variable', 'Stock'] + (['Already in the sample'] if self.reserved_concentrations else []) + [
            'One droplet adds', 'Pipettable values', 'Volume at minimum (µL)', 'Volume at maximum (µL)']
        return pd.DataFrame(rows, columns=columns)
