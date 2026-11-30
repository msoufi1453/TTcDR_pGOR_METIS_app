"""Day 0 data: measurements that exist before a campaign starts.

A table with one column per variable and one for the measured value. Every measurement
is a row; replicates of a recipe are rows with the same recipe and their own value. Or a
row holds the mean of a recipe's replicates, with their standard deviation and number in
two more columns (``detail_columns`` finds them by name).

The same file format, without the measured value and with one row, gives the
concentrations inside the part of each sample the dispenser does not add
(``concentrations_template`` and ``read_concentrations``).
"""
import collections
import csv
import io
import math
import re

import numpy as np
import pandas as pd

from . import columns as col
from .campaign import as_number
from .liquid import is_pipetted
from .space import clean_category
from .variables import MAX_LEVELS, Categorical, Continuous, Discrete, VariableError

MAX_DISCRETE = 10           # a numeric column with at most this many distinct values is read as discrete
_HEADER = re.compile(r'^(?P<name>.*\S)\s*\((?P<unit>[^()]*)\)$')
SD_NAMES = ('standard deviation', 'sd', 'std', 'stdev', 'std dev', 'st dev', 'stddev')      # alone, or after or
N_NAMES = ('number of replicates', 'replicates', 'no of replicates', 'n replicates')         # before the result's name


def read_table(source, name=None):
    """A CSV (comma, semicolon or tab separated) or Excel file as a table of text and numbers.
    ``source``: bytes, a path or a file object; ``name`` tells the format when it is not a path."""
    label = str(name or getattr(source, 'name', source)).lower()
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    if label.endswith(('.xlsx', '.xlsm', '.xls')):
        frame = pd.read_excel(source)
    else:
        frame = pd.read_csv(source, sep=None, engine='python', encoding='utf-8-sig', skip_blank_lines=True)
    frame.columns = [str(c).strip() for c in frame.columns]
    frame = frame.loc[:, [not c.startswith('Unnamed:') for c in frame.columns]]
    return frame.dropna(how='all').reset_index(drop=True)


def split_header(header):
    """``'Mg-glutamate (mM)'`` -> ``('Mg-glutamate', 'mM')``; no brackets, no unit."""
    match = _HEADER.match(str(header).strip())
    return (match['name'], match['unit'].strip()) if match else (str(header).strip(), '')


def _column_numbers(values):
    """The column as floats, or None when a filled cell is not a number."""
    numbers = []
    for value in values:
        try:
            number = as_number(value)
        except (TypeError, ValueError):
            return None
        if number is not None:
            numbers.append(number)
    return numbers


def typical_value(values, numeric):
    """The value a column usually has: the median of its numbers (``numeric``), else its most common
    entry. None when it has no value. Used as the starting value of a variable that is held."""
    if numeric:
        numbers = _column_numbers(values)
        return float(np.median(numbers)) if numbers else None
    texts = [t for t in (clean_category(v) for v in values) if t]
    return collections.Counter(texts).most_common(1)[0][0] if texts else None


def numeric_columns(frame):
    """Columns whose filled cells are all numbers: the candidates for the measured value."""
    return [c for c in frame.columns if _column_numbers(frame[c])]


def _words(header):
    """A header as lower-case words, without its unit: ``'Std. Dev. (a.u.)'`` -> ``'std dev'``."""
    return ' '.join(re.sub(r'[^0-9a-z]+', ' ', split_header(header)[0].lower()).split())


def _named(header, names):
    """True when the header is one of ``names``, or one of them before or after other words
    (the result's name: "sfGFP SD", "SD sfGFP")."""
    words = _words(header)
    return any(words == name or words.endswith(' ' + name) or words.startswith(name + ' ') for name in names)


def detail_columns(frame, target=None):
    """``(sd, replicates)``: the columns that look like the standard deviation and the number of
    replicates behind each result, or None. Known by their names ("Standard deviation", "SD",
    "sfGFP SD", "Number of replicates", "Replicates", ...; not "Replicate" or "n", which are
    often something else) and their numbers (0 or more; whole numbers of at least 1)."""
    sd = replicates = None
    for column in frame.columns:
        numbers = _column_numbers(frame[column]) if column != target else None
        if not numbers:
            continue
        if sd is None and _named(column, SD_NAMES) and min(numbers) >= 0:
            sd = column
        elif replicates is None and _named(column, N_NAMES) and all(x >= 1 and x == int(x) for x in numbers):
            replicates = column
    return sd, replicates


def infer_variables(frame, target, ignore=()):
    """A first guess of the variables behind a day 0 table, for the user to adjust.

    Numeric columns with at most 10 distinct values become discrete (those values as
    steps), other numeric columns continuous (from their smallest to their largest value);
    text columns become categorical. ``target`` and the columns in ``ignore`` (the standard
    deviation and number of replicates, say) are not variables. Returns ``(variables,
    skipped)``; ``skipped`` lists columns that look like identifiers or notes (a different
    text in every row, or more than 100 different texts) with the reason.
    """
    variables, skipped = [], []
    for column in frame.columns:
        if column == target or column in set(ignore):
            continue
        name, unit = split_header(column)
        numbers = _column_numbers(frame[column])
        if numbers is not None:
            distinct = sorted(set(numbers))
            if not distinct:
                skipped.append((column, 'it is empty'))
            elif len(distinct) <= MAX_DISCRETE:
                variables.append(Discrete(name, distinct, unit=unit))
            else:
                variables.append(Continuous(name, distinct[0], distinct[-1], unit=unit))
            continue
        texts = [t for t in (clean_category(v) for v in frame[column]) if t]
        categories = list(dict.fromkeys(texts))
        if len(categories) > MAX_LEVELS:
            skipped.append((column, 'it has more than {} different texts'.format(MAX_LEVELS)))
        elif len(categories) > 1 and len(categories) == len(texts):
            skipped.append((column, 'every row has a different text'))
        else:
            variables.append(Categorical(name, categories))
    return variables, skipped


def _example(variable, k):
    if variable.kind == 'continuous':
        return (variable.low, variable.high)[k % 2]
    values = variable.levels if variable.kind == 'discrete' else variable.categories
    return values[k % len(values)]


def template(variables=(), target='Result'):
    """A CSV showing what day 0 data looks like: a header and example rows. ``target``: the
    measured value, or a list of them. Two rows are a replicate pair (the same recipe measured
    twice, a row each) and one is the mean of three replicates, with their standard deviation
    and number in the last columns, which stay empty in the rows of single measurements. With
    a paired variable, the first recipe is shown with each of its categories. With no
    variables defined yet, two made-up ones show the layout."""
    variables = list(variables) or [Continuous('Mg-glutamate', 0, 10, unit='mM'),
                                    Categorical('Promoter', ['T7', 'T3'])]
    measurements = [target or 'Result'] if isinstance(target, str) or target is None else list(target)
    paired = next((v for v in variables if getattr(v, 'paired', False)), None)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow([v.label for v in variables] + col.result_columns(measurements))
    if paired is None:
        examples = [(0, None, 1.0, '', ''), (0, None, 1.1, '', ''), (1, None, 2.0, 0.15, 3)]
    else:
        examples = [(0, c, 1.0 + 0.5 * i, '', '') for i, c in enumerate(paired.categories)]
        examples += [(0, paired.categories[0], 1.1, '', ''), (1, paired.categories[0], 2.0, 0.15, 3)]
    for k, category, result, sd, n in examples:
        recipe = [category if v is paired else _example(v, k) for v in variables]
        results = [x for j in range(len(measurements)) for x in (result + j, sd)] + [n]
        writer.writerow(['{:g}'.format(x) if not isinstance(x, str) else x for x in recipe] + results)
    return buffer.getvalue()


def sd_column(frame, measurement, alone=True):
    """The column that looks like the standard deviation of ``measurement``: called "<name> SD"
    or "SD <name>" (also std, stdev, standard deviation, ...), or, when it is the only measured
    value (``alone``), just "SD" or "Standard deviation". Its numbers must be 0 or more. None if
    there is none."""
    name = _words(measurement)
    for column in frame.columns:
        if column == measurement:
            continue
        words = _words(column)
        if not any(words in (name + ' ' + sd, sd + ' ' + name) or (alone and words == sd) for sd in SD_NAMES):
            continue
        numbers = _column_numbers(frame[column])
        if numbers and min(numbers) >= 0:
            return column
    return None


# --------------------------------------------------------------------------- the part not pipetted
def concentrations_template(variables=()):
    """A CSV for the concentrations inside the part of each sample the dispenser does not add:
    the day 0 header of the numeric variables the dispenser adds (no measured value; categories
    have no concentration; a held variable set by hand is left out) and one empty row to fill in.
    Without such variables yet, a made-up one shows the layout."""
    numeric = [v for v in variables if v.numeric and is_pipetted(v)] or [Continuous('Mg-glutamate', 0, 10, unit='mM')]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator='\n')
    writer.writerow([v.label for v in numeric])
    writer.writerow([''] * len(numeric))
    return buffer.getvalue()


def read_concentrations(frame, variables):
    """The concentration of every pipetted numeric variable inside the part of each sample the
    dispenser does not add, from a table in the format of ``concentrations_template`` (read with
    ``read_table``): exactly one row, a number of 0 or more for each such variable, and the
    variable's unit if the header gives one. Returns ``(concentrations, ignored)``:
    ``{variable name: value}`` and the other columns. Raises ``VariableError`` with the reason."""
    if len(frame) != 1:
        raise VariableError('the file needs exactly one row of concentrations below the header, not {}.'.format(
            len(frame)))
    columns = {}
    for column in frame.columns:
        name, unit = split_header(column)
        name = ' '.join(name.split())
        if name in columns:
            raise VariableError('two columns are called "{}".'.format(name))
        columns[name] = (column, unit)
    numeric = [v for v in variables if v.numeric and is_pipetted(v)]
    missing = [v.label for v in numeric if v.name not in columns]
    if missing:
        raise VariableError('there is no column for {}. Download the template again for the variables as they are '
                            'now.'.format(', '.join(missing)))
    concentrations = {}
    for v in numeric:
        column, unit = columns[v.name]
        if unit and unit != v.unit:
            raise VariableError('{} is in {} in the file but in {} in the variables.'.format(
                v.name, unit, v.unit or 'no unit'))
        value = frame[column].iloc[0]
        try:
            number = as_number(value)
        except (TypeError, ValueError):
            raise VariableError('{}: "{}" is not a number.'.format(v.name, value)) from None
        if number is None:
            raise VariableError('{} has no value: enter 0 if that liquid contains none of it.'.format(v.name))
        if not (math.isfinite(number) and number >= 0):
            raise VariableError('{}: a concentration cannot be negative.'.format(v.name))
        concentrations[v.name] = number
    names = {v.name for v in numeric}
    return concentrations, [column for name, (column, _) in columns.items() if name not in names]
