"""Results given as a mean with its standard deviation and number of replicates.

A row of results is one measurement, or the mean of several: its ``Number of replicates``
says how many (empty means one) and its ``Standard deviation`` how much they scattered
(the sample standard deviation, with n - 1 in the denominator, as Excel's STDEV.S).
Replicates in rows of their own and such summary rows can be mixed.

* ``summarise``: one mean, standard deviation and number of replicates per recipe, from
  all its rows (pooled: a summary row counts as its replicates).
* ``expand``: the model learns from single measurements, so a summary row reaches it as
  that many values, evenly spread, whose mean and standard deviation are exactly the given
  ones. A recipe measured three times then weighs the same and shows the same scatter
  whether its replicates were typed one by one or summarised.
"""
import math

import numpy as np
import pandas as pd

MAX_PER_ROW = 1000          # most replicates one row may stand for


def offsets(n):
    """``n`` evenly spaced numbers with mean 0 and sample standard deviation 1 (``[0]`` for one)."""
    n = int(n)
    if n < 2:
        return np.zeros(max(n, 0))
    steps = np.arange(n) - (n - 1) / 2.0
    return steps * math.sqrt(12.0 / (n * (n + 1)))


def counts(replicates):
    """Number of replicates per row as whole numbers: an empty cell (NaN) is one measurement."""
    replicates = np.asarray(replicates, dtype=float)
    return np.where(np.isnan(replicates), 1, replicates).astype(np.int64)


def expand(values, sds, replicates):
    """``(rows, y)``: row ``i`` repeated once per replicate, and the values of those replicates
    (``values[i]`` itself for a single measurement)."""
    values, sds, n = np.asarray(values, dtype=float), np.asarray(sds, dtype=float), counts(replicates)
    rows = np.repeat(np.arange(len(values)), n)
    y = [np.full(1, v) if k == 1 else v + (0.0 if np.isnan(s) else s) * offsets(k)
         for v, s, k in zip(values, sds, n)]
    return rows, (np.concatenate(y) if y else np.empty(0))


def summarise(groups, values, sds, replicates):
    """Per group (a Sample ID, say): ``n`` measurements, their ``mean`` and their ``sd`` (NaN below
    two). The rows of a group are each the mean of ``replicates`` measurements with standard
    deviation ``sds``; they are pooled as if every measurement had its own row. A DataFrame
    indexed by group, in sorted order."""
    values, sds, n = np.asarray(values, dtype=float), np.asarray(sds, dtype=float), counts(replicates)
    groups = np.asarray(groups)
    if not len(values):
        return pd.DataFrame({'n': pd.Series(dtype=np.int64), 'mean': pd.Series(dtype=float),
                             'sd': pd.Series(dtype=float)})
    frame = pd.DataFrame({'n': n, 'sum': n * values, 'within': np.where(n > 1, (n - 1) * np.nan_to_num(sds) ** 2, 0.0)})
    grouped = frame.groupby(groups, sort=True)
    total = grouped['n'].sum()
    mean = grouped['sum'].sum() / total
    between = pd.Series(n * (values - mean.reindex(groups).to_numpy()) ** 2).groupby(groups, sort=True).sum()
    squares = (grouped['within'].sum() + between.reindex(total.index)).clip(lower=0.0)
    sd = np.sqrt(squares / (total - 1).where(total >= 2))
    return pd.DataFrame({'n': total.astype(np.int64), 'mean': mean, 'sd': sd})


def combine(values, sds, replicates):
    """``(n, mean, sd)`` of the measurements behind the rows of one recipe (see ``summarise``)."""
    if not len(np.asarray(values)):
        return 0, math.nan, math.nan
    row = summarise(np.zeros(len(np.asarray(values)), dtype=int), values, sds, replicates).iloc[0]
    return int(row['n']), float(row['mean']), float(row['sd'])
