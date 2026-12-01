"""From a round's recipes to a pipetting sheet and an iDOT protocol.

The sheet has the layout of ``iDOT_pipetting_sheet.csv`` in
https://github.com/msoufi1453/idot-protocol-builder: a header row of wells (``1A`` is
column 1, row A), then one row per liquid with the volume for each well in µL. Wells fill
column by column (1A, 1B, ... 1H, 2A, ...), 96 per plate, one well per measurement, in
the order of the Experiments sheet. The diluent tops every well up to the pipettable
volume: the whole sample, unless part of it is taken by liquids the dispenser does not add.
A TTcDR campaign gets the lab's plate instead (``ttcdr_plan``): one well per sample down columns
1, 4, 7 and 10, the positive control in 1A and 1B, and the plasmid DNA from two tubes.

The protocol file is built by that repository's ``idot_builder`` (copied to
``metis.idot``), which re-reads and verifies the file before handing it over.
"""
import csv
import io
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from ..idot import idot_builder
from . import columns
from .liquid import is_pipetted
from .variables import VariableError

ROWS = 'ABCDEFGH'
WELLS = ['{}{}'.format(column, row) for column in range(1, 13) for row in ROWS]     # 1A, 1B, ..., 1H, 2A, ...


def assign_wells(n):
    """``[(plate, well)]`` for ``n`` measurements: plates of 96 wells, filled column by column."""
    return [(i // len(WELLS) + 1, WELLS[i % len(WELLS)]) for i in range(n)]


def _number(value):
    return '{:.6g}'.format(float(value))


def liquid_name(variable):
    """The row name of a numeric variable's stock, e.g. ``Mg-glutamate (500 mM stock)``."""
    stock = _number(variable.stock)
    return '{} ({} {} stock)'.format(variable.name, stock, variable.unit) if variable.unit else \
        '{} (stock {})'.format(variable.name, stock)


def _text(volume):
    """A Decimal volume as plain text: '4.14', never '4.140' or '4.14E+0'."""
    return format(volume.normalize(), 'f')


@dataclass
class IdotFile:
    """An iDOT protocol: the .idotx bytes, the liquid name mapping, the source-plate loading table, warnings."""
    filename: str
    data: bytes                 # the .idotx file (XML)
    liquids: pd.DataFrame       # liquid in the sheet -> its name in the iDOT software
    source: pd.DataFrame        # what to load into each source well
    warnings: list = field(default_factory=list)


@dataclass
class PipettingPlan:
    """Per plate, the volume of every liquid in every well (Decimal uL), the plate layout and notes."""
    plates: list                # one table per plate: liquids as rows, wells as columns, Decimal µL (0 = none)
    layout: pd.DataFrame        # Plate, Well, Sample ID, Data point, Replicate
    notes: list = field(default_factory=list)

    def table(self, plate=1):
        """The plate's sheet as numbers, for display (µL; empty where nothing is dispensed)."""
        frame = self.plates[plate - 1]
        return frame.apply(lambda column: column.map(lambda v: float(v) if v else None))

    def csv(self, plate=1):
        """The plate's sheet as CSV text, in the format ``idot_builder`` reads (µL)."""
        frame = self.plates[plate - 1]
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator='\n')
        writer.writerow([''] + list(frame.columns))
        for name, row in frame.iterrows():
            writer.writerow([name] + [_text(v) if v else '' for v in row])
        return buffer.getvalue()

    def idot(self, initials, name, plate=1):
        """The iDOT protocol for one plate (``initials`` prefix the liquid names)."""
        return idot_protocol(self.csv(plate), initials, name)


def pipetting_plan(rows, variables, liquid):
    """The plan for ``rows``: one row per measurement, with ``Plate`` and ``Well`` assigned
    and a column per variable. A TTcDR campaign (a paired variable and "plasmid DNA") gets the
    lab's plate layout instead (``ttcdr_plan``)."""
    if liquid is None:
        raise VariableError('Pipetting needs liquid handling to be switched on.')
    if not len(rows):
        raise VariableError('There are no recipes to pipette.')
    if is_ttcdr(variables):
        return ttcdr_plan(rows, variables, liquid)
    return _plan(rows, variables, liquid)


def _plan(rows, variables, liquid):
    """The standard plan: one well per row of ``rows``, as its ``Plate`` and ``Well`` say."""
    droplet = Decimal(repr(float(liquid.droplet_nl))) / 1000            # µL per droplet, exact
    volumes, notes, used = {}, [], pd.Series(0, index=rows.index, dtype='int64')

    def add(name, droplets):
        """Register a liquid row (raises if two liquids would share a name)."""
        if name in volumes:
            raise VariableError('Two liquids would be called "{}" in the pipetting sheet; rename a variable or '
                                'the diluent.'.format(name))
        volumes[name] = droplets

    for v in variables:
        if v.held and not is_pipetted(v):
            value = '{}{}'.format(_number(v.held_at), ' ' + v.unit if v.unit else '') if v.numeric else v.held_at
            notes.append('{} is not pipetted: every well gets {}, set by hand.'.format(v.name, value))
        elif v.numeric:
            k = pd.Series(liquid.droplets(v, rows[v.name].to_numpy(dtype=float)), index=rows.index)
            if (k < 0).any():
                worst = rows.loc[k.idxmin()]
                raise VariableError('Sample {}: {} is {}, below the {} already in each sample from the volume the '
                                    'dispenser does not add.'.format(worst[columns.ID], v.name, _number(worst[v.name]),
                                                                     _number(liquid.initial(v))))
            add(liquid_name(v), k)
            used += k
        elif v.volume_ul > 0:
            k = liquid.category_droplets(v)
            for category in dict.fromkeys(rows[v.name]):
                add('{}: {}'.format(v.name, category), (rows[v.name] == category).astype('int64') * k)
            used += k
        else:
            notes.append('{} is not pipetted: set it by hand for each well (see the plate layout).'.format(v.name))
    spare = liquid.budget - used
    if (spare < 0).any():
        worst = rows.loc[spare.idxmin()]
        raise VariableError('Sample {} needs {} µL, more than {}.'.format(
            worst[columns.ID], _number(liquid.volume_ul(int(used.max()))), liquid.limit))
    add(liquid.diluent, spare)
    if liquid.reserved_ul > 0:
        notes.append('Each sample is {} µL: {} µL from this table and {} µL that the dispenser does not add.'.format(
            _number(liquid.sample_volume_ul), _number(liquid.pipettable_ul), _number(liquid.reserved_ul)))
        present = ['{} {}{}'.format(v.name, _number(liquid.initial(v)), ' ' + v.unit if v.unit else '')
                   for v in variables if v.numeric and liquid.initial(v) > 0]
        if present:
            notes.append('That {} µL already gives {} in each sample; this table adds the rest.'.format(
                _number(liquid.reserved_ul), ', '.join(present)))
    filled = float(liquid.volume_ul(liquid.budget))
    if filled < liquid.pipettable_ul - 1e-9:
        notes.append('Whole {} nL droplets cannot make exactly {} µL: each well gets {} µL from this table.'.format(
            _number(liquid.droplet_nl), _number(liquid.pipettable_ul), _number(filled)))
    empty = [name for name, k in volumes.items() if not k.any()]
    for name in empty:
        notes.append('{} is never dispensed in this round, so it is left out of the sheet.'.format(name))
    plates = []
    for plate in sorted(rows[columns.PLATE].unique()):
        on_plate = rows[columns.PLATE] == plate
        wells = list(rows.loc[on_plate, columns.WELL])
        sheet = pd.DataFrame({name: [int(n) * droplet for n in k[on_plate]] for name, k in volumes.items()
                              if name not in empty}, index=wells, dtype=object).T
        plates.append(sheet)
    layout = rows[[columns.PLATE, columns.WELL, columns.ID, columns.POINT, columns.REPLICATE]].reset_index(drop=True)
    return PipettingPlan(plates, layout, notes)


# --------------------------------------------------------------------------- the TTcDR / pGOR plate
# The lab's layout, as in the final pipetting sheets of rounds 1 and 2: the iDOT fills one well per sample
# down columns 1, 4, 7 and 10 (32 a plate) and each well is split by hand into the two wells to its right.
# 1A and 1B hold the positive control (active, inactive); then every recipe, active then inactive. The
# plasmid DNA comes from two tubes, named as in those sheets.
TTCDR_COLUMNS = (1, 4, 7, 10)
TTCDR_PLASMID = 'plasmid DNA'
TTCDR_ACTIVE = 'plasmid DNA ({} nM stock)'          # the liquid of the active samples ({}: the stock)
TTCDR_INACTIVE = 'inactive plasmid ({} nM)'         # and of the inactive ones
#: The positive control, µL per variable (and the stock its volume was made for), exactly as in those sheets.
TTCDR_CONTROL = {
    'HEPES buffer, pH 8.0': ('2.0', 1750), 'Potassium glutamate': ('0.942307692', 2600),
    'Hemi-magnesium glutamate': ('1.25125', 400), 'Spermidine': ('0.13125', 100), 'DTT': ('0.21', 1000),
    '20 amino acid stocks': ('4.2', 3), 'tRNAs': ('1.213333333', 15), 'ATP': ('0.39375', 100),
    'GTP': ('0.2625', 100), 'CTP': ('0.13125', 100), 'UTP': ('0.13125', 100), 'Creatine phosphate': ('0.875', 1000),
    'dNTPs': ('0.84', 100), 'NADPH': ('0.175', 100), 'Glyoxylate': ('0.175', 1000),
    'linear DNA': ('1.052631579', 133), 'plasmid DNA': ('0.257352941', 34)}
TTCDR_CONTROL_WATER = '11.91812445'                 # tops the control up to the 26.16 µL pipetted per well


def is_ttcdr(variables):
    """True for a TTcDR campaign: a paired variable (the plasmid) and the numeric variable "plasmid DNA"."""
    return (any(getattr(v, 'paired', False) for v in variables)
            and any(v.numeric and v.name == TTCDR_PLASMID for v in variables))


def ttcdr_wells(n):
    """``[(plate, well)]`` for ``n`` iDOT wells: down columns 1, 4, 7 and 10 (rows A to H), 32 to a plate."""
    per = len(ROWS) * len(TTCDR_COLUMNS)
    return [(i // per + 1, '{}{}'.format(TTCDR_COLUMNS[i % per // len(ROWS)], ROWS[i % len(ROWS)])) for i in range(n)]


def _ttcdr_control(variables, liquid):
    """The control's volume in each liquid (the plasmid DNA under its own variable's liquid name)."""
    pipetted = [v for v in variables if v.numeric and is_pipetted(v)]
    names = {v.name for v in pipetted}
    problems = ['{} has no control volume'.format(v.name) for v in pipetted if v.name not in TTCDR_CONTROL]
    problems += ['{} is in the control but not a pipetted variable'.format(n) for n in TTCDR_CONTROL if n not in names]
    problems += ['the control volume of {} was made for a {} stock, not {}'.format(v.name, _number(
        TTCDR_CONTROL[v.name][1]), _number(v.stock)) for v in pipetted
        if v.name in TTCDR_CONTROL and float(TTCDR_CONTROL[v.name][1]) != float(v.stock)]
    control = {liquid_name(v): Decimal(TTCDR_CONTROL[v.name][0]) for v in pipetted if v.name in TTCDR_CONTROL}
    control[liquid.diluent] = Decimal(TTCDR_CONTROL_WATER)
    total = sum(control.values())
    if abs(float(total) - liquid.pipettable_ul) > 1e-6:
        problems.append('the control adds up to {} µL, not the {} µL pipetted per well'.format(
            _text(total), _number(liquid.pipettable_ul)))
    if problems:
        raise VariableError('The positive control of the TTcDR plate does not fit this campaign: {}. Update '
                            'TTCDR_CONTROL in metis/campaign/pipetting.py.'.format('; '.join(problems)))
    return control


def ttcdr_plan(rows, variables, liquid):
    """The TTcDR plan for a round's ``rows``: one iDOT well per sample (its replicates are split by
    hand), the positive control in 1A and 1B, then each recipe with the active plasmid and then the
    inactive one, down columns 1, 4, 7 and 10. A recipe's volumes are those of the standard sheet."""
    paired = next(v for v in variables if getattr(v, 'paired', False))
    plasmid = next(v for v in variables if v.numeric and v.name == TTCDR_PLASMID)
    names = {c.lower(): c for c in paired.categories}
    if set(names) != {'active', 'inactive'}:
        raise VariableError('The TTcDR plate needs the categories of {} to be "active" and "inactive".'.format(
            paired.name))
    if paired.volume_ul > 0:
        raise VariableError('In the TTcDR plate {} is pipetted from an active and an inactive tube: set the volume '
                            'of {} to 0.'.format(plasmid.name, paired.name))
    active, inactive = names['active'], names['inactive']
    control = _ttcdr_control(variables, liquid)       # liquid name -> µL, the diluent last
    samples = rows.drop_duplicates(columns.ID)        # one well per sample: its replicates are split off by hand
    samples = samples.iloc[np.lexsort((samples[paired.name].ne(active).to_numpy(), samples[columns.POINT].to_numpy(),
                                       samples[columns.ROUND].to_numpy()))].reset_index(drop=True)
    places = ttcdr_wells(len(samples) + 2)            # the first two for the control
    samples[columns.PLATE] = [plate for plate, _ in places[2:]]
    samples[columns.WELL] = [well for _, well in places[2:]]
    base = _plan(samples, [v for v in variables if v is not paired], liquid)     # the standard volumes
    source = liquid_name(plasmid)
    inactive_row, active_row = (TTCDR_INACTIVE.format(_number(plasmid.stock)),
                                TTCDR_ACTIVE.format(_number(plasmid.stock)))
    order = []                                        # the standard rows, the plasmid DNA as two rows
    for name in list(control)[:-1] + [n for p in base.plates for n in p.index if n not in control]:
        order += [inactive_row, active_row] if name == source else [name]
    order = [n for n in dict.fromkeys(order) if n != liquid.diluent] + [liquid.diluent]
    category = dict(zip(zip(samples[columns.PLATE], samples[columns.WELL]), samples[paired.name]))
    plates = []
    for number, standard in enumerate(base.plates, start=1):
        sheet = pd.DataFrame({well: [standard.loc[n, well] if n in standard.index else Decimal(0) for n in order]
                              for well in standard.columns}, index=order, dtype=object)
        for well in standard.columns:                 # the plasmid DNA from the tube of the sample's own plasmid
            own = active_row if category[(number, well)] == active else inactive_row
            sheet.loc[own, well] = standard.loc[source, well] if source in standard.index else Decimal(0)
        if number == 1:
            wells = {'1A': active_row, '1B': inactive_row}
            head = pd.DataFrame({well: [control[source] if n == own else Decimal(0) if n in wells.values()
                                        else control.get(n, Decimal(0)) for n in order]
                                 for well, own in wells.items()}, index=order, dtype=object)
            sheet = pd.concat([head, sheet], axis=1)
        plates.append(sheet)
    notes = [n for n in base.notes if not any(n.startswith(name + ' is never dispensed') for name in order)]
    notes[:0] = ['The iDOT fills columns 1, 4, 7 and 10 (rows A to H), one well per sample: split each well by hand '
                 'into the two wells to its right. 1A and 1B are the positive control (active, inactive) at the '
                 'volumes of the earlier rounds; then every recipe with the active plasmid and then the inactive one.',
                 '{} comes from two tubes: "{}" for the active samples and "{}" for the inactive ones.'.format(
                     plasmid.name, active_row, inactive_row)]
    layout = pd.DataFrame({columns.PLATE: [p for p, _ in places], columns.WELL: [w for _, w in places],
                           columns.ID: pd.array([None, None] + list(samples[columns.ID]), dtype='Int64'),
                           columns.POINT: pd.array([None, None] + list(samples[columns.POINT]), dtype='Int64'),
                           paired.name: [active, inactive] + list(samples[paired.name]),
                           'Sample': ['positive control'] * 2 + ['recipe'] * len(samples),
                           'Split by hand into': ['{}{}, {}{}'.format(int(w[:-1]) + 1, w[-1], int(w[:-1]) + 2, w[-1])
                                                  for _, w in places]})
    return PipettingPlan(plates, layout, notes)


def safe_filename(name):
    """A file-system-safe name without an extension."""
    return re.sub(r'[^A-Za-z0-9._-]+', '_', str(name)).strip('._') or 'METIS'


def idot_protocol(sheet_csv, initials, name):
    """An iDOT protocol (.idotx, an XML file) from a pipetting sheet in CSV text.

    ``initials`` prefix every liquid name, as the iDOT builder requires. Raises
    ``metis.idot.IdotError`` with a message for the user when the sheet cannot be used.
    """
    b = idot_builder
    initials = b.check_initials(initials)
    template = b.load_template(b.DEFAULT_TEMPLATE)
    sheet = b.parse_sheet(sheet_csv)
    plan = b.make_plan(sheet, initials)
    source = b.layout_source_plate(plan, template)
    filename = b.output_filename(safe_filename(name))
    title = Path(filename).stem
    data = b.encode(template, b.build_text(template, plan.wells, source.wells, title))
    b.verify_output(data, template, plan.wells, source.wells, title)
    liquids = pd.DataFrame([(sheet_name, idot_name) for idot_name, sheet_name in plan.liquids.items()],
                           columns=['Liquid in the sheet', 'Name in the iDOT software'])
    wells = pd.DataFrame([(w.position, w.liquid, float(w.volume_ul),
                           float(w.with_extra_ul.quantize(b.ONE_NL, rounding=b.ROUND_CEILING)))
                          for w in source.wells],
                         columns=['Source well', 'Liquid', 'Dispensed (µL)', 'Load at least (µL, with 5% extra)'])
    return IdotFile(filename, data, liquids, wells, sheet.warnings + plan.warnings + source.warnings)
