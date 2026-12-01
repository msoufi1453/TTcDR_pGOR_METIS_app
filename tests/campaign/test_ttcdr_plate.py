"""The TTcDR / pGOR pipetting sheet and iDOT file (``metis.campaign.pipetting.ttcdr_plan``).

The lab's plate, as in the final sheets of rounds 1 and 2: the iDOT fills one well per sample down
columns 1, 4, 7 and 10 (rows A to H, 32 a plate) and each well is split by hand into the two wells to
its right. 1A and 1B hold the positive control (active, inactive) at fixed volumes; then every recipe
with the active plasmid and then the inactive one. The plasmid DNA comes from two tubes, "plasmid
DNA (34 nM stock)" and "inactive plasmid (34 nM)". A recipe's volumes are those of the standard sheet.
"""
from decimal import Decimal

import pytest

from metis.campaign import Campaign, Categorical, Continuous, LiquidHandling, VariableError
from metis.campaign import columns as col
from metis.campaign.pipetting import TTCDR_CONTROL, liquid_name
from metis.idot import idot_builder
from tests.support.fast_model import register_fast_model

FAST = register_fast_model()
#: The TTcDR variables: name, minimum, maximum, stock (as in the campaign of rounds 1 to 3).
RANGES = [('HEPES buffer, pH 8.0', 20, 150, 1750), ('Potassium glutamate', 50, 200, 2600),
          ('Hemi-magnesium glutamate', 5, 30, 400), ('Spermidine', 0.25, 5, 100), ('DTT', 1, 15, 1000),
          ('20 amino acid stocks', 0.05, 0.7, 3), ('tRNAs', 0.12, 1.5, 15), ('ATP', 0.3, 3.75, 100),
          ('GTP', 0.3, 2.5, 100), ('CTP', 0.1, 1.25, 100), ('UTP', 0.1, 1.25, 100),
          ('Creatine phosphate', 2, 35, 1000), ('dNTPs', 0.1, 10, 100), ('NADPH', 0.1, 3, 100),
          ('Glyoxylate', 0.5, 10, 1000), ('linear DNA', 0.8, 8, 133), ('plasmid DNA', 0.01, 0.5, 34)]
#: Concentrations inside the 8.84 µL the iDOT does not add (concentrations_in_the_non_pipetted_volume.csv).
INSIDE = {'HEPES buffer, pH 8.0': 7.918596825, 'Potassium glutamate': 71.26737142,
          'Hemi-magnesium glutamate': 5.543017777, 'Spermidine': 0.791859682, 'DTT': 0.791859682,
          '20 amino acid stocks': 0.197964921, 'tRNAs': 0.475115809, 'ATP': 1.187789524, 'GTP': 1.187789524,
          'CTP': 0.395929841, 'UTP': 0.395929841, 'Creatine phosphate': 7.918596825, 'dNTPs': 0, 'NADPH': 0,
          'Glyoxylate': 0, 'linear DNA': 0, 'plasmid DNA': 0}
WELLS = ['{}{}'.format(column, row) for column in (1, 4, 7, 10) for row in 'ABCDEFGH']
ACTIVE, INACTIVE = 'plasmid DNA (34 nM stock)', 'inactive plasmid (34 nM)'


def ttcdr(stocks=None, recipes=31, replicates=3):
    """The TTcDR campaign with one generated round (``recipes`` recipes, each with both plasmids)."""
    stocks = stocks or {}
    variables = [Continuous(name, low, high, stock=stocks.get(name, stock)) for name, low, high, stock in RANGES]
    variables.append(Categorical('Plasmid', ['active', 'inactive'], paired=True))
    liquid = LiquidHandling(sample_volume_ul=35.0, droplet_nl=15.0, pipettable_volume_ul=26.16,
                            reserved_concentrations=INSIDE)
    campaign = Campaign(variables, measurements=['Activity'], objective='[active] / [inactive]',
                        objective_name='Fold Change', liquid_handling=liquid, model=FAST, name='ttcdr')
    campaign.add_round(campaign.propose(recipes), replicates=replicates)
    return campaign


def test_the_round_fills_columns_1_4_7_and_10_of_two_plates():
    """31 recipes x 2 plasmids + the control = 64 iDOT wells: 32 on each plate, down columns 1, 4, 7, 10.

    Checks: two plates; each plate's wells are 1A-1H, 4A-4H, 7A-7H, 10A-10H in that order; the
    layout lists the control in 1A and 1B, then data points 1, 1, 2, 2, ... (active, then inactive);
    plate 2 starts with data point 16; each well is split by hand into the two wells to its right.
    Why: the iDOT must dispense exactly the master-mix wells of the lab's plate, in the lab's order.
    """
    plan = ttcdr().pipetting()
    assert len(plan.plates) == 2 and all(list(p.columns) == WELLS for p in plan.plates)
    layout = plan.layout
    assert list(layout['Sample'][:3]) == ['positive control', 'positive control', 'recipe']
    assert list(layout['Plasmid'][:6]) == ['active', 'inactive'] * 3
    assert list(layout[col.POINT][2:8]) == [1, 1, 2, 2, 3, 3]
    assert (layout.iloc[32][col.PLATE], layout.iloc[32][col.WELL], layout.iloc[32][col.POINT]) == (2, '1A', 16)
    assert list(layout['Split by hand into'][[0, 8, 31]]) == ['2A, 3A', '5A, 6A', '11H, 12H']


def test_the_control_has_the_volumes_of_the_earlier_rounds():
    """1A and 1B hold the positive control at exactly the volumes of the round 1 and 2 sheets.

    Checks: every liquid of 1A and 1B equals TTCDR_CONTROL (e.g. HEPES 2.0, Mg-glutamate
    1.25125, linear DNA 1.052631579 µL), both get 11.91812445 µL of water, and the plasmid DNA
    comes from the active tube in 1A and the inactive tube in 1B.
    Why: the control must be the same well every round, or the rounds cannot be compared.
    """
    sheet = ttcdr().pipetting().plates[0]
    for name, (volume, stock) in TTCDR_CONTROL.items():
        row = liquid_name(Continuous(name, 0, 1, stock=stock)) if name != 'plasmid DNA' else None
        if row is not None:
            assert sheet.loc[row, '1A'] == sheet.loc[row, '1B'] == Decimal(volume)
    assert sheet.loc['Water', '1A'] == sheet.loc['Water', '1B'] == Decimal('11.91812445')
    assert sheet.loc[ACTIVE, '1A'] == sheet.loc[INACTIVE, '1B'] == Decimal('0.257352941')
    assert sheet.loc[INACTIVE, '1A'] == sheet.loc[ACTIVE, '1B'] == 0


def test_every_recipe_well_makes_its_recipe():
    """The concentrations made by each recipe well equal the recipe, for every component.

    Checks: what is already in the sample plus volume x stock / 35 µL equals the recipe's
    concentration to 1e-9 in every recipe well; the plasmid DNA is in the tube of the sample's
    own plasmid and nothing is in the other; every well adds up to the 26.16 µL pipetted.
    Why: a recipe that is pipetted differently from what the model proposed teaches it nonsense.
    """
    campaign = ttcdr()
    plan, liquid = campaign.pipetting(), campaign.liquid
    data = campaign.data.drop_duplicates(col.ID).set_index(col.ID)
    for _, place in plan.layout.dropna(subset=[col.ID]).iterrows():
        well = plan.plates[place[col.PLATE] - 1][place[col.WELL]]
        sample = data.loc[place[col.ID]]
        own, other = (ACTIVE, INACTIVE) if sample['Plasmid'] == 'active' else (INACTIVE, ACTIVE)
        assert well[other] == 0
        for v in campaign.variables[:-1]:
            volume = float(well[own] if v.name == 'plasmid DNA' else well[liquid_name(v)])
            made = liquid.initial(v) + volume * v.stock / liquid.sample_volume_ul
            assert made == pytest.approx(float(sample[v.name]), abs=1e-9)
        assert float(sum(well)) == pytest.approx(26.16, abs=1e-9)


def test_the_sheet_and_the_iDOT_file_follow_the_lab_layout():
    """The CSV has the final sheets' rows, and each plate's iDOT file fills exactly those 32 wells.

    Checks: the rows are the components in campaign order, then "inactive plasmid (34 nM)", then
    "plasmid DNA (34 nM stock)", then Water; the iDOT file of each plate has steps in wells
    A1-H1, A4-H4, A7-H7 and A10-H10 only, with the control's volumes in A1.
    Why: the iDOT software reuses its liquid classes by name, and must not put anything elsewhere.
    """
    plan = ttcdr().pipetting()
    rows = plan.csv(1).splitlines()
    assert rows[0] == ',' + ','.join(WELLS)
    assert [r.split(',')[0].strip('"') for r in rows[-3:]] == [INACTIVE, ACTIVE, 'Water']
    for number in (1, 2):
        project = idot_builder.read_project(plan.idot('MoS', 'ttcdr', number).data)
        used = {well for well, steps in project.wells.items() if steps}
        assert used == {'{}{}'.format(row, column) for column in (1, 4, 7, 10) for row in 'ABCDEFGH'}
    a1 = {s['SourceLiquid']: Decimal(s['Volume']) for s in idot_builder.read_project(plan.idot('MoS', 'x', 1).data)
          .wells['A1']}
    assert a1['MoS_HEPES_buffer_pH_8_0_stock_1750'] * 10 ** 6 == Decimal('2.0')


def test_replicates_do_not_change_the_sheet():
    """One iDOT well per sample, however many replicate rows the workbook has."""
    one, three = ttcdr(recipes=5, replicates=1).pipetting(), ttcdr(recipes=5, replicates=3).pipetting()
    assert len(one.plates) == len(three.plates) == 1 and len(one.plates[0].columns) == 12
    assert one.plates[0].equals(three.plates[0])


def test_a_campaign_the_control_was_not_made_for_is_refused():
    """A changed stock would make the fixed control volumes wrong, so the sheet says what to update."""
    with pytest.raises(VariableError, match='the control volume of HEPES buffer, pH 8.0 was made for a 1750 stock, '
                                            'not 2000.*Update TTCDR_CONTROL'):
        ttcdr(stocks={'HEPES buffer, pH 8.0': 2000}, recipes=2, replicates=1).pipetting()
