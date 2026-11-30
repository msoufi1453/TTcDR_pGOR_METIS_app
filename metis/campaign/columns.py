"""Column names of a campaign's data table and of the workbook's Experiments sheet."""

ID = 'Sample ID'            # one number per recipe; replicates share it
ROUND = 'Round'             # 0 = data that existed before the campaign (day 0), 1, 2, ... = generated rounds
POINT = 'Data point'        # position of the recipe within its round, from 1
REPLICATE = 'Replicate'     # from 1: the row's place among the rows of its Sample ID
PLATE = 'Plate'             # liquid handling only
WELL = 'Well'               # liquid handling only, e.g. 1A = column 1, row A
BOOKKEEPING = (ID, ROUND, POINT, REPLICATE, PLATE, WELL)

LOW = '80% interval low'
HIGH = '80% interval high'
INTERVAL = 0.8

SD = 'Standard deviation'           # of the replicates a row's result is the mean of (metis.campaign.replicates)
N = 'Number of replicates'          # how many measurements a row's result is the mean of; empty = one
RESULT_DETAILS = (SD, N)            # after the result column


def sd(measurement, measurements):
    """The standard deviation column of a measurement: "Standard deviation" when the campaign
    measures one value, "<measurement> SD" when it measures several."""
    return SD if len(measurements) == 1 else '{} SD'.format(measurement)


def result_columns(measurements):
    """The columns a sample's results take: each measurement and its standard deviation, then the
    number of replicates the row stands for (shared by the measurements of a row)."""
    return [name for m in measurements for name in (m, sd(m, measurements))] + [N]


def predicted(target):
    """Header of the prediction column, e.g. "Predicted Yield"."""
    return 'Predicted {}'.format(target)


def prediction_columns(target):
    """The prediction and its 80% interval bounds, in table order."""
    return [predicted(target), LOW, HIGH]


def reserved(target):
    """Names a variable may not use (compared without regard to case)."""
    return {name.lower() for name in BOOKKEEPING + RESULT_DETAILS + (LOW, HIGH, predicted(target), target)}
