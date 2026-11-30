# The METIS app and `metis.campaign` (TTcDR / pGOR version)

The app plans an active-learning campaign round by round: it proposes recipes, you measure
them, it learns and proposes the next ones. Everything it computes comes from the Python
package `metis.campaign`, so the same campaign can be run from a script or a notebook
([In Python](#in-python-metiscampaign)).

This version (TTcDR_pGOR_METIS_app, a fork of METIS_2) can measure several values per
sample, make every recipe with an active and with an inactive plasmid, and maximise an
objective built from those values, such as the log2 fold change of active over inactive:
see [Measured values, plasmids and the objective](#measured-values-plasmids-and-the-objective).
With one measured value and no paired variable it behaves exactly as METIS_2.

## Starting the app

```powershell
uv sync --extra tabpfn35 --extra cpu --extra gui      # once; cu128 instead of cpu with an NVIDIA RTX 50 GPU
.\.venv\Scripts\python.exe -m streamlit run gui/app.py
```

(`.venv/bin/python` on macOS and Linux.) The page opens in the browser. The first screen
takes about 10 seconds to appear after starting, while the scientific libraries load.

* **TabPFN-3.5** needs its (non-commercial) licence accepted once, or `TABPFN_TOKEN` set in
  the shell that starts the app (docs/REPLAY.md). The first round also loads the model
  (about 30 seconds).
* **Only this computer can open the app.** `.streamlit/config.toml` binds it to
  `localhost`; Streamlit's default would let every computer on the network open it, and
  with it the campaign's data. Remove the `address` line there to share the app.
* **Without a GPU** TabPFN scores about 25 candidate recipes a second (8 estimators, 100
  measured recipes, 11 variables, on a 4-core laptop CPU), so the app scores 1,000
  candidates per round by default instead of 10,000. Both numbers are under *Advanced
  settings*.

## The three ways in

| Button | What it opens |
|---|---|
| **Start a new campaign** | The set-up form, empty |
| **Continue a campaign** | An upload for the workbook of the last round, with its results filled in |
| **Tutorial** | The same screens filled in with the cell-free study of Borkowski et al. (2020), with instructions on each screen and a simulated lab |

## Setting up a round

The same form serves a new campaign and every later round.

| Part | What to enter |
|---|---|
| Model | TabPFN-3.5 (the only one for now; see [Adding a model](#adding-a-model)) |
| Day 0 data (optional) | Results you already have: a CSV or Excel table with one column per variable and one for the measured value. Every measurement is a row; replicates of a recipe are rows with the same recipe. Or a row holds the mean of a recipe's replicates, with their standard deviation and their number in two more columns (see [Replicates as a mean](#replicates-as-a-mean-with-their-standard-deviation)). *Download a template* gives the right header for the variables in the form. Uploading fills in the variable rows from the columns, for you to adjust, and picks the standard deviation and replicate columns by their names (changeable under the upload) |
| Size of the round | Recipes per round (default 10) and replicates of each (default 1) |
| Liquid handling | On by default: the smallest droplet (4 nL), the sample volume, the pipettable volume (empty: the whole sample) and the diluent. Each numeric variable then needs its stock concentration. With a pipettable volume below the sample volume, also a file of the concentrations inside the part that is not pipetted |
| Variables | One row each: **continuous** (minimum, maximum), **discrete** (a number of steps, then that many values; at most 100) or **categorical** (a number of categories, then their names). A unit per numeric variable; units may differ between variables. Up to 6,000 variables with TabPFN |
| Exploration and exploitation | The ratio in the score `ratio x prediction + (1 - ratio) x uncertainty`, and the two batch modules |
| Advanced settings | Candidates to score, TabPFN estimators, the random seed, the cap on hill-climbing moves |

**Generate round N data** stays disabled until at least one variable is complete and
nothing blocks the round; the form says what is missing.

### What the app decides for you

* **The first round is a Latin hypercube**: each variable's range is cut into as many
  slices as there are recipes and every slice is used once (steps and categories about
  equally often), so the round samples the whole design evenly. Of 20 random hypercubes the
  least crowded one is kept, scored with the Morris-Mitchell criterion (the sum of
  `distance^-15` over pairs of recipes, a smooth version of "the two closest recipes are as
  far apart as possible" in which every close pair counts). It is then improved by swapping
  one variable's values between two recipes while that makes it less crowded; the values
  per variable do not change, so it stays a Latin hypercube and cannot drift to the edges.
* **With day 0 data, round 1 is still a Latin hypercube, placed around the day 0
  recipes**: the crowding score also counts every pair of a new recipe and a day 0 recipe,
  so the round covers what the day 0 data did not, and no day 0 recipe is proposed again.
  A switch under the day 0 data lets TabPFN choose round 1 instead (off by default). Day 0
  data is round 0 in every table and plot, and the model learns from it from round 2.
* **With liquid handling**, when some hypercube recipes do not fit the sample, a larger
  hypercube is drawn and the fitting recipes are picked one by one, each the one that
  crowds the others (and the day 0 recipes) least; that round is then only approximately a
  Latin hypercube.
* **The ratio defaults to the tuned schedule** (docs/REPLAY.md, amendment 4): 0.5 in the
  first model-guided round, 1.0 afterwards. The slider runs from 0 to 1.
* **Replicates are separate measurements for the model**: it sees every row, so it also
  sees how much replicates scatter. A row that holds the mean of n replicates reaches it as
  n values with exactly that mean and standard deviation (below). Plots and "best so far"
  use the mean per recipe.
* **Long computations show a progress bar**: what is running (fitting, scoring the
  candidates, the fantasy batch recipe by recipe, each hill-climbing move, the prediction
  of the chosen recipes, importance and interactions), how much of it is done, and about how
  long is left once the pace is known. TabPFN reports each of its estimators; on a CPU it
  runs them one at a time for that, which measured as fast as running them together
  (28-35 s against 28-32 s for 1,000 candidates) and changes predictions by about 1e-6.
  Hill-climbing's share is for the most moves allowed; it jumps ahead when the climbs stop
  earlier. Changing something on the page meanwhile does not lose the work: the change
  takes effect when it is done (`runner.fastReruns = false` in `.streamlit/config.toml`,
  read when the app is started from this folder). Streamlit's **Stop** button (top right)
  stops the computation at its next step.

### Replicates as a mean with their standard deviation

Replicates can be entered one per row (as before) or summarised: the mean in the result
column, their **Standard deviation** (the sample standard deviation, n - 1 in the
denominator, as Excel's STDEV.S) and their **Number of replicates**. Rows of single
measurements leave both empty. The two ways can be mixed, also for one recipe.

* **Day 0 data**: two more columns. The app picks them by name ("Standard deviation",
  "SD", "sfGFP SD", "Std. dev."; "Number of replicates", "Replicates"; not "Replicate" or
  "n", which often mean something else) and shows its choice under the upload, where it
  can be changed; they are never made variables.
* **The round's workbook** has both columns after the result. For a sample, either fill in
  each replicate's row, or type the mean, standard deviation and number of replicates into
  one of its rows and leave its other rows empty (or delete them); those empty rows are
  then dropped when the workbook is read.
* **Checks**: the number of replicates is a whole number from 1 to 1,000; a standard
  deviation is 0 or more; a mean of 2 or more needs its standard deviation (0 if the
  replicates were identical), and a standard deviation needs its number of replicates.
* **Per recipe**, all rows are pooled into one mean, standard deviation and number of
  replicates, exactly as if every replicate had its own row. The PCA map shows them
  ("1.23 (mean of 3, SD 0.05)"), the Progress chart draws one standard deviation either side,
  and *Results per recipe* under the Progress tab lists every recipe with a CSV download.
* **The model** (TabPFN cannot take a measurement error per row) learns from a mean of n as
  from n values evenly spread around it with exactly its standard deviation, so a recipe
  weighs the same and shows the same scatter whichever way its replicates were entered.
* **With several measured values** each has its own standard deviation column ("GFP SD",
  "OD600 SD"; picked by name in day 0 data, one choice per value), and the Number of
  replicates is shared by the values of a row.

### Measured values, plasmids and the objective

**Measured values.** Name what you measure in every sample: one value ("Signal"), or several
separated by commas ("GFP, OD600"). With day 0 data, choose their columns (one or more). Each
is a result column of the workbook.

**A paired variable: the active and the inactive plasmid.** In a categorical variable's row,
switch on *Make every recipe with each category (paired)*. New recipes are then chosen for
the other variables, and each is made once with each category, in separate samples: with
plasmids `active` and `inactive`, every recipe gives two samples (times the replicates).
Give the variable the plasmid DNA's pipetted volume to have the dispenser add it; the
recipes keep room for it. At most one variable is paired.

**The objective: what to maximise.** It is computed from the *inputs*: the measured values,
or, with a paired variable, each measured value with each category, named after the category
when there is one measured value (`[active]`, `[inactive]`) and `[GFP @ active]` when there
are several. Under *Objective* on the set-up screen:

* **Click the pieces to build the formula**: the inputs, the operators (+ - × ÷ power,
  brackets, comma) and the functions (log2, log10, ln, exp, sqrt, abs, min, max, mean). Each
  click adds the piece to the end of the formula; *Undo* takes the last one off, *Clear*
  empties it. The formula box can also be typed in or edited by hand.
* **Templates**: log2 fold change `log2([A] / [B])`, fold change, difference, relative change,
  or one value; choose A and B and press *Use it*. They also name the objective.
* **Set up an active and an inactive plasmid** (shown while nothing is paired): adds the
  variable "Plasmid" with the categories active and inactive, paired, and makes the
  objective the log2 fold change of active over inactive. Rename the plasmids and set their
  volume in the new row.
* The formula is checked as you change it (it is read, never run as code); a problem says
  what to fix and blocks the round. With data, the objective of the first recipes is shown.
* To minimise a value, maximise its negative (`-[x]`) or inverse (`1 / [x]`). With one
  measured value and nothing paired, the objective is that value unless you write another.
* For a fold change, prefer the log2: it picks the same best recipe as the plain ratio, but
  ratios are skewed and blow up when the denominator is small, while on the log scale the
  uncertainties add up cleanly, so the balance of exploration and exploitation behaves better.

**How the model uses it.** The model learns the measured values, not the objective: one
TabPFN model per measured value the objective needs, with the paired variable among its
inputs, so what the two plasmids share is learnt from the samples of both. A recipe's
objective is predicted from them: each input's predictive distribution is represented by 64
equally likely values (its own quantiles, not a normal approximation), the inputs are
combined as independent (all 4,096 combinations for two inputs), and the objective's mean,
standard deviation and 80% interval are read off. Combinations for which the formula is
undefined (the log of a negative value, a division by 0) are left out; a recipe for which
fewer than half are defined is never preferred. Because the two inputs are taken as
independent, the objective's uncertainty is a little larger than if their errors moved
together, which means slightly more exploration. The candidate scores, the distance penalty,
the fantasy batch (picks pretended measured at each input's predicted value), hill-climbing,
importance and interactions then work on the objective as before. Each prediction asks the
model for each category, so a round takes about twice as long with two plasmids.

**In the tables and the workbook.** The proposed recipes show the predicted objective with its
80% interval and each input's prediction ("Predicted active"); the plasmid column is not
shown, since every recipe is made with each plasmid. In the workbook each category of a
recipe has its own Sample ID and rows, and the rows of one recipe share its Data point; each
row has "Predicted Signal" for its own plasmid. The objective of a measured recipe is
computed from the mean of each input over its replicates; the PCA map, the Progress tab and
*Results per recipe* show it with every input's mean, standard deviation and number of
replicates. A recipe measured with one plasmid only teaches the model but has no objective.

### Liquid handling

A dispenser adds whole droplets. With a stock of concentration `S`, droplets of `d` nL and
a sample of `V` µL, one droplet adds `S x d / (1000 x V)` to the sample.

* Every proposed concentration is a whole number of droplets, and a recipe's droplets
  together never exceed the pipettable volume. The diluent tops each sample up to it.
* **Pipettable volume**: how much of each sample the dispenser fills. Leave it empty when
  the dispenser fills the whole sample. When part of every sample is taken by liquids the
  dispenser does not add, enter the rest: for 10 µL samples of which 1.75 µL are taken,
  enter 8.25. Concentrations stay per the whole 10 µL, recipes must fit in 8.25 µL, and the
  pipetting table fills 8.25 µL per well (in whole droplets: 8.248 µL with 4 nL droplets,
  which the table notes). A fixed component that the dispenser does add is a discrete
  variable with one step instead.
* **Concentrations in the part not pipetted** (required whenever the pipettable volume is
  below the sample volume): upload a CSV or Excel file in the format of the day 0 template
  without the result column (*Download a template* under Liquid handling): one column per
  numeric variable, one row, 0 for a variable that liquid does not contain. Enter the
  concentrations **inside that liquid itself** (the 1.75 µL's own recipe), **not** what they
  reach in the sample. The app dilutes them (20 mM in the 1.75 µL of a 10 µL sample gives
  3.5 mM) and shows both columns so you can check. Ranges, recipes, the workbook and the
  model use the final concentrations: a variable cannot go below what is already there (with
  a 500 mM stock, Mg can be 3.5, 3.7, ... mM), and the pipetting table dispenses only the
  rest. If that liquid also holds things that are not variables and you change or drop it
  later, add a categorical variable (pipetted volume 0) that records which liquid each round
  used, so the model can tell those rounds apart.
* Discrete steps are rounded to whole droplets; the form lists steps that move by more
  than 0.1%.
* **The form checks the stocks**: a maximum above the stock concentration, a range in which
  no droplet count falls, a step below half a droplet, and two steps that become the same
  droplet count all block the round, with what to change. If the components' maximum
  volumes together exceed the sample, a warning lists the largest volumes: either lower
  those maximums or use more concentrated stocks.
* *Pipetting check* (an expander under the variables) shows, per variable, what one
  droplet adds and the volume at its minimum and maximum.
* A fixed component that the dispenser adds (an extract, a buffer) is a discrete variable
  with one step.
* A categorical variable can have a pipetted volume: each category is then its own liquid
  (for example a DNA template). With volume 0 it is set by hand.

### Variables you cannot change: hold them

Some variables differ in the data (an extract batch, a temperature, a day) but cannot be set
reliably in new experiments. Switch on **Hold at one value in new recipes** in the variable's
row and enter that value; it starts as the value in the most recent data (the median for a
number, the most common entry otherwise), so check it each round.

* The model still learns from the variable: it sees every value it had in the data.
* New recipes all keep the held value: the candidate recipes, the Latin hypercube (and its
  spacing) and hill-climbing leave the variable alone. Its column in the proposed table is
  read-only.
* In the round's workbook its cells are filled in with the held value; overwrite a cell
  where the real value differed, as for a recipe pipetted differently.
* With liquid handling, a held numeric variable needs a stock only if the dispenser adds it;
  without a stock it is set by hand, and the pipetting table says so. A categorical one is
  pipetted when it has a volume, as before.
* At least one variable must still vary. Switch the hold off again in a later round to let
  METIS vary the variable.

## The round screen

| Tab | Content |
|---|---|
| **Recipes** | The proposed recipes in an editable table: steps and categories from a list, continuous values by typing. Model-guided rounds show the predicted result and the range the model expects 80% of measurements to fall in; both update when a recipe is changed. With liquid handling an edit is rounded to whole droplets at once, and an edit that would not fit the sample is undone with a message. Below the table: the workbook download with its instructions |
| **Pipetting information** | With liquid handling: one row per liquid, one column per well, in µL, in the layout of `iDOT_pipetting_sheet.csv` (1A = column 1, row A; wells fill column by column; 96 per plate). Downloads: the table as CSV and, after entering your initials, an iDOT protocol (`.idotx`, an XML file). Also the source plate (what to load) and the plate layout |
| **PCA map** | Every recipe on the two directions along which the mapped recipes differ most. Measured recipes are blue, darker for a higher result, with a shape per round; proposed ones are bright green. Hovering a point identifies it ("Round 1 · Data point 3"); clicking it lists all its values, its result and the model's prediction with the 80% interval |
| **Progress** | From two rounds with results on: every recipe's result by round (one standard deviation either side) and the best so far. *Results per recipe*: every measured recipe with its mean, standard deviation and number of replicates, also as CSV |
| **Importance** | The drop in the model's R² on the measured recipes when a variable is shuffled between recipes |
| **Interactions** | For each pair of variables, how far the effect of changing both is from the sum of the two single effects, in units of the result. 0 means they simply add up. You choose the pairs: **all** variables (the default: every pair, none missed) or **only the most important** (how many: default 12; the importance ranking is computed first), and how many recipe pairs each value is averaged over (default 40 with a GPU, 15 without). The time estimate updates with the choice; each choice's result is kept. Shown as the 15 strongest pairs, a matrix of every pair (up to 60 variables) and a table, with both as CSV |

The last four tabs are also on the set-up screen once there is data. Importance and
interactions need a model call, so they are computed when their button is pressed.

**Hill-climbing** is a switch above the table in model-guided rounds. On: the best-scoring
candidates move one step at a time to better-scoring neighbours and the round is chosen
again; the map shows where the recipes were (hollow), where they are (filled) and dotted
trails between. Off: back to the recipes chosen without it. Both versions are kept.

**Distance penalty** and **fantasy batch** are set before generating (set-up screen). The
penalty slider runs from low (radius of 1 x the typical spacing between candidates) to high
(3 x); see docs/MODULES.md for what they do and how they performed.

### The iDOT protocol

The file is built by `idot_builder.py` of
[idot-protocol-builder](https://github.com/msoufi1453/idot-protocol-builder), copied
unchanged into `metis/idot/` with its template. It names each liquid
`<initials>_<name>`, lays out the source plate, and re-reads and verifies the file before
the app offers it.

## The workbook

Each round is downloaded as one Excel file, `METIS_<campaign>_round<N>.xlsx`:

| Sheet | Content |
|---|---|
| **Experiments** | Every recipe so far, one row per measurement: Sample ID, Round, Data point, Replicate, Plate and Well (liquid handling), the variables with their units, the model's prediction and 80% interval, the result, and for a row that holds a mean its Standard deviation and Number of replicates. The new round's result cells are empty and highlighted |
| **Instructions** | How to fill it in |
| **Metadata** | Readable: seed, variables and ranges, liquid handling, and for every round its settings, software versions, timestamp and the PCA map's parameters |
| **State** | The same, machine-readable. The app reads the campaign from it: leave it as it is |

To continue: type each result into the result column, save, upload under **Continue a
campaign**.

* Every row needs a result; otherwise the upload is refused and the message lists the rows.
  Delete the row of a measurement that failed. A sample can instead be entered as one mean
  with its standard deviation and number of replicates in one of its rows; its other rows
  then stay empty ([Replicates as a mean](#replicates-as-a-mean-with-their-standard-deviation)).
  Workbooks from before these two columns still load.
* If what was pipetted differs from the recipe, correct the concentrations in the sheet
  (in all replicates of that Sample ID). The sheet is what the model learns from.
* Extra columns (notes) are kept.

### Changing the design between rounds

* **Ranges, steps and categories** can change freely; measured recipes keep their values.
* **A new variable** needs the value it had in the earlier rounds (for example 0 if it was
  absent); the form asks for it.
* **A removed variable** stays in the workbook, but the model no longer sees it. To stop
  varying a component and keep it in the recipe, make it discrete with one step.

## In Python: `metis.campaign`

```python
from metis.campaign import Campaign, Categorical, Continuous, Discrete, LiquidHandling

campaign = Campaign(
    [Continuous('Mg-glutamate', 0, 10, unit='mM', stock=500),
     Discrete('K-glutamate', [40, 80, 120, 160], unit='mM', stock=4000),
     Categorical('Promoter', ['T7', 'T3'])],
    target='sfGFP', liquid_handling=LiquidHandling(sample_volume_ul=10))

campaign.check()                         # problems with the stocks and volumes, if any
batch = campaign.propose(10)             # round 1: a Latin hypercube
campaign.add_round(batch, replicates=2)
campaign.save('round1.xlsx')             # fill in the sfGFP column, then:

campaign = Campaign.load('round1.xlsx')
batch = campaign.propose(10, penalty=0.0, hill_climb=True)     # model-guided
batch.table                              # recipes, predictions, 80% intervals
campaign.add_round(batch)
plan = campaign.pipetting()              # plan.csv(), plan.idot('MoS', 'round2').data
campaign.save('round2.xlsx')
```

Several measured values, a paired plasmid and an objective:

```python
campaign = Campaign(
    [Continuous('Mg-glutamate', 0, 10, unit='mM', stock=500),
     Categorical('Plasmid', ['active', 'inactive'], volume_ul=0.5, paired=True)],
    measurements=['Signal'], objective='log2([active] / [inactive])', objective_name='log2 fold change',
    liquid_handling=LiquidHandling(sample_volume_ul=10))
campaign.inputs                          # {'active': ('Signal', 0), 'inactive': ('Signal', 1)}
campaign.samples()                       # per recipe: the objective, and each input's mean, SD and n
```

Also: `campaign.add_data(table)` (day 0 data; `sd=` and `replicates=` name the columns of a
mean's standard deviation and number of replicates, by default "Standard deviation" and
"Number of replicates" when the table has them), `campaign.samples()` (one row per recipe:
mean, standard deviation, number of replicates), `campaign.measurements`,
`campaign.redesign(variables, fill=...)`, `campaign.predict(recipes)`, `campaign.pca()`,
`campaign.importance()`, `campaign.interactions()`, `campaign.progress()`,
`campaign.snap(recipes)`. `metis.campaign.tutorial.campaign()` is the tutorial's campaign.

To follow a long computation, listen to `metis.progress`:

```python
from metis import progress

with progress.listen(lambda done, text: print('{:.0%} {}'.format(done, text))):
    batch = campaign.propose(10, fantasy=True)    # 3% Scoring 1,000 candidate recipes · estimator 2 of 8 ...
```

| Module | Contents |
|---|---|
| `variables` | `Continuous`, `Discrete`, `Categorical` |
| `liquid` | `LiquidHandling`: droplets, volumes and the checks of the stocks |
| `space` | `RecipeSpace`: drawing recipes (uniform, Latin hypercube), neighbours, encodings |
| `campaign` | `Campaign` and `Proposal` |
| `replicates` | A mean with its standard deviation and number of replicates: pooling per recipe, and the values the model learns from |
| `models` | The model registry |
| `batch` | Batch rules: distance penalty, fantasy batch, both together |
| `analysis` | PCA map, importance, interactions (every pair; `interaction_rows`, `interaction_matrix`), progress |
| `workbook` | Reading and writing the Excel file |
| `pipetting` | The pipetting sheet and the iDOT protocol |
| `day0` | Reading day 0 tables, guessing variables and the standard deviation and replicate columns, the template |
| `tutorial` | The Borkowski campaign and its simulated lab |

### Adding a model

Anything with the `metis.surrogates.Surrogate` interface (`fit`, `predict` returning a mean
and a standard deviation) can be registered; it then appears in the app's model list:

```python
from metis.campaign import register_model
from metis.surrogates import XGBEnsemble

register_model('xgboost', 'XGBoost ensemble (METIS v1)',
               lambda seed=0, **options: XGBEnsemble(random_state=seed, **options),
               max_variables=1000, options={'n_iter': 200, 'ensemble_len': 20})
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_campaign_api.py tests/test_replicates_and_progress.py tests/test_gui.py
```

* `tests/test_campaign_api.py`: the package, with a fast stand-in model; 40 random designs
  check that every draw is distinct, allowed, pipettable and inside the sample; one test
  (marked `tabpfn`) runs a round with the real TabPFN-3.5.
* `tests/test_replicates_and_progress.py`: means with their standard deviation and number
  of replicates (pooled statistics against every single value, the model's values, uploads,
  the workbook, the checks), the progress reports, the progress chart and the progress bar
  (a held-back rerun); one test (marked `tabpfn`) checks the report after each estimator.
* `tests/test_gui.py`: the app, run headless through its three flows. Streamlit's test
  client cannot drive file uploaders or the editable table, so uploads are handed over the
  way the uploaders do it and table edits are tested through the function that handles them.

## Notes for developers

* `gui/` only draws: `app.py` (entry point), `state.py` (what is remembered between
  reruns), `form.py` (the variable rows), `setup_page.py`, `round_page.py`, `insight.py`
  (the analysis tabs), `charts.py` (Altair) and `texts.py`.
* Streamlit forgets which tab is open when the tabs move on the page, so nothing that only
  sometimes appears is drawn above them; waits and messages have fixed slots.
* A chart with click-selection must be a single layer in Streamlit 1.45, so the PCA map
  draws the hill-climbing paths as rows of small dots.
* The tutorial's stock concentrations are illustrative (25 x each component's highest
  step), chosen so that every step is a whole number of droplets. Its simulated lab
  answers with the distance-weighted mean yield of the 5 most similar recipes the study
  measured.
