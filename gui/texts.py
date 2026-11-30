"""The app's longer texts: the tutorial's instructions and the explanations next to the controls."""

INTRO = ('METIS proposes the next experiments from the ones already measured. Each round, a model learns from every '
         'result so far and picks the recipes to try next.')

LATIN_HYPERCUBE = ('**This round is not chosen by a model: there is no data to learn from yet.** Its recipes are '
                   'spread over the whole design as a Latin hypercube: each variable\'s range is cut into as many '
                   'slices as there are recipes and every slice is used once, so no region is left out. The ratio '
                   'below takes effect from the first model-guided round.')

LATIN_HYPERCUBE_DAY0 = ('**This round is a Latin hypercube spaced around your day 0 data.** Its recipes are spread '
                        'evenly over the whole design (each variable\'s range is cut into as many slices as there are '
                        'recipes and every slice is used once) and placed away from the day 0 recipes, so they cover '
                        'what the day 0 data did not. The model learns from the day 0 data from round 2; the ratio '
                        'below takes effect then. To let TabPFN choose round 1 instead, use the switch under the day '
                        '0 data.')

EXPLOIT_HELP = ('Each candidate recipe is scored as ratio x predicted result + (1 - ratio) x uncertainty. 0 picks the '
                'recipes the model is least sure about (explore), 1 the ones it predicts to be best (exploit).')

EXPLOIT_DEFAULT = ('Default: {:.1f}. In our replays of measured datasets the best schedule was 0.5 in the first '
                   'model-guided round and 1.0 afterwards.')

PENALTY_HELP = ('After each pick, candidates near it lose score, so the round is not ten near-copies of one recipe. '
                'Low: within about one typical spacing between candidates. High: three times that distance. In our '
                'tests on measured data a low penalty helped and a high one did not help more.')

FANTASY_HELP = ('Recipes are picked one by one: after each pick the model pretends it was measured at its predicted '
                'value and is consulted again, so later picks go where it is still unsure. Slow without a GPU: one '
                'more model call per recipe (the progress bar counts them).')

HILL_HELP = ('The random candidates rarely include the very best recipe. Hill-climbing starts from the best-scoring '
             'candidates and changes one variable by one step at a time while the score improves. Switch it off to '
             'go back to the recipes chosen without it.')

HOLD_HELP = ('For a variable you cannot reliably change (an extract batch, a temperature): every new recipe keeps the '
             'value you enter, while the model still learns from the values it had in the data. The candidate '
             'recipes, the Latin hypercube and hill-climbing leave it alone. The value starts as the one in the most '
             'recent data. With liquid handling, give a stock to have the dispenser add it; leave the stock empty if '
             'you set it by hand.')

RESTART = ('**METIS was updated after this app started.** Streamlit reloads only the app\'s screens, so the old and '
           'new code are mixed and errors can appear until you restart. Download any workbook you need, then stop '
           'the app (Ctrl+C in the window that runs it) and start it again: '
           '`.venv\\Scripts\\python -m streamlit run gui/app.py`.')

RESERVED_WARNING = ('**Enter the concentrations inside the {part} µL that the dispenser does not add** (that '
                    'liquid\'s own recipe), **not** the concentrations they reach in the finished {sample} µL sample. '
                    'The app dilutes them: for example 20 mM in the {part} µL gives {example} mM in the {sample} µL '
                    'sample.')

RESERVED_FORMAT = ('A CSV or Excel file in the format of the day 0 template, without the result column: one column per '
                   'numeric variable (name and unit as in the variables) and one row of concentrations. Enter 0 for a '
                   'variable that this liquid does not contain.')

RESERVED_RECORD = ('If this liquid also holds things that are not variables (enzymes, an energy mix, ...) and you '
                   'change or drop it later, add a categorical variable (pipetted volume 0) that records which liquid '
                   'each round used, so the model can tell those rounds apart.')

ROUNDING = ('Liquid handling is on, so concentrations are rounded to what can be pipetted: a whole number of droplets '
            'of the stock. A value you type is rounded straight away, and a change that would not fit the sample '
            'volume is undone.')

DAY0_SD_HELP = ('For rows that hold the mean of several replicates: the column with their standard deviation (the '
                'sample standard deviation, as Excel\'s STDEV.S). Leave it empty in rows of single measurements.')

DAY0_N_HELP = ('For rows that hold the mean of several replicates: the column with how many replicates there were. '
               'Empty means a single measurement. The model learns from such a row as from that many measurements '
               'with the same mean and standard deviation.')

MEASURED_HELP = ('What you measure in every sample, for example Signal, or GFP, OD600. Each becomes a result column of '
                 'the workbook. Below, under Objective, you choose what to maximise from them.')

MEASURED_DAY0_HELP = ('The columns with values measured in every sample (one or more). Under Objective you choose what '
                      'to maximise from them; the model learns each of them.')

PAIRED_HELP = ('For a variable that every recipe is made with in each of its categories, in separate samples: an '
               'active and an inactive plasmid, say. New recipes are chosen for the other variables, and each is made '
               'once with each category. The objective can then compare them (log2 of active over inactive, for '
               'example), and the model learns from the samples of every category.')

OBJECTIVE_HELP = ('What the campaign maximises, computed from what you measure. The model learns each measured value '
                  '(with a paired variable, at each of its categories) and predicts the objective from them, '
                  'uncertainty included. With one measured value and nothing paired, the objective is that value.')

PLASMID_SETUP = ('Adds a variable "Plasmid" with the categories active and inactive, made with every recipe, and sets '
                 'the objective to the log2 fold change, active over inactive. Rename the plasmids and set their '
                 'pipetted volume in the new variable row.')

FORMULA_HELP = ('Inputs in square brackets, numbers, + - * / ^ and parentheses, and log2, log10, ln, exp, sqrt, abs, '
                'min, max and mean. Write 2 * [x], not 2[x]. To minimise something, maximise its negative (-[x]) or '
                'its inverse (1 / [x]).')

DOWNLOAD_STEPS = '''
1. Download the workbook and run the experiments in its **Experiments** sheet (the highlighted rows).
2. Type each result into the **{target}** column. One row is one measurement: replicates have their own rows.
   Or type a sample's mean into one of its rows, with the **Standard deviation** and **Number of replicates**
   of its replicates, and leave its other rows empty.
3. Every row needs a result (except the other rows of a sample entered as a mean). If a measurement failed,
   delete its row.
4. Save the file and upload it under **Continue a campaign** to get round {next}.

The workbook also holds a **Metadata** sheet (seed, ranges, model, settings, software versions, the PCA map's
parameters, a timestamp) and a **State** sheet the app reads the campaign from: leave those as they are.
'''

IMPORTANCE = ('How much the model relies on each variable: the drop in its R² on the measured recipes when that '
              'variable is shuffled between recipes. It describes what the model has learned so far, not a proven cause.')

INTERACTIONS = ('How much the effect of one variable depends on another, in the model. For two measured recipes, '
                'swap in variable A, variable B, then both: the value is how far the change from both is from the '
                'sum of the two single changes (in units of {target}, averaged over pairs of recipes). 0 means the '
                'two simply add up.')

INTERACTION_SCOPE_HELP = ('All: every pair of the variables that vary, so no interaction is missed; the work grows '
                          'with the square of their number (the estimate below updates). Only the most important: '
                          'the pairs among the variables the importance ranking puts first, quicker when there are '
                          'many variables.')

INTERACTION_TOP_HELP = 'How many of the most important variables to pair with each other.'

INTERACTION_PAIRS_HELP = ('Each interaction is averaged over this many random pairs of measured recipes. More pairs '
                          'give steadier numbers and take proportionally longer. Default: 40 with a GPU, 15 without.')

PCA = ('Each point is a recipe; recipes that are alike sit close together. The two axes are the directions along '
       'which the mapped recipes differ most. Hover a point to identify it, click it for all its values.')

TUTORIAL_SETUP = '''
**Tutorial, step 1 of 3: set up the campaign.** This is the screen you get from *Start a new campaign*, filled in
with a real study: Borkowski et al. (2020) optimised a cell-free reaction buffer of 11 components.

* **Day 0 data** is what you have measured before the campaign. Here it is the study's first plate: 99 recipes
  with their yield. *Download a template* shows the file format: one column per variable, one for the result,
  and one row per measurement (replicates are extra rows), or one row with the mean of a recipe's replicates and
  their standard deviation and number. Round 1 is a Latin hypercube spaced around these 99
  recipes, so it covers what plate 1 did not; the model learns from them from round 2. (The switch under the
  day 0 data lets TabPFN choose round 1 instead.)
* **Recipes per round** and **replicates**: 10 recipes, each measured once.
* **Variables**: each row is one thing a recipe can change. All 11 are *discrete* here (four concentrations
  each). *Continuous* takes a minimum and a maximum; *categorical* takes names (a strain, a promoter).
* **Liquid handling** is on: every variable has a stock concentration, and the app keeps each recipe pipettable
  and inside the 10 µL sample. The stocks here are made up for the tutorial (25 x the highest step).
* **Exploration / exploitation** applies from the first model-guided round (round 2), at the recommended 0.5.

Nothing needs changing. Scroll down and press **Generate round 1 data**.
'''

TUTORIAL_ROUND = '''
**Tutorial, step 2 of 3: the proposed round.**

* **Recipes**: the 10 recipes to run. Change any cell to adjust a recipe. In model-guided rounds (round 2 on)
  each recipe also has the model's predicted yield and the range it expects 80% of measurements to fall in,
  which update when you change a cell, and a **Hill-climbing** switch moves the recipes to better-scoring ones
  (switch it off to go back).
* **Pipetting information**: the volume of every stock for every well, as a table, a CSV and an iDOT protocol.
* **PCA map**: the proposed recipes in green among the measured ones (darker = higher yield).
* **Progress**, **Importance**, **Interactions**: what the data and the model say so far.

In a real campaign you now download the workbook, run the experiments and type in the results. Here, press
**Simulate the lab**: the results are filled in from the recipes the study measured (each proposed recipe gets
the weighted mean of the 5 most similar measured ones), and you continue as if you had uploaded the workbook.
'''

TUTORIAL_NEXT = '''
**Tutorial, step 3 of 3: continue the campaign.** This is the screen you get after uploading a filled-in workbook
under *Continue a campaign*. The simulated results of round {last} are in; the tabs above show them.

* From now on TabPFN chooses the rounds, learning from every result so far (about a minute per round without a
  GPU).
* The ratio now defaults to **{exploit:.1f}** (the tuned schedule) and can be set between 0 and 1.
* **Distance penalty** and **Fantasy batch** keep a round from being near-copies of one recipe.
* You can change the variables for the coming rounds: widen a range, add a step, add or remove a variable.

Press **Generate round {next} data** to go on, as often as you like. To practise the real hand-over, download a
round's workbook, fill in the results yourself and upload it under *Continue a campaign*.
'''
