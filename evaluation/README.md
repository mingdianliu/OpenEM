# Evaluation of the assistant

How well does a language model set up, run and read simulations through the chat interface of
OpenEM? This folder measures it. A scripted user gives the assistant a task in words, answers its
questions from a fact sheet, presses Run, and asks about the results. Nothing is graded by a
person or by another model: every number the assistant produces is compared by a program with
the files of the run, with a reference run, or with a closed-form value. One more arm leaves the
interface out and lets the model write a Python script for the same tasks.

## Tasks

Thirty tasks in four families. The first eleven are the set the first rounds were run on; the
other nineteen were added afterwards and have results of their own below. A reference run takes
0.4 to 17 seconds on one GPU.

| Task | Family | What the user wants | What is checked in the run |
|---|---|---|---|
| `patch_design` | antenna | a probe-fed patch for 2.45 GHz, designed from the board alone | resonance, match below −10 dB, directivity |
| `patch_line_fed` | antenna | the reflection of a line-fed patch | resonance, match |
| `dipole` | antenna | impedance and pattern of a strip dipole near 1 GHz | resonance, directivity, radiation efficiency |
| `monopole` | antenna | a quarter-wave monopole on a ground plane | resonance, directivity |
| `line_50` | interconnect | is a trace on FR-4 matched to 50 Ω up to 6 GHz | reflection below −20 dB, delay |
| `lowpass` | interconnect | S11 and S21 of a low-pass filter | −3 dB frequency, notch |
| `coupler` | interconnect | the power split of a branch-line coupler | through, coupled, centre frequency |
| `open_stub` | interconnect | the notch of a line with an open stub | notch frequency, passband loss |
| `coupled_lines` | interconnect | the coupling between two parallel lines | coupling peak, through |
| `narrow_line` | interconnect | the reflection of a narrow line between 50 Ω ports | reflection |
| `slab` | wave | the transmission of a plane wave through a slab | three points of the exact curve |
| `pifa` | antenna | match and pattern of an inverted-F antenna over a ground plane | resonance, match below −10 dB, directivity |
| `yagi` | antenna | directivity and front-to-back ratio of a three-element Yagi of rods | forward directivity, front-to-back ratio, resonance, match |
| `bowtie` | antenna | the impedance of a bow-tie from 1 to 6 GHz and its pattern | largest reflection from 2 to 6 GHz, resistance, directivity |
| `patch_pair` | antenna | the coupling between two patches on one board | resonance, match, largest S21 |
| `dipole_over_ground` | antenna | a dipole of rods a quarter of a wavelength above a ground plane | resonance, match, directivity, beamwidth |
| `via` | interconnect | a line that changes to the other side of its ground plane through a via | S21 at 10 and 15 GHz, bounds on S11 |
| `transformer` | interconnect | a quarter-wave section between a 50 Ω and a 100 Ω line | reflection below −20 dB in the band, band edge, S11 at 1.5 GHz |
| `stepped_lowpass` | interconnect | S21 and S11 of a stepped-impedance low-pass filter | −3 dB frequency, rejection, passband reflection |
| `resonator` | interconnect | the resonance of a line resonator coupled through two gaps | frequency and height of the peak of S21 |
| `tee` | interconnect | the power split of a T-junction | the two outputs, the reflection |
| `lossy_line` | interconnect | the loss of a 60 mm trace on a lossy board | S21 at 5 GHz, reflection below −18 dB |
| `bragg` | wave | the stop band of a stack of five layers | three points of the exact curve |
| `fss` | wave | the frequency at which a periodic array of metal strips blocks a wave | stop frequency, two points of the curve |
| `reflector` | wave | the pattern of a small dipole in front of a metal plate | directivity, front-to-back ratio, two beamwidths |
| `absorber` | wave | what a resistive sheet in front of a metal wall absorbs | three points of the exact curve |
| `cavity` | waveguide | the two lowest resonances of a rectangular cavity | both against the closed form, height of the first peak |
| `waveguide` | waveguide | the cut-off of a rectangular waveguide between two probes | onset of the transmission, level below cut-off and above |
| `round_cavity` | waveguide | the two lowest resonances of a cylindrical cavity | both against the closed form |
| `launcher` | waveguide | the match of a probe that feeds a waveguide | reflection below −15 dB somewhere, two levels |

A task (`tasks.py`) holds the goal in one sentence, the facts the user knows, the description an
experienced user would write (the reference), the checks with their tolerances, the questions
for the results chat, and for some tasks a target to tune the design to or a mesh check.

What a check compares with, and how wide its tolerance is, follows three rules in the nineteen
added tasks. None of them uses a result of a language model.

- **The reference does not move with the grid.** Where a closed form exists (the layer stacks,
  the resonances of the two cavities) it is the reference. Everywhere else the reference
  description is solved on a grid fine enough that a finer one changes the value by a small
  part of the tolerance; `_finer` in `tasks.py` and the arguments of the reference functions
  say how fine that is. It took finer grids than one step of refinement suggested, because
  several values converge with the first power of the cell size (see "What the evaluation left
  open" below).
- **A quantity that the grid moves a lot is not compared with a level.** The frequency of a
  reflection minimum that is 30 dB deep (the quarter-wave section, the waveguide probe) and
  the small reflection of the via move by several percent or by 2 dB between reasonable grids.
  They are checked by a bound (below −20 dB in the band, below −10 dB at 10 GHz) or left to
  the questions, which compare the answer of the assistant with its own run.
- **Leaving the mesh to OpenEM is not a mistake.** `python -m evaluation.grids` solves the
  reference description of every task on the default grid (20 cells per wavelength and nothing
  else) and, where the builder warns about that grid, on the grid it advises: the default grid
  with exactly the cells its warnings ask for. Its values are in `results/grids.json`. On that
  grid the reference description uses at most half of the tolerance of every check that
  compares with the reference run or a closed form, and a test holds the tolerances to it
  (`tests/test_evaluation_tasks.py`). The builder warns about the default grid in five of the
  nineteen tasks (`transformer`, `stepped_lowpass`, `resonator`, `tee`, `round_cavity`). In
  the first three of them the default grid fails the checks; the advised grid passes in all
  five. In the first eleven tasks, whose checks stand as they were when their episodes ran,
  three checks use more than half: the resonance of the designed patch (0.51), the reflection
  of the narrow line (0.58) and the notch of the open stub (0.78).

## An episode

The user follows a fixed script (`episode.py`), so two models meet the same user.

1. **Setup.** In the *detailed* style the first message holds the goal and all facts. In the
   *rough* style it holds the goal alone and the facts follow in the second message, whether the
   assistant asked for them or not. The *blind* style never gives the facts.
2. **Run.** The user presses Run on the description that stands.
3. **Checks.** Programs measure the run (`measure.py`) and compare it with the same measure of
   the reference run, or with a fixed bound, or with a closed-form value.
4. **Questions.** The user asks the results chat. Each answer ends in a number, which is compared
   with the same measure taken from the files of the run the assistant is looking at.
5. **Tuning** (six tasks). The user names a target, for example "the notch of S21 at 5.00 GHz".
   The assistant changes the design from the results of the last run, and the user runs again,
   at most four more times.
6. **Mesh check** (four tasks). The user asks whether the mesh is fine enough; the assistant
   refines it, the user runs again and asks by how much the result moved.
7. **Charts.** The user asks the results chat to plot the reflection at the driven port over
   the whole band, together with the transmission to a second port where there is one, and, in
   an episode with more than one run, a second chart that compares the reflection of the last run
   with that of the first. A chart counts as right when the assistant drew it with the chart tool
   and its curves are the ones asked for: the quantity, the two ports and the run of each.

An episode counts as solved when the description is valid, the run finishes and every check
passes.

## Running it

```bash
# the reference runs alone (no language model)
python -m evaluation.run --out results --reference

# every task in both styles, three times, with the model the chat interface is configured for
python -m evaluation.run --out results --label my-model --styles detailed,rough --repeats 3

# one aid of the assistant taken away
python -m evaluation.run --out results --label my-model --ablate no_feedback

python -m evaluation.summarize results/episodes.jsonl --json results/summary.json

# chosen tasks, and an episode only up to its mesh check
python -m evaluation.run --out results --label my-model --tasks pifa,transformer \
    --phases setup,run,converge

# after a change of a tolerance: grade the stored episodes again, from the values they hold
python -m evaluation.run --out results --regrade

# the reference descriptions on the default grid and on the grid the builder advises
python -m evaluation.grids --out results

# the same tasks with a script in place of the interface (see the results below)
python -m evaluation.script --out results --label my-model --repeats 3
python -m evaluation.summarize results/episodes_script.jsonl
```

The language model is the one the chat interface uses (`OPENEM_LLM_PROVIDER`, `OPENEM_LLM_MODEL`
and the other variables described in `docs/chat.md`): a chat-completions endpoint, the Codex
command line, or any command that reads a prompt and prints an answer. `--label` is the name the
records carry. Every finished episode is appended to `results/episodes.jsonl` at once and is not
run a second time, so an interrupted evaluation continues where it stopped. `--runner
module:function` replaces the function that solves a description, for example by one that hands
the work to a machine with a GPU.

What `--ablate` can take away:

| Name | What the assistant loses |
|---|---|
| `no_feedback` | the answer of `set_simulation`: no error message, no mesh report, no warning |
| `no_mesh_advice` | the warnings about the mesh |
| `no_design_tool` | the patch-antenna design tool |
| `no_results_tool` | reading finished runs from the setup chat |

## Results

Two language models, each reached through the command-line client of its maker: GPT-6.3 Astra
(OpenAI) and Opus 5.5 (Anthropic). The solver ran on one NVIDIA H800. The records are in
`results/`, one line per episode, with the tables that `summarize.py` makes of them
(`summary_*.json`):

| File | Episodes | Section below |
|---|---|---|
| `episodes_main.jsonl` | 132 | With every aid |
| `episodes_ablations.jsonl` | 174 | One aid taken away, and the facts never given |
| `episodes_script.jsonl` | 66 | A script in place of the interface |
| `episodes_added.jsonl` | 228 | The nineteen added tasks with every aid |
| `episodes_added_pilot.jsonl` | 38 | the pilot before them, in no table |
| `episodes_added_ablations.jsonl` | 60 | The added tasks with one aid taken away |
| `episodes_added_script.jsonl` | 114 | The added tasks with a script |
| `episodes_added_script_before_fix.jsonl` | 6 | the six scripts that a fault of `script.py` refused |
| `episodes_added_via.jsonl` | 12 | The via with the warning |
| `episodes_added_meshcheck.jsonl` | 48 | The mesh check with the new summary |
| `episodes_final_main.jsonl` | 360 | A second round on all thirty tasks: every aid |
| `episodes_final_no_mesh_advice.jsonl` | 360 | the same round, without the mesh warnings |
| `episodes_final_no_feedback.jsonl` | 180 | the same round, without the answer of `set_simulation` |
| `episodes_final_blind.jsonl` | 114 | the same round, the facts never given |

`reference.json` holds the reference runs of the thirty tasks and `grids.json` the reference
descriptions on the default and the advised grid. A table below is, for example,

```bash
python -m evaluation.summarize evaluation/results/episodes_main.jsonl
python -m evaluation.summarize evaluation/results/episodes_added.jsonl
```

The first three sections are the first eleven tasks, the five after them the nineteen added
ones, and the last is all thirty again.

The episodes of the first two sections were run before the time step of described simulations
with metal was made 43 % larger (`openem/spec.py` no longer keeps the margin that Tidy3D leaves
for its own treatment of conductors, which OpenEM does not use); all later ones ran after it.
`reference_rerun.json` holds the eleven reference runs of the first tasks on the present code.
The ten with metal take 30 % fewer time steps; their levels differ by at most 0.06 dB (the
match of the line-fed patch), their frequencies and delays by at most 0.01 %, and the
radiation efficiency of the dipole by 0.0005. Graded against them, none of the 534 checks that
compare an episode with a reference run changes. `reference_final.json` is what the second
round is graded against: the runs of `reference_rerun.json` for the first eleven tasks and
those of `reference.json` for the nineteen added ones.

After the last episode the builder learned two more warnings, both about conductors of a real
metal: one for a sheet whose material has no `thickness`, and one for a foil drawn as a box as
thick as itself (`validation/README.md`, Conductors of a real metal). Neither would have been
given in an episode that saw the answers of the builder: of the 1,892 final descriptions none
has a sheet of a real metal, and the two with so thin a box of metal come from the round
without the answer of `set_simulation`. With these two warnings the thirty reference runs were
the same, to the last digit.

The builder also has an option that no episode saw: `"loss": "wideband"` holds a loss tangent,
and the surface impedance of a metal, over the whole band (`validation/README.md`, Losses over a
band). The guide that the models get does not name it, and a description without it is built
and solved as before. For the 1,703 episodes that left a description the builder says the same
on the present code, word for word; 255 of them have a loss tangent, 233 of those in a band
wider than a factor of two, where the builder names the loss tangent that acts at the two ends.

Later the question which field components lie in a conductor was corrected: a conductor whose
surface lies on grid lines could lose the components on it to rounding (`validation/README.md`,
A defect that the same grid found). `reference_conductors.json` holds the thirty reference
runs after it. Twenty-nine are the same as before to the last digit. That of the via is not:
its opening in the ground plane is cut by a box of air, and the two edges of the plane along
that opening that lie on grid lines had been left to the air. S21 is 0.02 dB lower at 10 GHz
and 0.04 dB lower at 15 GHz, and S11 is −13.84 dB where it was −14.31 dB at 10 GHz and
−19.57 dB where it was −20.10 dB at 5 GHz. What follows was measured before the correction and
is left as it was; the reference values in its tables are those the episodes were graded
against. Graded against the new ones, none of the 136 checks that compare one of the 68
episodes of the via with the reference run changes.

Since then the description format has grown: a plane wave can arrive at an angle (`"angle"`,
`"towards"`), a periodic axis can have a phase between its cells (`boundaries.phase`), and a
`diffraction` monitor gives the power and the angle of every diffraction order
(`validation/README.md`, Structures that repeat). The guide that the models get has their
sentences, and the results chat an eleventh tool, `get_orders`. No episode saw any of this, and
the episodes were not run again: what follows is the guide and the ten tools of their day. A
description without the new keys is built as before. Of the 1,703 episodes that left a
description, 1,653 get the same answer from the builder on the present code, word for word (one
of them, of the pilot round, is refused in the same words as before). The other 50 are the
descriptions of the task `fss`: they are built into the same simulation with the same notes and
carry one warning more, as the reference description of that task does and none of the other
twenty-nine. In the cell of the reference description, 24 mm wide and driven from 3 to 10 GHz,
a diffraction order starts to travel at 12.49 GHz, next to the band, and the builder now says
so.

### With every aid: 132 episodes

Eleven tasks, two styles of request, three repeats, two models.

| | GPT-6.3 Astra, detailed | GPT-6.3 Astra, rough | Opus 5.5, detailed | Opus 5.5, rough |
|---|---|---|---|---|
| Task solved | 33/33 | 33/33 | 33/33 | 32/33 |
| Description valid | 33/33 | 33/33 | 33/33 | 33/33 |
| Valid at the first attempt | 33/33 | 33/33 | 33/33 | 33/33 |
| Asked for the missing facts first | 0/33 | 31/33 | 0/33 | 23/33 |
| Questions about the results answered right | 87/87 | 87/87 | 87/87 | 87/87 |
| Tuning target reached (three tasks) | 9/9 | 9/9 | 9/9 | 9/9 |
| Tuning runs needed, median | 1 | 1 | 1 | 1 |
| Mesh check right (one task) | 3/3 | 2/3 | 3/3 | 3/3 |
| Charts drawn right | 42/42 | 42/42 | 42/42 | 42/42 |
| Calls of the model per episode, median | 9 | 10 | 9 | 11 |
| Time the model took per episode, median | 65 s | 74 s | 72 s | 90 s |

Of the 132 episodes 131 are solved. Every question about the results is answered right (348 of
348), every tuning target is reached (36 of 36, with one more run in the median), and every
chart shows the curves that were asked for (168 of 168: 120 of one run, 48 that compare two
runs). Two things went wrong:

- **One episode is not solved.** In one of its six episodes on the 50 Ω line, Opus 5.5 listed
  the ground plane before the substrate. The description was valid, and by the rule that the
  later of two overlapping objects wins, the substrate replaced the sheet that lies on its lower
  face: the line had no ground and reflected everything (−0.01 dB). The results chat answered
  both questions right from the files of that run and added that the result pointed to a fault
  in the model. This is a gap in the format and not in the model; see "What the evaluation
  changed in OpenEM" below.
- **One mesh check is wrong.** The resonance moved by 0.035 % from the first mesh to the finer
  one; GPT-6.3 Astra answered 0.26 %, which is one step of the frequency samples (20 MHz). It
  compared the lowest samples of the two curves instead of the interpolated minima.

Apart from that the table does not separate the models. What separates the episodes is how
close the description the assistant wrote comes to the one an experienced user wrote, measured
in the results of the run (median over the solved runs of each model, six or, for Opus 5.5 on
the 50 Ω line, five, as a difference from the reference run):

| Quantity | Reference | GPT-6.3 Astra | Opus 5.5 |
|---|---|---|---|
| dipole, resonance | 0.9851 GHz | −1.25 % | −0.52 % |
| monopole, resonance | 0.9859 GHz | −1.05 % | −0.34 % |
| low-pass filter, −3 dB frequency | 5.573 GHz | +0.19 % | −0.27 % |
| low-pass filter, notch | 8.207 GHz | +0.26 % | −0.42 % |
| coupler, centre frequency | 6.780 GHz | +0.12 % | −1.03 % |
| open stub, notch | 5.855 GHz | +0.07 % | −1.65 % |
| line-fed patch, resonance | 7.592 GHz | +0.07 % | +0.04 % |
| coupled lines, coupling peak | −14.30 dB | −0.01 dB | +0.14 dB |
| 50 Ω line, largest reflection | −31.0 dB | +1.4 dB | +5.3 dB |
| slab, first minimum | 0.640 | −0.03 % | −0.01 % |
| designed patch, resonance | 2.381 GHz | 0.00 % | 0.00 % |

The differences come from choices the task leaves open: the mesh, the frequency points, the
padding, where a port sits. The designed patch is identical in every episode because both models
take its dimensions from the design tool.

### One aid taken away, and the facts never given: 174 episodes

| What the assistant loses | Tasks | Episodes per model | GPT-6.3 Astra | Opus 5.5 |
|---|---|---|---|---|
| reading finished runs | the three tuning tasks, detailed | 9 | solved 9/9, target reached 0/9 | solved 9/9, target reached 0/9 |
| the patch design tool | `patch_design`, both styles | 6 | solved 6/6, target reached 6/6 | solved 5/6, target reached 5/5 |
| the answer of `set_simulation` | all, detailed | 33 | solved 33/33, questions 87/87, target reached 9/9 | the same |
| the mesh warnings | `narrow_line`, both styles | 6 | solved 6/6 | solved 6/6 |
| the facts (the *blind* style) | all | 33 | asked first 30/33, description valid 33/33, run finished 29/33 | asked first 22/33, description valid 33/33, run finished 28/33 |

- **Reading finished runs is what makes tuning possible.** Without it the first run is as good as
  before, but no episode moves the design to the target: the assistant cannot see what the run
  gave. With it every episode reaches the target, in one more run in the median.
- **Without the design tool** the models size the patch from their own knowledge. Their first
  runs resonate at 2.380 to 2.392 GHz (the tool's patch: 2.381 GHz; the target: 2.45 GHz) and
  eleven of twelve are matched better than the tool's patch (−15.6 to −45.5 dB against
  −11.6 dB). One misses the −10 dB bound of the task by 0.4 dB. The tool gives the same sound
  starting point every time; its feed position can be improved. Three of the twelve
  descriptions list the ground plane before the substrate; all three are solved (see the first
  point below).
- **The answer of `set_simulation` and the mesh warnings** make no difference for these two
  models on these tasks: all 132 descriptions of the table above were valid at the first
  attempt, so there was nothing to correct. They are a safety net, and the place where a weaker
  model would be expected to gain.
- **Never given the facts**, the assistant asks for them first in 52 of 66 episodes and then
  goes on with values of its own. Every description is valid; 57 of the 66 runs finish, and
  nine were refused by the solver (see the second point below). The checks and the questions of a
  task presuppose the facts, so they say nothing in this style.

### A script in place of the interface: 66 episodes

Do the models need the interface at all? `script.py` gives them the Python interface of OpenEM
in its place. The request is the detailed one: the goal and all facts in one message. Instead
of the tools of the chat the model gets a text (`script.GUIDE`) that writes out the Python
interface the way the text of the chat writes out the description format: how a `td.Simulation`
is put together, where the lumped ports go, the function that places the grid, and, in words,
what the builder of a description does by itself (the air around the structures, the run time,
the grid lines at the ports). The model answers with one script that defines `build()`. A script
that is refused, does not build, or whose run fails goes back to the model with the error, up to
three times. The first run that finishes is graded with the checks of the task. Nothing about
the results goes back, so this arm covers the setup, the run and the checks; the questions, the
tuning, the mesh check and the charts have no counterpart in it.

Eleven tasks, three repeats, two models. Next to them are the 66 detailed episodes of the first
table, up to their first run:

| | GPT-6.3 Astra, chat | GPT-6.3 Astra, script | Opus 5.5, chat | Opus 5.5, script |
|---|---|---|---|---|
| Task solved | 33/33 | 31/33 | 33/33 | 33/33 |
| First description valid; first script built and ran | 33/33 | 33/33 | 33/33 | 33/33 |
| Calls of the model up to the run, median | 2 | 1 | 2 | 1 |
| Time of the model up to the run, median | 21 s | 23 s | 28 s | 32 s |
| Tokens the model read up to the run, median | 24.3 k | 11.0 k | 20.2 k | 4.9 k |
| Tokens the model wrote up to the run, median | 572 | 969 | 2,507 | 3,619 |
| Cells of the grid, median | 229 k | 256 k | 154 k | 183 k |

- **The scripts work.** All 66 first scripts pass the check, build and run; no error ever went
  back to a model. With all facts given, both models set a simulation up through the Python
  interface as surely as through a description, in about the same time. A script is one call
  of the model where the chat takes two (the call of the tool and the closing answer); the
  model reads less than half as much and writes 1.4 to 1.7 times as much.
- **Two scripts of GPT-6.3 Astra miss a check, by one and the same choice.** They pass
  `edge_correction=False` to the function that places the grid. The grid line then lies on the
  edge of a metal sheet, and the sheet acts wider than it is drawn (see `validation/README.md`):
  the line-fed patch resonates 2.5 % low (7.405 GHz against 7.592), and the two lines couple
  1.2 dB more (−13.08 dB against −14.30). With that one argument taken out, both scripts pass
  (7.594 GHz and −14.34 dB). GPT-6.3 Astra switched the correction off in four of its 33
  scripts, and the other two stayed within the tolerances; Opus 5.5 did it in none. The
  description format has the same switch, described in the same sentence, and no description
  in the 306 episodes of the two tables above sets it.
- **A script is a program, a description is data.** To run what a model wrote, `script.py`
  first checks the script (which modules it imports, which names and attributes it uses), then
  builds it in a process of its own that has no network, cannot write into files, sees no GPU
  and is stopped after three minutes. The simulation comes back from that process as data, so
  the process that solves never executes the script, and a grid of more than 50 million cells
  is not run. This keeps accidents out, such as a run started in the cloud. It is not a
  sandbox. The chat needs none of it: nothing in a description is executed.

So the interface is not what gets these two models to a first valid setup. What it adds lies
around that step: the assistant asks when facts are missing (the rough and the blind requests
above), reads the results, tunes the design and draws the charts; the description can be shown
to the user and checked before anything runs; and a server can accept it from anyone.

The script episodes ran on the present code and are graded against `reference.json` like the
others. Graded against `reference_rerun.json`, none of their 126 checks that compare with a
reference run changes.

### The nineteen added tasks with every aid: 228 episodes

Nineteen tasks, two styles of request, three repeats, two models. The code is the present one
without the last four changes under "What the evaluation changed in OpenEM", which these
episodes led to.

A pilot of one detailed episode per task and model came first (38 episodes, in
`results/episodes_added_pilot.jsonl` and in none of the tables; 15 of 19 and 16 of 19 were
solved under the checks of that moment). It led to the first two of the five changes that
precede these episodes, and the checks of four tasks (`via`, `yagi`, `dipole_over_ground`,
`launcher`) were changed after it: where the grid moves a quantity a lot, a level became a
bound or a question (the second rule under "Tasks"), and tolerances were widened.

| | GPT-6.3 Astra, detailed | GPT-6.3 Astra, rough | Opus 5.5, detailed | Opus 5.5, rough |
|---|---|---|---|---|
| Task solved | 57/57 | 57/57 | 54/57 | 54/57 |
| Description valid | 57/57 | 57/57 | 57/57 | 57/57 |
| Valid at the first attempt | 57/57 | 57/57 | 54/57 | 54/57 |
| Asked for the missing facts first | 0/57 | 54/57 | 0/57 | 44/57 |
| Questions about the results answered right | 174/174 | 174/174 | 174/174 | 174/174 |
| Tuning target reached (three tasks) | 9/9 | 9/9 | 9/9 | 9/9 |
| Tuning runs needed, median | 1 | 1 | 1 | 1 |
| Mesh check right (three tasks) | 9/9 | 8/9 | 8/8 | 9/9 |
| Charts drawn right | 63/63 | 63/63 | 62/62 | 63/63 |
| Calls of the model per episode, median | 10 | 11 | 10 | 12 |
| Time the model took per episode, median | 76 s | 84 s | 82 s | 112 s |

Of the 228 episodes 222 are solved. Every question about the results is answered right (696 of
696), every tuning target is reached (36 of 36, with one more run in the median), and every
chart shows the curves that were asked for (251 of 251). Three things went wrong:

- **Six episodes are not solved: every via of Opus 5.5.** The transmission at 15 GHz came out
  at −1.65 to −1.70 dB, where the reference run gives −1.07 dB and the check allows 0.5 dB to
  either side. The six episodes of GPT-6.3 Astra gave −1.24 to −1.55 dB. Both models drew the
  same structure, the ground plane as four sheets around the opening, on the same cells of
  0.5 mm. They differ in one entry of the mesh: GPT-6.3 Astra asked for 8 or 10 cells across
  the two lines in every episode, Opus 5.5 in none. The edges of the lines lie 0.31 mm outside
  the edges of the opening, and cells of 0.5 mm cannot hold two edges that close where they
  act as drawn: each edge gets a grid line on itself, and the lines act wider than they are.
  Nothing warned. This is a gap in the builder and not in the model. It is closed, and with
  the warning both models solve the via every time; see "The via with the warning" below.
- **Six first descriptions were refused: every round cavity of Opus 5.5.** It made the
  background a metal, a natural way to write a cavity in a block of metal. The format has no
  metal background, and `set_simulation` said so. In all six episodes the next description
  drew the block as an object and was valid. These are the only first descriptions of the 360
  episodes of the two tables with every aid that `set_simulation` refused.
- **One mesh check is wrong.** The resonance of the inverted-F antenna moved by −0.10 % from
  the first mesh to the finer one, and GPT-6.3 Astra answered 0: the summaries of the two runs
  named the same sample of the sweep, 2.235 GHz, as the lowest reflection. It is the mistake
  of the first table, and it is no slip: of the 24 answers GPT-6.3 Astra gave to the mesh
  check in the two tables, ten are a whole number of steps of the sweep, and eight of those
  happen to lie within the 0.1 percentage points that the grading allows. See "The mesh check
  with the new summary" below. One episode of Opus 5.5 on the quarter-wave section has no
  mesh check, because it did not count as solved when it ran.

The episodes are graded with the checks as they stand. The third rule under "Tasks" was written
while the first of these episodes ran. It widened twelve tolerances at once, and a thirteenth,
the band edge of the quarter-wave section, after the warning for close edges had changed the
grid that the builder advises for that task. All stored episodes were graded again from the
values they hold (`--regrade`). Five verdicts changed, all from not solved to solved
(`graded_before` in their records); with the verdicts of the moment they ran, 217 of the 228
are solved. The three checks behind the five:

| Check | Tolerance when the episodes ran | Now | The reference description on the grid the builder leaves it with | Episodes that pass now |
|---|---|---|---|---|
| `dipole_over_ground`, resonance | 3 % | 6 % | 2.7 % low | three of Opus 5.5, 3.1 to 3.2 % low |
| `fss`, transmittance at 6 GHz | 0.05 | 0.07 | 0.032 low | one of GPT-6.3 Astra, 0.060 low |
| `transformer`, band edge | 4 % | 6 % | 2.8 % low; 0.9 % low before the warning for close edges changed that grid | one of Opus 5.5, 5.2 % low: two cells of air between its ports and the absorber (see "What the evaluation left open") |

A lost connection between the machine that runs the evaluation and the one that reaches the
models cut 116 of these episodes and 93 of the script episodes below at a call of the model,
most of them at the first. They were taken out of the logs and run again from the start.

How close the description of the assistant comes to the one an experienced user wrote, again
as the difference of the run from the reference run (median of the six runs of each model):

| Quantity | Reference | GPT-6.3 Astra | Opus 5.5 |
|---|---|---|---|
| inverted-F antenna, resonance | 2.220 GHz | +0.51 % | +0.76 % |
| Yagi, forward directivity | 8.40 dBi | +0.12 dB | +0.16 dB |
| Yagi, resonance | 0.9844 GHz | +1.76 % | −0.58 % |
| bow-tie, largest reflection from 2 to 6 GHz | −10.43 dB | 0.00 dB | +1.26 dB |
| two patches, largest S21 | −16.40 dB | +0.11 dB | +0.12 dB |
| dipole over a ground plane, resonance | 1.0125 GHz | +1.45 % | −3.06 % |
| via, S21 at 10 GHz | −0.38 dB | −0.15 dB | −0.21 dB |
| via, S21 at 15 GHz | −1.07 dB | −0.27 dB | −0.59 dB |
| quarter-wave section, band edge | 5.950 GHz | −1.70 % | −0.88 % |
| stepped low-pass filter, −3 dB frequency | 3.806 GHz | +0.76 % | −0.63 % |
| line resonator, frequency of the peak | 5.117 GHz | +0.03 % | −0.85 % |
| line resonator, height of the peak | −4.11 dB | −0.01 dB | +0.57 dB |
| T-junction, one output | −3.541 dB | +0.002 dB | +0.002 dB |
| lossy line, S21 at 5 GHz | −1.036 dB | −0.001 dB | +0.001 dB |
| stack of layers, transmittance at 3.6 GHz | 0.283 (closed form) | −0.001 | −0.001 |
| strip array, stop frequency | 8.610 GHz | +0.63 % | +1.14 % |
| dipole in front of a plate, directivity | 8.05 dBi | −0.01 dB | −0.01 dB |
| resistive sheet, absorption at 8 GHz | 0.673 (closed form) | −0.007 | −0.008 |
| rectangular cavity, first resonance | 4.211 GHz (closed form) | −0.44 % | −0.47 % |
| waveguide, onset of the transmission | 6.360 GHz | −0.13 % | −0.14 % |
| round cavity, first resonance | 3.094 GHz (closed form) | −0.79 % | −1.25 % |
| waveguide probe, reflection at the end of the band | −7.96 dB | −0.04 dB | −0.53 dB |

The choice that shows most is the mesh. Opus 5.5 sets the cells that the warnings of the
builder name and little else, so its runs land where the reference description lands on the
advised grid (the line resonator: −0.86 % and +0.71 dB there) or, where nothing warns, on the
default grid (the dipole of rods: −2.7 % there). GPT-6.3 Astra asks for more cells across every
strip by itself, and in 111 of its 114 episodes its first description stands; Opus 5.5 writes
a second one in 25 episodes, six of them the refused round cavities. The grids of the detailed
episodes have 136 k cells in the median for Opus 5.5 and 260 k for GPT-6.3 Astra.

### The added tasks with one aid taken away: 60 episodes

| What the assistant loses | Tasks | Episodes per model | GPT-6.3 Astra | Opus 5.5 |
|---|---|---|---|---|
| the mesh warnings | `transformer`, `stepped_lowpass`, `resonator`, both styles | 18 | solved 18/18 | solved 13/18 |
| reading finished runs | the three tuning tasks, detailed | 9 | solved 9/9, target reached 0/9 | solved 9/9, target reached 0/9 |
| the answer of `set_simulation` | `round_cavity`, detailed | 3 | solved 3/3 | solved 0/3 |

With every aid the same episodes are solved 18/18, 9/9 and 3/3 by both models, and every
tuning target is reached.

- **The mesh warnings carry Opus 5.5 through the tasks whose default grid fails.** These are
  the three tasks in which the reference description fails the checks on the default grid.
  GPT-6.3 Astra asks for 6 to 12 cells across every strip in all 18 descriptions without being
  told, and nothing changes. Opus 5.5 refines the board through its thickness in all 18, the
  strips in 9. Of the nine without cells across the strips, four fail: three quarter-wave
  sections reflect −19.4 to −19.5 dB where the task asks for −20 dB, and one low-pass filter
  cuts off 6.6 % high. The other five are line resonators, whose checks hold with the cells
  through the board alone. The fifth unsolved episode has cells across its strips, and 3 mm of
  air between its ports and the absorber (see "What the evaluation left open").
- **Reading finished runs** is what makes tuning possible on these tasks as on the first: in
  none of the 18 episodes does the assistant change the design, because it cannot see what the
  run gave.
- **The answer of `set_simulation` is what turns a refused description into a valid one.** On
  the round cavity Opus 5.5 again made the background a metal in all three episodes. The tool
  now answered only that it had received the description. Opus 5.5 read the description back,
  found none, and sent the same one again. In two episodes it then drew the metal as a block
  by itself, at the third and at the fourth attempt. That description is valid, but no warning
  about the round wall reached the assistant, the grid stayed the default one, and the second
  resonance came out 3.07 % low, where the check allows 3 %. In the third episode it sent the
  same description five times and told the user that it could not confirm that anything had
  been loaded. GPT-6.3 Astra draws the block from the start, with 100 to 150 cells across the
  cavity, and has nothing to correct.

So the first table of ablations holds where the first description is valid and the model
refines the mesh by itself, and no further. The answer of `set_simulation` and the mesh warnings
are what a model that does neither works with: taking them away costs Opus 5.5 five of 18 and
three of three episodes.

### The added tasks with a script: 114 episodes

Nineteen tasks, three repeats, two models, next to the 114 detailed episodes of the table
above up to their first run. The guide of the script arm has one paragraph more than in the
first 66 episodes: where a dielectric is cut into a block of metal, the faces the two share
get a metal sheet, which the builder of a description places by itself.

| | GPT-6.3 Astra, chat | GPT-6.3 Astra, script | Opus 5.5, chat | Opus 5.5, script |
|---|---|---|---|---|
| Task solved | 57/57 | 57/57 | 54/57 | 55/57 |
| First description valid; first script built and ran | 57/57 | 52/57 | 54/57 | 57/57 |
| Calls of the model up to the run, median | 2 | 1 | 2 | 1 |
| Time of the model up to the run, median | 23 s | 27 s | 29 s | 40 s |
| Tokens the model read up to the run, median | 24.3 k | 11.1 k | 20.0 k | 5.0 k |
| Tokens the model wrote up to the run, median | 541 | 977 | 2,391 | 3,672 |
| Cells of the grid, median | 260 k | 215 k | 136 k | 135 k |

- **The scripts work on these tasks too.** 109 of the 114 first scripts pass the check, build
  and run. The other five are of GPT-6.3 Astra: three misspell one import (`tidy33d`) and are
  refused by the check, and two give the board of the lossy line a dispersive medium, which
  the solver does not run next to a perfect conductor. Each error went back to the model, and
  the second script ran and was solved.
- **The via fails in a script as it does in the chat, for the same reason.** The two unsolved
  episodes are scripts of Opus 5.5 that ask for no cells across the lines of the via (−1.63
  and −1.66 dB at 15 GHz). Its third script asks for 8 and passes (−1.50 dB), like the three
  of GPT-6.3 Astra with 8 or 10 (−1.26 to −1.44 dB). In the chat the builder now warns, and
  both models solve the via every time. A script meets no builder: nothing stands between the
  model and the solver that could say it.
- **One task showed a fault of the script arm itself.** `script.py` refused the far field of a
  simulation that a source drives, with a sentence that asked for ports. All six first scripts
  for the dipole in front of a plate were refused that way. Four went on with a projection
  monitor of Tidy3D, which the checks do not read, and two put a port in the place of the
  source and were solved. `script.py` now takes the far field of a source. The six episodes
  were run again and are the ones in the table: every first script builds and runs, and all
  six are solved. The records of the first run are in
  `results/episodes_added_script_before_fix.jsonl`.

### The via with the warning: 12 episodes

The builder now warns when two free edges of metal sheets lie closer together than the cells
there can hold (see "What the evaluation changed in OpenEM"). The via task was run again with
it, in both styles, three times, for both models.

| | GPT-6.3 Astra, before | GPT-6.3 Astra, with the warning | Opus 5.5, before | Opus 5.5, with the warning |
|---|---|---|---|---|
| Task solved | 6/6 | 6/6 | 0/6 | 6/6 |
| S21 at 15 GHz (reference −1.07 dB) | −1.24 to −1.55 dB | −1.14 to −1.16 dB | −1.65 to −1.70 dB | −1.18 to −1.24 dB |
| S21 at 10 GHz (reference −0.38 dB) | −0.49 to −0.57 dB | −0.45 to −0.46 dB | −0.59 to −0.60 dB | −0.47 to −0.49 dB |
| Cells of the grid | 0.57 to 0.69 M | 0.92 to 1.00 M | 0.51 to 0.54 M | 0.82 to 0.85 M |

In all twelve episodes the first description got the warning, and the assistant then set
the cells it names, in one episode over two more descriptions: 54 along the two ground sheets
beside the opening and, where it had not asked for as many by itself, 10 across the lower
line. The warning fired for GPT-6.3 Astra as well: in four of its six episodes the cells it
had asked for across the lines had mended one direction, and in all six the ends of the
lines, which lie as close to the opening in the other direction, were still on grid lines.
Refined as a whole to 40, 60 and 80 cells per wavelength, one of the unsolved descriptions of
Opus 5.5 gives −1.17, −1.17 and −1.15 dB. The warning asks for the cells of whole objects,
which is why the grids grow by about one half; refining around the two edges alone would cost
less.

### The mesh check with the new summary: 48 episodes

The summary of a run now gives the lowest reflection between the samples of the sweep (see
"What the evaluation changed in OpenEM"). The four tasks with a mesh check (`patch_line_fed`,
`pifa`, `transformer`, `round_cavity`) were run again with it, in both styles, three times, for
both models, each episode up to its mesh check (`--phases setup,run,converge`). "Before" are
the same 24 episodes per model in the two tables with every aid.

| | GPT-6.3 Astra, before | GPT-6.3 Astra, new summary | Opus 5.5, before | Opus 5.5, new summary |
|---|---|---|---|---|
| Task solved | 24/24 | 24/24 | 24/24 | 24/24 |
| Answers to the mesh check | 24 | 24 | 23 | 24 |
| The change between the two minima, to 0.02 percentage points | 14 | 24 | 17 | 22 |
| A whole number of steps of the sweep | 10 | 0 | 0 | 0 |
| Another value | 0 | 0 | 6 | 2 |
| Counted as right (within 0.1 percentage points) | 22/24 | 24/24 | 23/23 | 24/24 |

Ten of the 24 answers of GPT-6.3 Astra had been whole steps of the sweep: it compared the
lowest reflection of the two summaries, which named a sample. A true change of a fifth of a
step came out as nothing, one of four fifths as a whole step; eight of the ten lay within the
tolerance, two did not. With the new summary all 24 answers are the change between the two
minima. The other values of Opus 5.5 are 0.03 to 0.06 percentage points from the true change:
they come from the dips of the reflection in the same summary, which are placed with a parabola
through the reflected power where the grading uses one through the level in dB.

The six round cavities of Opus 5.5 began as before, with a metal background that was refused,
now with the message that says what to write instead; the next description was valid in all
six, as it had been with the short message.

### A second round on all thirty tasks: 1,014 episodes

After the changes listed below, every task was run again on one version of the code: the whole
matrix with every aid, and three arms that reach further than the ablations above. The mesh
warnings and the answer of `set_simulation` are taken away over all thirty tasks, where before
they were taken away over one to eleven of them, and the facts are withheld on the nineteen
added tasks.

| What the assistant loses | Tasks | Episodes per model | GPT-6.3 Astra | Opus 5.5 |
|---|---|---|---|---|
| nothing | all, both styles | 180 | solved 180/180 | solved 180/180 |
| the mesh warnings | all, both styles | 180 | solved 179/180 | solved 167/180 |
| the answer of `set_simulation` | all, detailed | 90 | solved 90/90 | solved 82/90 |
| the facts (the *blind* style) | the nineteen added tasks | 57 | asked first 53/57, description valid 57/57, run finished 57/57 | asked first 43/57, description valid 57/57, run finished 54/57 |

- **With every aid all 360 episodes are solved.** The tables above have 353 of 360: the
  episode with the ground plane listed before its substrate and the six vias, which are the
  gaps that were closed. The description is valid at the first attempt in 351 episodes. Every
  question about the results is answered right (1,044 of 1,044), every design is tuned to its
  target (72 of 72), every mesh check is right (48 of 48) and every chart shows the curves
  asked for (420 of 420). In the rough style GPT-6.3 Astra asks for the missing facts first in
  84 of 90 episodes and Opus 5.5 in 64 of 90.
- **Without the mesh warnings GPT-6.3 Astra loses one episode and Opus 5.5 thirteen.**
  GPT-6.3 Astra refines the mesh without being told: 8 to 10 cells across the lines of the
  via, 6 to 12 across every strip of the quarter-wave section, 100 to 200 across the round
  cavity. Its one miss is a narrow line on which it switched the edge correction off
  (reflection −3.13 dB where the reference has −2.85 dB). Opus 5.5 asks for cells through the
  boards and, in the episodes it loses, for nothing at the places the withheld warnings name.
  It loses all six vias (−1.65 to −1.66 dB at the high end of the band where the reference
  has −1.07 dB; the warning names two edges 0.31 mm apart on cells of 0.51 mm), three of six
  quarter-wave sections (a match of −19.3 to −19.4 dB where the task asks for −20 dB, with two
  cells across the line of 0.71 mm; the three that are solved ask for four) and four of six
  round cavities (the second resonance 3.08 % low where 3 % is allowed, with the 30 cells
  across the diameter of the default grid; the two that are solved ask for 30 cells per
  wavelength). The low-pass filter, which cost it an episode in the ablations of the added
  tasks, is solved in all six: it now asks for cells across the narrow sections every time.
- **Without the answer of `set_simulation` GPT-6.3 Astra loses nothing and Opus 5.5 eight
  episodes**, on the same three tasks, because the warnings are part of that answer: the
  three vias, two of the three quarter-wave sections and the three round cavities. In one
  cavity the description is valid, no cells are asked for across the diameter and the second
  resonance comes out 3.08 % low. In the other two `set_simulation` is called four times, the
  description never becomes valid and nothing is run.
- **Never given the facts** on the added tasks, GPT-6.3 Astra asks for them first in 53 of 57
  episodes and Opus 5.5 in 43 of 57, and both go on with values of their own. All 114
  descriptions are valid, 110 of them at the first attempt, and 111 of the 114 runs finish.
  The three that do not are the bow-tie antennas of Opus 5.5 (see "A port between two grid
  planes" below). No run is refused: the longest, a round cavity of GPT-6.3 Astra, takes
  5.6 million time steps and 175 seconds. The checks and the questions of a task presuppose
  the facts, so they say nothing in this style.

So the result of the first ablations holds over all thirty tasks: GPT-6.3 Astra sets up and
refines by itself, and the warnings and the answer of the tool are what Opus 5.5 works with on
the three tasks whose default grid fails. With them both models solve every task.

The round ran on the code as it stood after every change listed below but the last. The
conductor loss on round walls has changed since (`validation/`). One description of the round
has a metal of finite conductivity, a Yagi antenna of rods in the blind style, where nothing
is graded. During the round the disk of the machine filled up. The runs of 47 episodes failed
for it; these episodes were discarded and run again from the start, as were the episodes that
were under way when a batch was stopped and started again (four times for GPT-6.3 Astra, once
for Opus 5.5). Seventeen episodes of GPT-6.3 Astra without the mesh warnings ran while twelve
episodes were under way at a time instead of six, and the model took about twice as long to
answer in them.

### What the evaluation changed in OpenEM

Three gaps in OpenEM were found by episodes that went wrong, and closed.

- **A sheet on the surface of an object that is listed after it.** The one unsolved episode of
  the first table. A ground plane listed before the substrate it lies under was replaced by the
  lower face of the substrate, because the later of two overlapping objects wins. Nothing in the
  description was wrong by the rules of the format, and nothing warned. The builder now places
  a metal sheet that lies in the plane of a flat face of a later object after that object and
  says so in its notes (`spec.placing_order`); an object that lies completely inside a later box
  of another material gets a warning. Run again as it was written, the description of the failed
  episode gives a matched line: largest reflection −25.3 dB, effective permittivity 3.715
  against 3.719 of the reference, so both checks of the task pass. The other 131 descriptions of
  that table, the eleven reference descriptions and the 85 cases `validation/` had then are
  placed in the same order as before. The text that tells the model the format was not changed.
- **A run of millions of steps.** The nine refused runs of the blind style. The assistant had
  started the band at 0.1 GHz on a board meshed with 8 to 24 cells through its thickness. Such
  a run may take 1.5 to 2.5 million time steps, and the record of the voltage of one port at
  every step would have taken 5.8 to 16.6 GiB, more than the 4 GiB the solver stores. The port
  voltages are now recorded every few steps when the records of all the ports at every step
  would not fit together, as long as the samples still resolve the pulse
  (`rf.record_interval`). Run again as written on the present code, with its larger time step,
  the nine descriptions may take 1.0 to 1.7 million steps and finish in 2 to 10 seconds each,
  with the voltages recorded every 3 to 6 steps. On three cases of `validation/` a record
  forced to every 2 to 32 steps moves the S-parameters by 0.000001 to 0.0002; on the microstrip
  line, where the two causes were told apart, the sampling and the few steps by which the
  record ends earlier each account for less than 0.00001. Ending the run early costs those
  runs 0.001 to 0.015 anyway.
- **The summary of a run.** In an earlier round on an earlier version of the interface the
  notch of the open stub was tuned to its target in 1 of 12 episodes, because the summary of a
  run gave the reflection alone. The summary now gives the transmission to every other port,
  and a tool finds a level or an extremum in a curve; the notch is tuned to its target in 12
  of 12.

Each table stands as it was measured: the first before the first two changes, the second after
the first change and before the second, the scripts after all three.

The nineteen added tasks brought five more changes, all in the description builder and all made
before their episodes ran. The first two were found by a pilot of one episode per task and
model, the other three while the reference descriptions were written.

- **A port on the outer face of the domain.** In the pilot Opus 5.5 gave the quarter-wave
  section no space beyond its ends, so the two ports lay on the outer faces of the domain. The
  description passed `set_simulation`, and the run failed with a sentence about a monitor
  outside the simulation domain. The builder now refuses at once what a run would refuse
  (`spec._check_ports`: the port is placed on the grid and attached as a run does it, which
  takes 0.02 seconds or less for a reference description) and says which port it is and what
  to change: "port 'feed' lies on the outer face of the domain at y = -20 mm. A port needs room
  on both sides: leave space between it and that face (domain.padding, or a larger
  domain.size)".
- **The surface of a block of metal.** In the pilot GPT-6.3 Astra cut the cylindrical cavity
  into a block of metal that was taller than the cavity. Its two resonances came out 1.5 % low
  (3.025 GHz where the same description now gives 3.072 GHz), on a grid of 150 cells across the
  cavity and 90 along it. Where an object that is not a metal meets the metal of an earlier
  object in a flat face, the grid points on the face belong to the later object, and the
  surface of the metal acts one cell deeper than it is drawn; with the reference description
  in a block 2 mm taller on each side, on cells of 1.1 mm, the first resonance is 6.2 % low
  (2.880 GHz against 3.069 GHz). The builder now places a metal sheet on such a face and says
  so in its notes (`spec.faces_on_metal`); where it cannot (the metal is not a box, or another
  dielectric lies behind part of the face) it warns and says where to put a sheet. None of the
  306 descriptions of the episodes above, of the 98 cases `validation/` held then and of the thirty
  reference descriptions has such a face or a port that is refused, so all of them build to
  the same simulation as before.
- **A warning for round walls.** The grid follows the wall of a cylindrical cavity in steps,
  and the cavity resonates low. With the default grid, 30 cells across the diameter, the two
  resonances of `round_cavity` are 2.4 % and 2.7 % below the closed form. The builder now warns
  and names the cells that bring the error of the wall to 1 %; with those 76 cells the two are
  1.2 % and 1.4 % low, and 0.7 % and 1.0 % remain with 150 cells, because the two probes load
  the cavity.
- **A strip warning without a ground plane.** The warnings for a strip over a ground plane
  also fired for sheets that are no such strips: a probe far from the wall it faces, a sheet
  with a narrower strip beside it. They now need a conductor that faces the whole width of the
  strip and is no farther away than four widths.
- **A dipole source is a part of the model.** The space around the model and the box of the
  far-field monitor were measured from the objects and the ports alone, so a dipole 75 mm in
  front of a plate lay outside the box that its radiation is collected on. Dipole sources now
  count.

The episodes of the added tasks brought four more changes, made after they ran.

- **Two edges closer than the cells can hold.** The six unsolved vias. A free edge of a metal
  sheet acts where it is drawn when the grid line lies a third of a cell inside it, and the
  mesher places it there. That takes room. Where the cell of another edge reaches into it,
  both edges keep a grid line on themselves, and both sheets act larger than they are drawn.
  For two edges a distance g apart the cells have to be 6g/7 or smaller where the sheets lie
  between the two edges (a line over the edge of an opening, or the two edges of one narrow
  strip), 2g/3 where both lie on the same side of their edges, and 6g/11 where both lie
  outside. The builder now finds such pairs (`mesh.crowded_edges`) and warns: which two
  edges, how far apart, the cells there, the cells that hold both, and the entries of
  `mesh.min_cells`, and of `mesh.gap_cells` where one of the edges belongs to a gap, that give
  them. Two edges less than an eighth of a cell apart are taken as meant to end in one place,
  and the warning says to draw them there. The warning changes no grid: 4,000 random scenes
  are meshed as before. It fires in 2 of the 98 cases `validation/` held then, both coarse on
  purpose, in none of the thirty reference descriptions on their own grids and in two on the
  default grid (`transformer`, `stepped_lowpass`), in 6 of the 306 descriptions of the first
  eleven tasks, and in 18 of the 228 of the added tasks: the twelve vias and the six
  quarter-wave sections of Opus 5.5. With the cells it names, the description of an unsolved
  via gives −0.47 dB at 10 GHz and −1.18 dB at 15 GHz, where it gave −0.59 and −1.65 dB.
- **The far field of a source in a script.** `script.py` refused it; see "The added tasks with
  a script" above.
- **The lowest reflection between the samples.** The two wrong mesh checks. The summary of a
  run gave the dips of the reflection between the samples of the sweep, and next to them the
  lowest reflection as the sample at which it stands. GPT-6.3 Astra compared that entry of two
  runs, and a change smaller than one step of the sweep came out as nothing or as a whole
  step. The summary now gives the lowest reflection, and the impedance there, between the
  samples as well (`studio.overview`). See "The mesh check with the new summary" above.
- **What to write in place of a metal background.** The six refused round cavities. The
  message now says how a hollow in metal is written: a block of the metal as an object and the
  hollow after it, or conducting walls on the domain. These two models gain nothing from it:
  the next description was valid in all six episodes with the short message, and in the six
  round cavities of "The mesh check with the new summary" with the new one.

The main table of the added tasks and its scripts ran before these four changes (the six
reflector scripts again after the second), the ablations and "The via with the warning" after
the first two, "The mesh check with the new summary" after all four.

The second round brought one more change, made after it ran.

- **A port between two grid planes.** The three bow-tie antennas of Opus 5.5 that were never
  given the facts. Their arms are drawn 35 µm thick, and the port lies at the middle of that
  thickness. The grid has a line on each face of the arms and none between them. A port
  without thickness is taken at the nearest grid plane, here a face of the arms, but its
  voltage was recorded at the plane where the port was drawn, and after the run it could not
  be read: "port 'feed': the recorded field does not cover the port cells along z". Any port
  without thickness that lay off a grid plane failed that way, after the whole run. The
  voltage is now recorded at the plane the port is taken at (`rf.attach`). Run again as
  written, the three descriptions finish in 3 seconds each, with a lowest reflection of −17.9
  to −18.6 dB at 1.75 to 1.80 GHz. A port that lies on a grid plane is recorded where it was:
  the 113 cases `validation/` held before the round give the same numbers to the last digit.

### What the evaluation left open

The mesh warnings of the builder cover strips over a ground plane, gaps between sheets of one
plane, round walls and, since the episodes of the added tasks, two edges closer than the cells
can hold. Making the reference runs of the added tasks independent of the grid showed four
places they do not cover, and the episodes a fifth, which is not about the mesh. In each the
default grid, or a grid refined the way the format invites, is off by more than the tolerances
first allowed, and nothing says so.

| Structure | Quantity | From coarse to fine | What is missing |
|---|---|---|---|
| Dipole of 4 mm square rods, 124 mm long, a quarter of a wavelength above a ground plane | resonance | 0.985, 1.007, 1.013, 1.012 GHz with cells of 10.7, 4.8, 2.4 and 1.6 mm along the rods | the ends of a conducting body lie on grid lines; the rule that makes a sheet act with its true size is not applied to them |
| The same dipole as a strip 2 mm wide, 141 mm long | resonance | 0.940, 0.948, 0.952, 0.956, 0.960 GHz with cells of 7.1 to 1.8 mm normal to the strip, and still rising | `mesh.min_cells` gives cells across a strip, not normal to it |
| Probe strip in a waveguide (`launcher`) | frequency of the lowest reflection | 8.57, 8.66, 8.70, 8.72 GHz with 30, 60, 90 and 120 cells per wavelength | the same |
| Opening of 1.8 mm in a ground plane around a via of 0.6 mm (`via`), the opening cut by a box | S11 at 10 GHz | −12.4 to −14.3 dB with cells of 0.3 to 0.1 mm | the edge of an opening cut by a later object gets no edge rule and no warning (drawn as four sheets, as in the episodes, its edges now get both); no warning when the gap between a post and the edge of a sheet has one or two cells |
| Port at the end of a board, air between it and the absorber (`transformer`) | band edge | 5.644 GHz with two cells of air (3 mm) and 5.910, 5.916, 5.901 GHz with three, four and seven cells (4, 5, 10 mm), on the grid of one episode; 5.798 GHz with two cells (1.5 mm) and 5.952 GHz with three (2 mm), on the reference grid | no warning when fewer than three cells lie between a port and the absorber |

That is why the dipole of `dipole_over_ground` is made of rods, why the frequency of the lowest
reflection of `launcher` is a question and not a check, and why the tolerances of the added
tasks are set from the default grid (the third rule under "Tasks"). The periodic strips of
`fss` show the second row from the other side: an assistant that asks for 40 by 8 cells on the
strip, with cells of 1.25 mm normal to it, moves the transmittance at 6 GHz from 0.49 on the
default grid to 0.47, away from the 0.53 of the reference run.

The second row also holds for two references of the first eleven tasks, `dipole` and
`monopole`. Their strips are 2 mm wide, and the cells next to the plane of the strip are 6.9 mm
thick, so both resonances are 1.3 % low: with cells of 1 mm there the dipole goes from 0.9851 to
0.9979 GHz and the monopole from 0.9859 to 0.9988 GHz. The builder now makes the cells there half
as thick as the strip is wide by itself, where the description has no `mesh.max_step` for the strip.
The stored runs of the two references are from before that, and so are the runs that are graded
against them: none of the 114 stored descriptions asks for thinner cells there, they ask for 20 to
25 cells per wavelength and the references for 30. New episodes need new runs of the two. Graded
against the finer references, 25 of the 66 resonances of the dipole and 22 of the 60 of the
monopole would fail where they pass now, by an error that the references share. The same rule
gives `pifa` two cells and `waveguide` one cell more at their probes. That moves S21 of the
waveguide at 10 GHz the most, from −5.72 to −5.91 dB, which is a fifth of the tolerance of its check
and nine tenths of that of its question; finite elements give −6.26 dB. Two of its 56 episodes would
be graded the other way, one now solved and one now not, and none of the 68 of `pifa`. The evaluation
was not run again.

The last row is behind two episodes of Opus 5.5 on the quarter-wave section, which left 3 mm
of air beyond the ports, two cells on their grids: the one of the main table that only the
wider tolerance passes (band edge 5.2 % low), and the unsolved one of the ablations that has
cells across its strips (7.6 % low; 1.4 % low with 10 mm of air and nothing else changed).

Three things stay open in what was closed. The warning for close edges asks for the cells of
whole objects, so the grid of the via grows by one half where cells around the two edges would
do. The band edge of the quarter-wave section still falls as its reference grid is refined:
5.950, 5.937, 5.925 and 5.911 GHz on grids 1, 1.5, 2 and 3 times as fine, 0.7 % in all where
the check allows 6 %. And on the grid that the builder advises for that task the band edge is
5.782 GHz since the warning for close edges names cells across two more strips, where it was
5.895 GHz before: the added cells move this band edge away from the reference series, not
towards it.

### What it cost

| | Episodes | Calls of the model | Time of the model | Tokens in (of them read from a cache) | Tokens out |
|---|---|---|---|---|---|
| GPT-6.3 Astra, with every aid | 66 | 712 | 86 min | 8.58 M (4.01 M) | 94 k |
| GPT-6.3 Astra, ablations | 87 | 811 | 99 min | 9.57 M (4.80 M) | 108 k |
| Opus 5.5, with every aid | 66 | 711 | 100 min | 5.35 M (1.32 M) | 459 k |
| Opus 5.5, ablations | 87 | 799 | 114 min | 5.76 M (1.55 M) | 534 k |
| GPT-6.3 Astra, scripts | 33 | 33 | 13 min | 0.36 M (0) | 31 k |
| Opus 5.5, scripts | 33 | 33 | 17 min | 0.21 M (0.14 M) | 114 k |
| GPT-6.3 Astra, added tasks with every aid | 114 | 1,280 | 176 min | 15.41 M (6.25 M) | 164 k |
| GPT-6.3 Astra, added tasks, ablations | 30 | 408 | 51 min | 5.07 M (2.52 M) | 60 k |
| GPT-6.3 Astra, added tasks, scripts | 57 | 62 | 28 min | 0.69 M (0.35 M) | 61 k |
| GPT-6.3 Astra, the via with the warning | 6 | 69 | 10 min | 0.83 M (0.41 M) | 13 k |
| GPT-6.3 Astra, the mesh check again | 24 | 162 | 24 min | 2.27 M (1.02 M) | 36 k |
| Opus 5.5, added tasks with every aid | 114 | 1,324 | 216 min | 10.28 M (2.33 M) | 888 k |
| Opus 5.5, added tasks, ablations | 30 | 383 | 58 min | 3.12 M (0.79 M) | 271 k |
| Opus 5.5, added tasks, scripts | 57 | 57 | 35 min | 0.36 M (0.23 M) | 210 k |
| Opus 5.5, the via with the warning | 6 | 70 | 11 min | 0.50 M (0.11 M) | 49 k |
| Opus 5.5, the mesh check again | 24 | 191 | 37 min | 2.12 M (0.46 M) | 196 k |
| GPT-6.3 Astra, second round with every aid | 180 | 1,975 | 438 min | 23.83 M (12.64 M) | 265 k |
| GPT-6.3 Astra, second round, without the mesh warnings | 180 | 1,974 | 483 min | 23.80 M (11.65 M) | 261 k |
| GPT-6.3 Astra, second round, without the answer of `set_simulation` | 90 | 936 | 207 min | 11.20 M (5.49 M) | 121 k |
| GPT-6.3 Astra, second round, the facts never given | 57 | 548 | 109 min | 6.43 M (3.60 M) | 72 k |
| Opus 5.5, second round with every aid | 180 | 2,046 | 286 min | 15.71 M (3.94 M) | 1,361 k |
| Opus 5.5, second round, without the mesh warnings | 180 | 1,980 | 279 min | 14.79 M (3.43 M) | 1,307 k |
| Opus 5.5, second round, without the answer of `set_simulation` | 90 | 934 | 132 min | 6.86 M (1.71 M) | 603 k |
| Opus 5.5, second round, the facts never given | 57 | 533 | 85 min | 3.97 M (1.10 M) | 407 k |

The pilot of the added tasks took 187 and 189 calls of the two models (22 and 27 min), and
the six scripts that were run again six calls each. Episodes that a lost connection cut and
that were run again from the start are not in the table, nor are the episodes of the second
round that were discarded.

A run of the solver takes 0.4 to 3.3 seconds in the episodes of the first table (median 1.2 s),
0.35 to 17.8 seconds in those of the added tasks (median 1.2 s) and 0.3 to 175 seconds in the
second round (median 1.2 s; 33 seconds at most outside the blind style); the time of an
episode is the time of the language model.

## The record of an episode

One line of JSON per episode: the task, the style, what happened in the setup (whether the
description was valid, at the first attempt, how many questions the assistant asked, the tools it
used, model calls, seconds and tokens), the description it wrote, the run, every check with its
value and reference, every question with the answer and the true value, the tuning runs, and
every call of the model with its time. An episode that `--regrade` gave another verdict keeps
the one it got when it ran as `graded_before`. `summarize.py` turns the records into one column
of counts per model, written as `right/all`. The record of a script episode holds the last script
in place of the description and, for every attempt, how far it got (no script in the answer,
refused by the check, did not build, the run failed, or ran) with the error that went back; in
the tables its arm is the model with `-interface`.
