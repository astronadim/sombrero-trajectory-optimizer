# Data

## Run Records of the Second Version (`data/runs/`)

The record of every optimization run behind the numbers of the second version of the paper (arXiv:2608.11113v2): 1,191 runs in 33 stage folders, `data/runs/<stage>/<run>/`, where a stage is a batch of runs launched together. These are the 1,012 final runs mentioned in the Methods section; 64 earlier runs of the same model (stages `headscout`, `scout100b`, `scouthot` and `scouthot2`); and 115 additional runs made afterwards (stages `finfloor80`, `finfloor100`, `finfloorhi2` to `finfloorhi5` and `fingap` to `fingap5`). The additional runs hold the perihelion at 0.80 or 1.00 AU or cover five cases with 100 kg of payload that had no run before. For each case, the paper reports the best design over all its runs.

Each run folder contains:

| File | Content |
|---|---|
| `run_record.json` | the run as recorded at the end, including the run ID, design and search settings, package versions, wall time, the best design's payload, flight time, perihelion, powers, masses and flags, its chromosome and the CMA-ES restarts |
| `best_chromosome.json` | the best design in the following order: launch energy (C3, km²/s²), launch angle (rad), mass fraction of payload and propellant at launch, network weights, specific impulse (in units of 1,000 s) and power cap relative to array power at 1 AU |
| `fitness-statistics.csv.gz` | the fitness statistics of every generation |
| `config.json` | the run's settings as a config for `run.py`, rebuilt for this release from the run's ID and record |

`index.csv` lists one run per line, with the following columns:

- `stage` and `run`: stage and run folder
- `label`: the record's `run_id` with `-JGA` or `-noJGA` appended, which encodes the run's settings (not the shorter `label` field of the record)
- `route`: `JGA`, or `direct` without the gravity assist
- `alpha_pp_ref_W_kg`: reference specific power of the power processing in W/kg (556 for direct drive, 169 for conventional and 1,429 for a lighter power processing in 56 runs, which the paper does not report)
- `payload_goal_kg`: payload goal (kg)
- `flight_time_target_yr`: flight-time target (years, 0.01 below the round number)
- `constraint`: constraint code (see below)
- `init`: start (`cold` from random controllers or `warm` from an earlier design)
- `M_sim`: provisional factor (`electric_propulsion.technology_factor`)
- `M`: factor M of the run's best design
- `usable` and `not_usable_because`: whether the run is usable (see below) and, if not, why
- `payload_sim_kg`: simulated payload (kg)
- `t_200AU_yr`: time to 200 AU (years)
- `r_perihelion_AU`: perihelion (AU)
- `simulations`: number of simulations

Constraint codes: `free` (none); `T<n>` (cell temperature is limited to n °C through the upper bound of the power cap); `floor<nnn>` (perihelion is at least nnn/100 AU); `isp4500` (specific impulse is at most 4,500 s). All runs keep the perihelion between 0.20 and 0.70 AU, except under `floor<nnn>`: there the lower limit is nnn/100 AU, and for `floor080` and `floor100` the upper limit is 0.10 AU above it (`R_SolarOBerth_Design` and `R_SolarOberth_UpperBound` in the configs). In the `scouthot` and `scouthot2` stages, which are coded `free`, the power cap was limited to 6.1 instead of 11.18 (see `cap_bounds` in their configs). Only five of their runs, all at 1,429 W/kg, fall within 3% of this limit.

The folder names of the stages and runs are the identifiers under which the runs were launched. They need not be decoded, because `index.csv` lists the settings and the result of every run in named columns. A run's name begins with its kind. Those with the kinds `fc`, `fcc` and `flc` started from random controllers; those with the kinds `fp`, `fq` and `flq` continued their best designs once; and those with `cl` before the seed (in `fincold2`) continued the best of these once more. The gap in Supplementary Table S7 compares the best of these runs with the best design of the case.

A run is considered usable if its best design arrives before the target time, if there is sufficient room for the payload goal, if the perihelion and power cap remain within their specified limits, if the payload stage of the fitness function is reached, and if no warning flags are raised in its record (the mass guard or another thrust guard bound, the controller's angle input wrapped, or Jupiter's distance not reached, which also marks a flight stopped by the perihelion guard at 0.15 AU). Of the 1,191 runs, 1,190 are usable; the remaining one (`finfront/fcj22dg1000_s25042_1de831`) was stopped by the mass guard, the simulation's lower limit of 10 kg on the payload.

The designs in Table 2 are the best runs of their respective cases: `fincont3/fkdj25dg1000_s38042_76d8ee` (direct drive) and `fincont3/fkdj25cg1000_s38042_2c5c7a` (conventional). The files `configs/jga_25y_*.json` carry their flight settings, together with the search settings of the paper's runs from random controllers except the seed. The continuations of these two runs in `fincont4` found no better design and hold the same ones.

To fly the best design of any run:

```bash
python run.py simulate -c data/runs/<stage>/<run>/config.json -chr data/runs/<stage>/<run>/best_chromosome.json
```

For this release, the best design of each run was flown again using this command and the released code on a Windows 11 computer with Python 3.14.2, NumPy 2.4.2, SciPy 1.17.0 and PyTorch 2.10.0. The runs were performed on three computers. The 777 runs made on two of these computers with Python 3.14 and NumPy 2.4 reproduce the payload and arrival time of their records exactly. Among these are the 115 additional runs made on the computer used for the re-flights. Of the 414 runs performed on the third computer using Python 3.12.6, NumPy 2.0.2, SciPy 1.14.1 and PyTorch 2.5.1 (for the stages `finladder`, `finladder2`, `finladder3`, `finlight`, `headscout` and `scout100b`), 53 reproduce exactly, and all lie within 0.15 kg of payload and 4.7 hours of arrival time; their factor M changes by less than 0.005%. Ten of these then arrive up to 1.2 hours after their target time, which is 0.01 years below the round number of years. The `usable` flag is judged on the record, not on these re-flights. These differences persist when these runs are flown with NumPy 2.0.2, SciPy 1.14.1 and PyTorch 2.5.1 and, for the eight runs tested, with the code of their own commit. Therefore, the differences do not originate from the code or these package versions; their cause was not identified.

Two searches were also run again with `optimize`, the released code and pycma 4.6.0 in the environment of these re-flights. They are the best searches from random controllers of the two cases in Table 2, `fincold/fcj25dg1000_s25042_8f0959` and `fincold2/fccj25cg1000_s29042_43e394`, which were made with Python 3.14.5 and NumPy 2.4.4. Both reproduce their records bit for bit, including the statistics of all 3,000 generations.

Each record's `code.commit` refers to a commit in the development repository, which is not public. The `dirty` field indicates the 699 runs that were performed with uncommitted changes. The re-flights with the released code serve as a check for each record. For runs that start from an earlier design, the `init.warm_start_chromosome_path` value in the `config.json` file is null; the record only names the starting design by a file in the development repository, which is not included. With such a config, `optimize` starts from random controllers, so it does not repeat the run. The record's `config_path` also names a file of the development repository, and the records of the 80 runs from random controllers name a starting design there that they did not use.

Some fields in the records require a note:

- In all runs, the specific impulse and the power cap are genes (`free_Isp` and `free_cap` in the config, within `Isp_bounds` and `cap_bounds`); the values of the best design are in `best.chosen`. The fixed `Isp` and `power_cap_ratio` of the config and of the record's `design` block, as well as `Isp_6000` and `cap_4` in its `label` (`Isp-6000` and `cap-4` in its `run_id`), are not used.
- Also not used are `fitness.R_SolarOberth_LowerBound` of the config (0.25; with `oberth_shape` `flat`, the lower limit of the perihelion is `R_SolarOBerth_Design`) and `design.alpha_SEP_W_kg` of the record (200, the specific power of the first version's mass model). The `launch_intervals` of the config are the ranges of the random initial designs; the CMA-ES search admits launch energies from 0 to 150 km²/s², launch angles from −30° to 0° and mass fractions of payload and propellant from 0.05 to 0.69.
- `design.m_payload_target_kg` is 1,000 kg in all records. The payload goal that sets M is `fitness.factor_goal_kg` in the config and `payload_goal_kg` in `index.csv` (100 kg in 428 runs).
- Power processing is sized at the cap gene, `best.chosen.power_cap_ratio` times `best.P_1AU_kW`. `best.P_rated_kW` is the highest power that the flight reaches. This stays below the cap in the 39 runs whose flights never reach their power cap (`flags.cap_active_days` is 0): the 38 runs held at 1.00 AU and `fincold/fcj18dg1000_s25042_b776b9`.
- `best.thrust_on_fraction` is the share of the flight's recorded time samples with thrust, not the share of the flight time.
- For all 38 runs held at 1.00 AU (constraint `floor100`), both the record and `index.csv` show the launch at 1.00 AU as perihelion. After the first aphelion, their solar pass lies between 1.000 and 1.008 AU.
- The records are as written at the end of each run, without the fields of options of the development code that no run used and that this release leaves out.
- Eight runs (`shj16d`, `shj16s`, `shj18d`, `shj18s` and `shj20d` in `scouthot`; and `shj15d`, `shj15s` and `shj16d` in `scouthot2`), which continued stopped runs from their best design, have records, statistics and simulation counts that only cover the continuation.

## Excel Artifacts of the First Version (`data/paper_artifacts/`)

Excel exports from the original optimization campaigns of the first version of the paper (arXiv:2608.11113v1). They are cross-check artifacts, not the authoritative source of paper results: reproduce the trajectories with `run.py simulate` and the provided configs and chromosomes.

| Curated Name | Original Name | Case |
|---|---|---|
| `jga_fittest_solution.xlsx` | `7.1_JGA_fittest_solution.xlsx` | JGA reference trajectory (Table 5 of the first version) |
| `nojga_fittest_solution.xlsx` | `5.5_noJGA_fittest_solution.xlsx` | Direct reference trajectory (Table 6 of the first version) |

Notes:

- Scalar columns (payload mass, flight time, fitness score, power) are the campaigns' own outputs and correspond to the paper quantities (see the JGA payload note below). They record the campaign settings (`rtol = atol = 1e-5`) and the campaign EA hyperparameters (`mutation_rate = 0.1`; `mutation_std_dev = 0.1` for the JGA campaign, `1` for the direct campaign), which differ from the example values in the shipped configs; re-simulating with the shipped configs reproduces them within the ~1% band (see `docs/reproducibility_scope.md`).
- The chromosome stored in each artifact is identical to the corresponding `configs/best_chromosome_*.json` (the JSON chromosomes were transcribed from these exports).
- Re-simulating the published 4-significant-figure chromosomes reproduces the direct case to four significant figures. For the JGA case, this artifact records 3,110.7 kg, and re-simulation yields approximately 3,110 kg. This compares with the 3,083 kg reported in the first version, a difference of 0.9%, which is within the ~1% band.
- Array-valued columns (state vectors, chromosome) may appear as stringified lists in single cells, an artifact of the `pandas.DataFrame.to_excel()` export; array values are fixed-format strings with 4 significant figures (numpy print options), while scalar columns are full precision.
- The original file names encode the approximate fitness score at export.
