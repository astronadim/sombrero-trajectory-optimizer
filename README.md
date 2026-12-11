# SOMBRERO

**Solar Oberth Maneuver By Realisation of EvolutionaRy Optimisation**

Evolutionary neurocontroller for optimizing low-thrust Solar Electric Propulsion (SEP) Solar Oberth Maneuver (SOM) trajectories.
This code accompanies the paper:

> Maraqten, N., van Lynden, W., Gómez de Olea Ballester, C., Herdrich, G., & Hein, A. M. (2026).
> *High-temperature photovoltaics for solar-electric Oberth maneuvers:
> ton-class payload feasibility for interstellar-precursor missions.*
> Preprint, [arXiv:2608.11113](https://arxiv.org/abs/2608.11113).

**For scientific results and conclusions, cite the paper (see [Citation](#citation)).**

Release v2.0.0 adds the code, configurations, optimized designs and run records behind the second version of the paper (arXiv:2608.11113v2). The reference trajectories of the first version (arXiv:2608.11113v1, release v1.0.0) remain in the repository and can still be reproduced.

---

## What This Repository Reproduces

### The Two Designs of Table 2 (Second Version of the Paper)

Both designs carry one ton of scientific payload to 200 astronomical units (AU) in 25 years with a Jupiter gravity assist: one uses direct drive and the other uses conventional power processing. Each design is reconstructed by a single forward simulation of the provided optimized chromosome (launch conditions, mass fraction of payload and propellant, network weights, specific impulse and power cap), not by a new optimization.

| Case | M | α_A (W/kg) | α_PP (W/kg) | Config | Chromosome |
|------|---|------------|-------------|--------|------------|
| Direct drive | 1.07 | 120 | 595 | `configs/jga_25y_direct_drive.json` | `configs/best_chromosome_jga_25y_direct_drive.json` |
| Conventional | 1.82 | 204 | 308 | `configs/jga_25y_conventional.json` | `configs/best_chromosome_jga_25y_conventional.json` |

M is the specific power maturation factor, which is the factor by which the specific powers of the reference hardware must rise for the design to carry one ton. For solar arrays, the reference specific power is 112 W/kg, and for power processing, it is 556 W/kg for direct drive and 169 W/kg for conventional. α_A and α_PP in the table are these reference specific powers multiplied by M.

The simulation fixes the specific powers at a provisional factor, M_sim (`electric_propulsion.technology_factor`: 1.45 and 2.3), at which the mass of the arrays and power processing is m_EPS,sim and the flight leaves a simulated payload m_pl,sim of 1,707 and 1,609 kg. Since the flight does not depend on how the launch mass is split between the payload and the power system, M is given exactly: M = M_sim · m_EPS,sim / m_EPS, where m_EPS = m_EPS,sim + m_pl,sim − 1,000 kg is the mass left for arrays and power processing with one ton of payload (see Methods, Specific Power Maturation Factor).

The `simulate` mode prints M and the two specific powers, as well as the specific impulse, the array power at 1 AU (`P_0`), the power cap (the maximum power supplied), the masses of the arrays and power processing at M, and the velocity change due to the gravity assist. The `summary.json` file written to `outputs/` also contains the launch, propellant and structural masses, as well as the velocity increment due to electric propulsion. It also provides m_pl,sim and m_EPS,sim as `m_payload` and `m_EPS` respectively.

### Reference Trajectories of the First Version (Release v1.0.0)

Hot-start reconstruction of the two reference trajectories of the first version of the paper: a single forward simulation with the provided optimized chromosome (neural-network weights), not a re-run of the evolutionary optimization.

| Case | Config | Chromosome | Paper Payload | Paper t_200AU |
|------|--------|------------|---------------|---------------|
| JGA (Jupiter Gravity Assist) | `configs/paper_jga.json` | `configs/best_chromosome_jga.json` | 3,083 kg | 24.97 yr |
| Direct (no JGA) | `configs/paper_nojga.json` | `configs/best_chromosome_nojga.json` | 1,551 kg | 24.34 yr |

Scalar outputs may vary within ~1% of paper values (4-significant-figure chromosomes, platform/library differences). Re-running `simulate` reproduces the direct case to four significant figures; the JGA case yields a payload of about 3,110 kg (+0.9% relative to the paper value; see `data/README.md`). The release does not claim independent rediscovery of the optima via `optimize`, nor bit-exact cross-platform reproduction. Details: [docs/reproducibility_scope.md](docs/reproducibility_scope.md).

---

## Installation

Python >= 3.10.

```bash
git clone https://github.com/astronadim/sombrero-trajectory-optimizer.git
cd sombrero-trajectory-optimizer
python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

---

## Quickstart

```bash
# Designs of Table 2 (second version of the paper)
python run.py simulate -c configs/jga_25y_direct_drive.json -chr configs/best_chromosome_jga_25y_direct_drive.json
python run.py simulate -c configs/jga_25y_conventional.json -chr configs/best_chromosome_jga_25y_conventional.json

# Reference trajectories of the first version: direct trajectory (no JGA)
python run.py simulate -c configs/paper_nojga.json -chr configs/best_chromosome_nojga.json

# Reference trajectories of the first version: Jupiter Gravity Assist trajectory
python run.py simulate -c configs/paper_jga.json -chr configs/best_chromosome_jga.json
```

Each command runs in under a minute and writes the scalar metrics to the console and a summary JSON plus trajectory plot to `outputs/`.

Full optimization (`python run.py optimize -c configs/paper_jga.json`) starts from a random (cold) population and takes hours to days depending on population size, generations, and cores. It is provided for completeness; `simulate` is the intended way to reproduce the paper results. To refine from a published solution instead, set `init.init_mode` to `"warm"` in the config; the warm start seeds the population with the provided chromosome.

For the designs in Table 2, `python run.py optimize -c configs/jga_25y_direct_drive.json` runs one CMA-ES search from random controllers of 96,000 simulations, with the settings of the paper's searches of this kind except the seed. On a 16-core laptop (Intel Core Ultra 7 255H), it took 12 minutes with `output.save_plots` set to false, and approximately one hour with the config's setting of true. The latter writes a plot of each generation's best trajectory to `outputs/` (3,000 plots, totaling approximately 0.7 GB). With either setting, the search ended at M = 1.126. One such search is not expected to reach Table 2. In the paper's runs of these two cases, the best of four such searches ended at M = 1.111 and 1.895. Continued once from their respective best designs, with 32,000 simulations each, these searches reached 1.078 and 1.836 at best. The designs in Table 2 represent the best outcomes of 22 runs per case, with most continuing from earlier designs (see Methods, Optimisation Runs and Reproducibility). The settings for each run can be found in the relevant `config.json` file under `data/runs/` (see [data/README.md](data/README.md)).

---

## Repository Structure

```
run.py                          # CLI entry point (simulate / optimize)
config_io.py, config_schema.py  # Configuration I/O and schema
functions_evolutionary.py       # Evolutionary algorithm and neural network
cma_driver.py                   # CMA-ES search (pycma)
functions_trajectory_simulator_solve_ivp.py  # Trajectory dynamics and integration
functions_results_processing.py # Plotting and results export
run_record.py                   # Record of each optimization run
utils_repro.py                  # Seeding and run summaries
configs/                        # Configs and optimized chromosomes (Table 2 designs; first-version reference trajectories)
data/runs/                      # Record of every optimization run behind the second version (see data/README.md)
data/paper_artifacts/           # Excel artifacts from the first version's optimization campaigns (see data/README.md)
docs/reproducibility_scope.md   # Reproducibility scope and limitations
```

---

## Reproducibility Notes

- The configs of Table 2 search at `rtol = atol = 1e-4` and score candidates with a fitness value greater than 3.5 again at `simulation.refine_tol = 1e-7`, as in the runs described in the paper. `simulate` operates at `refine_tol` where a config sets one.
- The chromosomes of Table 2 and of `data/runs/` are stored as they were written by the search (single-precision values).
- The first version's configs use `rtol = atol = 1e-7`; both reference cases also reproduce across `1e-5`–`1e-10`.
- The first version's chromosomes carry four significant figures; full-precision intermediates are not included.

---

## Citation

For results and conclusions, cite the paper:

```bibtex
@misc{maraqten2026sombrero,
  author        = {Maraqten, Nadim and van Lynden, Willem and {G{\'o}mez de Olea Ballester}, Carlos and Herdrich, Georg and Hein, Andreas M.},
  title         = {High-temperature photovoltaics for solar-electric {O}berth maneuvers: ton-class payload feasibility for interstellar-precursor missions},
  year          = {2026},
  eprint        = {2608.11113},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2608.11113}
}
```

If you reuse or extend the code, also cite the software:

```bibtex
@software{maraqten2026sombrero_code,
  author  = {Maraqten, Nadim and van Lynden, Willem and {G{\'o}mez de Olea Ballester}, Carlos and Herdrich, Georg and Hein, Andreas M.},
  title   = {SOMBRERO: Solar Oberth Maneuver By Realisation of EvolutionaRy Optimisation},
  year    = {2026},
  version = {2.0.0},
  url     = {https://github.com/astronadim/sombrero-trajectory-optimizer}
}
```

`CITATION.cff` carries the same metadata; GitHub's *Cite this repository* button returns the paper.

---

## License

MIT. See [LICENSE](LICENSE).
