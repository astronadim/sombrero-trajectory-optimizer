# Reproducibility Scope

This document defines the reproducibility scope and limitations of the SOMBRERO public release.

## What Is Reproducible

### Designs of Table 2 (Second Version of the Paper)

The primary reproducibility target of release v2.0.0 is the reconstruction of the two designs in Table 2 of the second version of the paper (arXiv:2608.11113v2):

1. **Direct drive**:
   - Config: `configs/jga_25y_direct_drive.json`
   - Chromosome: `configs/best_chromosome_jga_25y_direct_drive.json`
   - Command: `python run.py simulate -c configs/jga_25y_direct_drive.json -chr configs/best_chromosome_jga_25y_direct_drive.json`

2. **Conventional power processing**:
   - Config: `configs/jga_25y_conventional.json`
   - Chromosome: `configs/best_chromosome_jga_25y_conventional.json`
   - Command: `python run.py simulate -c configs/jga_25y_conventional.json -chr configs/best_chromosome_jga_25y_conventional.json`

Each command flies the stored design once at `simulation.refine_tol = 1e-7`, which is the tolerance at which the run that found it scored it. It prints the specific power maturation factor M, the two specific powers, the specific impulse, the array power at 1 AU, the power cap, the array and power-processing masses, and the velocity change of the gravity assist. The `summary.json` file it writes contains the launch, propellant and structural masses, as well as the velocity increment by electric propulsion. The launch energy and angle, the perihelion and the days at the power cap can be found in the run records of the two designs (`best` in `data/runs/fincont3/<run>/run_record.json`). The other quantities in Table 2 (tilt, cell temperature and thrust at the power cap; energy gain; the shares of the velocity increment and energy gain inside 1 AU) are derived from the same flight. The analysis scripts that computed these quantities are not included.

On the machine used for this release (Windows 11), both designs reproduce the payload and arrival time of their run records exactly. This holds both with Python 3.14.2, NumPy 2.4.2, SciPy 1.17.0 and PyTorch 2.10.0 and with the versions installed on 10 December 2026 using the command `pip install -r requirements.txt` (NumPy 2.5.5, SciPy 1.18.1 and PyTorch 2.15.0).

The best design of every run behind the second version can be flown in the same way from its folder in `data/runs/` (see `data/README.md`).

### Hot-Start Reference Trajectory Reconstruction (First Version)

The reproducibility target of release v1.0.0, which is retained in this release, is the **hot-start reconstruction** of the two reference trajectories of the first version of the paper (arXiv:2608.11113v1):

1. **JGA case** (Jupiter Gravity Assist):
   - Config: `configs/paper_jga.json`
   - Chromosome: `configs/best_chromosome_jga.json`
   - Command: `python run.py simulate -c configs/paper_jga.json -chr configs/best_chromosome_jga.json`

2. **Direct case** (no JGA):
   - Config: `configs/paper_nojga.json`
   - Chromosome: `configs/best_chromosome_nojga.json`
   - Command: `python run.py simulate -c configs/paper_nojga.json -chr configs/best_chromosome_nojga.json`

**Hot-start** means: running a single trajectory simulation forward-propagation with the provided optimized chromosome (neural network weights). This deterministically reconstructs the reference trajectory from the stored solution, without invoking the evolutionary optimizer.

### Expected Reproduction Accuracy (First Version)

Scalar outputs are expected to match paper-reported values within approximately 1% relative difference. Measured integration-tolerance sensitivity of the reference cases is small (below 0.05% across `rtol = atol = 1e-5` to `1e-10`); the band is dominated by the 4-significant-figure chromosome transcription and platform/library differences relative to the original campaign environment.

Key paper claims (ton-class payload, ~25 yr flight time, specific energy gain) are insensitive to these variations.

### Model Simplifications

The dynamics are two-dimensional and heliocentric. Jupiter is not propagated as a body: the gravity assist is applied analytically when the trajectory crosses r = 5.2 AU, assuming a circular, coplanar Jupiter orbit (orbital speed 13.06 km/s), favourable phasing, and a fixed assist periapsis of 1.34 Jupiter radii (equatorial radius 71,492 km). Launch-window phasing is therefore not constrained; as stated in the paper, the JGA contribution is computed under favourable Earth–Jupiter phasing and is an optimistic estimate.

## What Is Not Claimed

### Independent Rediscovery

The `optimize` mode is provided for completeness and transparency. However, this release does not claim that running `optimize` from a cold start will independently rediscover the reference solutions and designs of the paper. Reasons:

- The evolutionary optimizer is stochastic; different seeds, platforms, or library versions may converge to different local optima.
- The paper solutions were found over extended optimization campaigns. For the first version, the campaign hyperparameters are recorded in the artifacts under `data/paper_artifacts/` and differ from the example values in the shipped configs. For the second version, the settings for each run can be found in the respective `config.json` and `run_record.json` files in the `data/runs/` directory.
- The designs in Table 2 represent the best outcomes of 22 runs per case, with most continuing from earlier designs. In the paper's runs of these two cases, the best of four searches from random controllers ended at M = 1.111 and 1.895. Continued once from their best designs, these searches reached 1.078 and 1.836 at best, against 1.072 and 1.820 for the designs in Table 2.
- Warm-start initialization can be used to refine near a known optimum: set `init.init_mode: "warm"` in the config to seed the population with the provided chromosome.

### Bit-Exact Cross-Platform Reproduction

Due to floating-point arithmetic differences across platforms, compilers, and library versions (NumPy, SciPy, PyTorch), bit-exact reproduction is not guaranteed. The integration results are sensitive at the level of integration tolerance. For the second version, `data/README.md` reports the size of the effect on re-flights for all run records.

### Optimizer Guarantees

No claim is made about optimizer convergence guarantees, statistical robustness of the evolutionary search, or optimality of the found solutions beyond what is documented in the paper.

### Legacy Versions

This release represents a cleaned and refactored version of the codebase used during paper preparation. Historical development versions, intermediate optimization checkpoints, and auxiliary analysis scripts are not included. For the second version, the code options that were not used in any of the runs behind the paper were removed. Flown with the development code and with this release, the best designs of all 1,191 runs produce identical results, and short test searches run identically. The scripts that launched and collected the runs, and computed the figures and tables for the paper, are not included.

## Sensitivity Analysis

In the first version, the payload sensitivity analysis (payload maps vs. EPS specific power and structural mass fraction) is derived from closed-form scaling relations applied to the hot-start reference trajectory outputs. These relations are documented in the paper. The sensitivity maps are reproducible from the scalar outputs of the two hot-start reconstructions.

In the second version, each row of Fig. 5 changes the payload or one model assumption of the direct-drive design in Table 2. The 100 kg payload comes from the runs of its case in the `data/runs/` directory, and the thrust efficiency scales M exactly by 0.75/0.62. The other model assumptions are evaluated as upper bounds without re-optimization, using scripts that are not included.
