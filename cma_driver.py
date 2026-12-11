"""Separable CMA-ES with IPOP restarts over the controller genome (evolution.optimizer = "cma").

The driver takes the place of the tournament selection in run.py's generation loop once an attempt has a live
genome: `ask` returns the next batch, which the workers evaluate exactly as they evaluate the GA's, and `tell`
takes their fitness in slot order. Until then the attempt is in its founder phase, which is the GA's own
(selection, crossover, mutation and the workers' reinitialisation of dead genomes): fresh random genomes are
almost never alive, so the founders come from the GA's children. With the same seed, CMA-ES therefore starts
from exactly the GA's first live generation, and its x0 is that generation's best.

CMA-ES sees a scaled genome y. The launch genes and the design genes are scaled by their initial intervals,
y = (g - lo) / (hi - lo), and bounded by a box of their own (pycma's BoundTransform): for the launch genes the
range of admissible values set in run.py, wider than the initial intervals, and for the design genes the
worker's clip. In y their step is multiplied by 0.289 = 1/sqrt(12) (pycma's CMA_stds), the standard deviation
of a uniform distribution over the initial interval. Each network gene is divided by the spread of its layer's
default initialisation, 1/sqrt(3 fan_in), so that every network coordinate starts with prior spread 1. The
initial step of every gene is therefore sigma0 times its initial standard deviation: with sigma0 = 0.1, 2.9%
of the initial interval of a launch or design gene. The covariance is diagonal (separable CMA-ES): at
population 32 and the 168 genes of the runs of the second version, its learning rates need about 26
iterations, where the full matrix would need about 1,700. While fewer than half the samples of an instance's
first five iterations are alive, the step is halved after each such iteration. A batch with nothing alive is
not told (its ranking would be arbitrary): the mean stays, the step is halved, and five such batches in a row
end the instance, as does a step below 1e-3 of the initial one. A restart (IPOP) doubles the population and
returns to the founder phase. The samples come from a private generator seeded by the run seed and the
instance number, so the main-process stream is used only by the founder phases, as in the GA.
"""
import warnings

import numpy as np
import cma

DEAD_STREAK_STOP = 5         # consecutive batches with nothing alive that end an instance
STEP_FLOOR = 1e-3            # an instance ends when its largest coordinate step falls below this times the initial one


class CMADriver:
    def __init__(self, n_genes, net_blocks, scalars, seed, popsize=32, sigma0=0.1, scalar_std=0.289):
        """
        net_blocks: (start, stop, scale) per network layer, the genes [start, stop) divided by scale.
        scalars: (index, lo, hi, box_lo, box_hi) per bounded gene in stored units: scaled as y = (g - lo) / (hi - lo),
                 bounded to [box_lo, box_hi].
        """
        self.offset = np.zeros(n_genes)
        self.scale = np.ones(n_genes)
        self.stds = np.ones(n_genes)
        lower, upper = [None] * n_genes, [None] * n_genes
        for start, stop, s in net_blocks:
            self.scale[start:stop] = s
        for i, lo, hi, box_lo, box_hi in scalars:
            self.offset[i], self.scale[i], self.stds[i] = lo, hi - lo, scalar_std
            lower[i], upper[i] = sorted(((box_lo - lo) / (hi - lo), (box_hi - lo) / (hi - lo)))
        self.bounds = [lower, upper]
        self.bounded = np.array([b is not None for b in lower])
        self.y_lo = np.array([b if b is not None else -np.inf for b in lower])
        self.y_hi = np.array([b if b is not None else np.inf for b in upper])
        self.seed = int(seed)
        self.popsize = int(popsize)
        self.sigma0 = float(sigma0)
        self.mode = "founder"
        self.es = None
        self._asked = None
        self.instances = 0          # CMA instances started (seeds their generators)
        self.iters = 0              # iterations of the current instance
        self.dead_streak = 0
        self.events = []            # for the record

    def encode(self, genome):
        return (np.asarray(genome, dtype=float) - self.offset) / self.scale

    def decode(self, y):
        return (self.offset + self.scale * np.asarray(y, dtype=float)).astype(np.float32)

    @property
    def sigma(self):
        return float(self.es.sigma) if self.mode == "cma" else float("nan")

    def _start(self, x0_genome, why):
        rng = np.random.default_rng([self.seed, self.instances])
        opts = dict(popsize=self.popsize, CMA_diagonal=True, bounds=self.bounds, CMA_stds=list(self.stds),
                    seed=np.nan, randn=lambda *shape: rng.standard_normal(shape),
                    tolfun=0, tolfunhist=0, tolflatfitness=10**9, tolstagnation=10**9,
                    verb_log=0, verbose=-9, verb_disp=0)
        y0 = np.clip(self.encode(x0_genome), self.y_lo, self.y_hi)
        self.es = cma.CMAEvolutionStrategy(y0, self.sigma0, opts)
        self.step0 = self._step()
        self.mode, self.iters, self.dead_streak = "cma", 0, 0
        self.events.append(f"instance {self.instances}: {why}, population {self.popsize}")
        self.instances += 1

    def _step(self):
        """The largest per-coordinate step of the current instance, in y."""
        return float(self.es.sigma * np.max(self.es.sigma_vec.scaling))

    def ask(self):
        self._asked = self.es.ask()
        return [self.decode(y) for y in self._asked]

    def tell(self, fitness, genomes):
        """In the founder phase, start at the best live genome if there is one; else update the distribution."""
        f = np.asarray(fitness, dtype=float)
        f = np.where(np.isfinite(f), f, 0.0)
        if self.mode == "founder":
            if (f > 0).any():
                self._start(genomes[int(np.argmax(f))], f"founder with fitness {f.max():.4g}")
            return
        self.iters += 1
        if not (f > 0).any():
            self.es.sigma *= 0.5
            self.dead_streak += 1
            self.events.append(f"instance {self.instances - 1}, iteration {self.iters}: nothing alive, not told, step halved")
            return
        self.dead_streak = 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.es.tell(self._asked, list(-f))
        alive = float((f > 0).mean())
        if self.iters <= 5 and alive < 0.5:
            self.es.sigma *= 0.5
            self.events.append(f"instance {self.instances - 1}, iteration {self.iters}: {alive * 100:.0f} % alive, step halved")

    def stop(self):
        """Why the current instance should end (an empty dict while it runs): pycma's own criteria, a run of
        batches with nothing alive, or a step that has collapsed."""
        if self.mode != "cma":
            return {}
        out = dict(self.es.stop())
        if self.dead_streak >= DEAD_STREAK_STOP:
            out["all-dead"] = self.dead_streak
        if self._step() < STEP_FLOOR * self.step0:
            out["step-floor"] = self._step()
        return out

    def restart(self, x0_genome=None):
        """IPOP without a start point: doubled population and a new founder phase. With x0_genome: the same
        population, started again at that genome (when an instance ends beyond the restart band)."""
        if x0_genome is None:
            self.popsize *= 2
            self.mode, self.es = "founder", None
        else:
            self._start(x0_genome, "started again at the attempt's best")

    def summary(self):
        return {"popsize_final": self.popsize, "sigma0": self.sigma0, "instances": self.instances,
                "sigma_final": self.sigma if self.mode == "cma" else None, "events": list(self.events)}
