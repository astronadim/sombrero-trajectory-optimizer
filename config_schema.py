"""
Configuration schema for SOMBRERO trajectory optimization.
Defines dataclasses for all configuration settings.
"""
from dataclasses import dataclass, field
from typing import Optional, List
import numpy as np


@dataclass
class SimulationConfig:
    """Simulation parameters for trajectory integration."""
    total_simulation_time_thrust_phase: float = 4.5 * 365 * 24 * 60 * 60  # 4.5 years in seconds
    rtol: float = 1e-7  # paper value; both reference cases also reproduce at looser tolerances (see docs/reproducibility_scope.md)
    atol: float = 1e-7
    enable_jga: bool = True
    # Tolerance at which a promising individual (fitness above 3.5) is re-simulated and
    # re-scored. None is the v1.0.0 scheme: 1e-6 above 3.5 and 1e-7 above 4.5, which with
    # the rtol of 1e-7 in the v1.0.0 configs re-scores the late individuals at a looser tolerance
    # than they were searched at. A number re-scores every promising individual at that tolerance.
    refine_tol: Optional[float] = None
    # False is the v1.0.0 code path. True evaluates the same controller and geometry with
    # numpy and scalar math: same equations, different rounding, about three times faster.
    fast_eval: bool = False
    guard_m_proppay_kg: float = 250.0   # no thrust below this payload + propellant (v1.0.0: 250 kg)
    guard_mu_proppay: float = 0.1       # nor below this fraction of launch mass (v1.0.0: 0.1)


@dataclass
class NeuroConfig:
    """Neurocontroller architecture settings."""
    activation_name: str = "tanh"
    n_hidden_layers: int = 0
    n_neurons_per_layer: int = 20
    # "half" is the v1.0.0 steering: the thrust angle spans one side of the velocity. "tilt" adds
    # an output s that adds 90 deg * s to the angle: s = 0 is the v1.0.0 steering, and small s
    # crosses either limit of the half-plane at first order.
    steering: str = "half"


@dataclass
class EvolutionConfig:
    """Evolutionary algorithm hyperparameters."""
    population_size: int = 50
    generations: int = 5000
    mutation_rate: float = 0.1
    mutation_std_dev: float = 0.1
    seed: int = 42
    n_workers: Optional[int] = None  # Number of parallel workers (None = auto-detect)
    ic_mutation_scale: float = 0.1   # step of C3, launch angle, mass split relative to the network (v1.0.0: 0.1)
    warm_ic_spread: Optional[float] = None  # relative spread of those genes across warm individuals (v1.0.0: none)
    mutation_mode: str = "multiplicative"   # v1.0.0; "additive" lets network weights change sign (functions_evolutionary)
    # Re-use the previous generation's result for a genome that is simulated unchanged (the tournament
    # winners copied into the next generation), keyed by its exact float32 bytes; zero-fitness results,
    # which the worker reinitialises, are never re-used. Evaluation is deterministic, so this changes no
    # result, only the time. Off by default.
    cache_copies: bool = False
    # Stop after the generation in which the new simulations (genomes not simulated in the previous
    # generation with a non-zero fitness), counted whether or not the cache is on, reach this many.
    # None: run all generations.
    max_simulations: Optional[int] = None
    # Stagnation restart. None is off, the v1.0.0 GA. After a generation in which the current
    # attempt's best lies in restart_band and has gained less than restart_min_gain over the last
    # restart_window_sims new simulations, that best is archived (run_record "attempts",
    # attempt-<k>_best_chromosome.json) and the population is drawn cold again from the
    # main-process random stream. The run's best is the best over all attempts.
    restart_window_sims: Optional[int] = None
    restart_min_gain: float = 0.01
    restart_band: List[float] = field(default_factory=lambda: [0.5, 3.0])
    # Write population-<timestamp>.csv beside the statistics file: per generation the attempt, the
    # counts per fitness stage, the best's trajectory shape and the spread of the live population.
    # Uses no random numbers.
    log_population: bool = False
    # "ga" is the v1.0.0 genetic algorithm. "cma" replaces its selection by separable CMA-ES with IPOP
    # restarts (cma_driver.py), evaluated by the same workers with the same statistics and budget; the
    # restart_* settings above then also decide when CMA-ES restarts.
    optimizer: str = "ga"
    cma_popsize: int = 32
    cma_sigma0: float = 0.1


@dataclass
class InitConfig:
    """Initialization mode for population."""
    init_mode: str = "cold"  # "cold" or "warm"
    warm_start_chromosome_path: Optional[str] = None
    warm_start_mix_fraction: float = 0.5  # fraction of population to warm-start (0..1)


@dataclass
class ElectricPropulsionConfig:
    """Electric propulsion system parameters."""
    Isp: float = 6000.0  # Specific impulse in seconds
    efficiency: float = 0.75  # Thruster efficiency (0-1)
    power_cap_ratio: Optional[float] = None  # thrusters receive min(P(r), ratio * P_1AU); None = uncapped
    kappa_inside: float = 1.5                # P(r) = P_1AU * r^-kappa for r < 1 AU
    kappa_outside: float = 1.5               # and for r > 1 AU; v1.0.0 uses 1.5 for both
    alpha_model: str = "fixed"               # "fixed" = v1.0.0's 200 W/kg; "peak" = arrays + PPU rated at the cap
    alpha_array_ref: float = 112.0           # W/kg at 1 AU, reference solar array (flown)
    alpha_ppu_ref: float = 169.0             # W/kg at the rating, reference power processing with radiators
    technology_factor: float = 1.0           # F, the common factor on both reference specific powers
    # Optional design genes appended after the network. Off by default (the v1.0.0 genome).
    free_Isp: bool = False                   # Isp becomes a gene, stored in units of 1000 s
    Isp_bounds: List[float] = field(default_factory=lambda: [4000.0, 7000.0])
    free_cap: bool = False                   # the power cap becomes a gene
    cap_bounds: List[float] = field(default_factory=lambda: [2.0, 6.1])

    def design_genes(self):
        """(name, lo, hi) per design gene in chromosome order, bounds in physical units."""
        out = []
        if self.free_Isp:
            out.append(("Isp", *self.Isp_bounds))
        if self.free_cap:
            out.append(("cap", *self.cap_bounds))
        return out

    def design_intervals(self):
        """Initial-draw intervals in stored units (Isp in 1000 s)."""
        return [((lo / 1000, hi / 1000) if n == "Isp" else (lo, hi)) for n, lo, hi in self.design_genes()]


@dataclass
class InitialConditionConfig:
    """Fixed initial conditions for spacecraft (individually toggleable)."""
    fix_C3: bool = False
    fixed_C3: float = 0.0  # km^2/s^2
    fix_launch_angle: bool = False
    fixed_launch_angle_rad: float = 0.0  # radians
    fix_mu: bool = False
    fixed_mu: float = 0.59  # mass fraction


@dataclass
class LaunchIntervalConfig:
    """Intervals for random initialization of launch parameters."""
    C3_interval: List[float] = field(default_factory=lambda: [10.0, 40.0])
    launch_angle_interval_deg: List[float] = field(default_factory=lambda: [0.0, -10.0])
    mu_propellant_plus_payload_interval: List[float] = field(default_factory=lambda: [0.5, 0.6])
    
    def get_C3_interval(self) -> np.ndarray:
        return np.array(self.C3_interval)
    
    def get_launch_angle_interval_rad(self) -> np.ndarray:
        return np.array(self.launch_angle_interval_deg) * np.pi / 180
    
    def get_mu_interval(self) -> np.ndarray:
        return np.array(self.mu_propellant_plus_payload_interval)


@dataclass
class FitnessSettings:
    """Fitness function parameters."""
    R_SolarOBerth_Design: float = 0.3
    R_SolarOberth_LowerBound: float = 0.25
    R_SolarOberth_UpperBound: float = 0.7
    t_mission_target: float = 25 * 365.25 * 24 * 60 * 60  # 25 Julian years in seconds (matches the configs of the first version)
    m_payload_target: float = 1000.0  # kg
    # "peaked" is the v1.0.0 perihelion term: 1 at R_SolarOBerth_Design, falling off on both
    # sides, worth as much as 1000 kg of payload. "flat": 1 anywhere from R_SolarOBerth_Design up
    # to R_SolarOberth_UpperBound, and below R_SolarOBerth_Design the later stages are not reached,
    # so the design perihelion becomes a floor, not a target.
    oberth_shape: str = "peaked"
    # None: the payload stage maximises the payload (the v1.0.0 objective). A mass in kg: it minimises the maturation
    # factor that delivers this payload on the candidate's trajectory, M = M0 m_EPS / (m_payload + m_EPS - goal) with
    # M0 = electric_propulsion.technology_factor: at M, the same power and so the same trajectory leave the goal payload
    factor_goal_kg: Optional[float] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for backward compatibility."""
        return {
            'R_SolarOBerth_Design': self.R_SolarOBerth_Design,
            'R_SolarOberth_LowerBound': self.R_SolarOberth_LowerBound,
            'R_SolarOberth_UpperBound': self.R_SolarOberth_UpperBound,
            't_mission_target': self.t_mission_target,
            'm_payload_target': self.m_payload_target,
            'oberth_shape': self.oberth_shape,
            'factor_goal_kg': self.factor_goal_kg
        }


@dataclass
class OutputConfig:
    """Output configuration."""
    output_dir: str = "outputs"
    save_plots: bool = True
    save_excel: bool = True
    run_id: Optional[str] = None  # If None, will be auto-generated from timestamp


@dataclass
class Config:
    """Top-level configuration container."""
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    neuro: NeuroConfig = field(default_factory=NeuroConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    init: InitConfig = field(default_factory=InitConfig)
    electric_propulsion: ElectricPropulsionConfig = field(default_factory=ElectricPropulsionConfig)
    initial_conditions: InitialConditionConfig = field(default_factory=InitialConditionConfig)
    launch_intervals: LaunchIntervalConfig = field(default_factory=LaunchIntervalConfig)
    fitness: FitnessSettings = field(default_factory=FitnessSettings)
    output: OutputConfig = field(default_factory=OutputConfig)


def get_activation_function(activation_name: str):
    """Get PyTorch activation function class from name."""
    import torch.nn as nn
    
    activations = {
        "tanh": nn.Tanh,
        "relu": nn.ReLU,
        "sigmoid": nn.Sigmoid,
        "leaky_relu": nn.LeakyReLU,
    }
    
    name_lower = activation_name.lower()
    if name_lower not in activations:
        raise ValueError(f"Unknown activation function: {activation_name}. "
                         f"Available: {list(activations.keys())}")
    return activations[name_lower]
