#!/usr/bin/env python
"""
SOMBRERO CLI Runner

Provides command-line interface for:
- simulate: Run a single trajectory simulation with a given chromosome
- optimize: Run the evolutionary optimization algorithm

Usage:
    python run.py simulate --config configs/paper_jga.json --chromosome configs/best_chromosome_jga.json
    python run.py optimize --config configs/paper_jga.json
    python run.py optimize --config configs/paper_nojga.json
"""

# ============================================================================
# CRITICAL: Set thread limits BEFORE importing numpy/torch/scipy to prevent
# OpenMP/MKL oversubscription in multi-process runs (fixes libiomp5md.dll errors)
# ============================================================================
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import sys
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch

# Disable gradients and set default dtype for PyTorch
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float32)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

from config_io import load_config, load_chromosome, save_json, save_chromosome
from config_schema import get_activation_function, Config
from utils_repro import set_all_seeds, generate_run_id, create_summary, save_summary
import run_record
from functions_trajectory_simulator_solve_ivp import simulate_trajectory, determine_t_200AU, GM_sun
from functions_evolutionary import (
    evaluate_fitness,
    initialize_first_gen,
    tournament_selection,
    initialize_individual,
    load_parameters_into_nn,
    _compute_expected_genome_length
)
from functions_results_processing import plot_and_save_trajectory

# ============================================================================
# Module-level evaluation function (required for multiprocessing)
# ============================================================================
def save_fittest_to_output_dir(best_fitness, run_id, individual_nr, current_generation,
                               subFitnessScores, individual_chromosome, JGA_results,
                               x, y, v_magnitude, Tx_h, Ty_h, Isp, t, delta_v, m_sc,
                               m_EPS, m_structure, m_payload, m_propellant, t_200AU, P_0,
                               rtol, atol, n_hidden_layers, n_neuronsPerLayer,
                               activation_function, total_simulation_time_thrust_phase,
                               mutation_rate, mutation_std_dev, u_IspEff, u_PowerThrottle,
                               theta_thrust, flight_path_angle, accumulated_true_anomaly_normalized,
                               seed, output_dir, timestamp):
    """Save fittest solution to output_dir/fittest_solution_timestamp.xlsx"""
    import os
    from datetime import datetime
    AU = 1.496e11
    
    R = np.sqrt(x**2 + y**2) / AU
    fittest_solution = pd.DataFrame({
        'timestamp': [timestamp],
        'seed_value': [seed],
        'individual_nr': [individual_nr],
        'current_generation': [current_generation],
        'fitness_score': [best_fitness],
        'subFitnessScores': [subFitnessScores],
        'individual_chromosome': [individual_chromosome],
        'JGA_results': [JGA_results],
        'm_sc': [m_sc],
        'm_EPS': [m_EPS],
        'm_structure': [m_structure],
        'm_payload': [m_payload],
        'm_propellant': [m_propellant],
        'delta_v': [delta_v],
        't_200AU': [t_200AU],
        'P_0': [P_0],
        'rtol': [rtol],
        'atol': [atol],
        'n_hidden_layers': [n_hidden_layers],
        'n_neuronsPerLayer': [n_neuronsPerLayer],
        'activation_function': [activation_function],
        'total_simulation_time_thrust_phase': [total_simulation_time_thrust_phase],
        'mutation_rate': [mutation_rate],
        'mutation_std_dev': [mutation_std_dev],
        'x': [x],
        'y': [y],
        'R': [R],
        'v_magnitude': [v_magnitude/29784],
        'flight_path_angle': [flight_path_angle],
        'accumulated_true_anomaly_normalized': [accumulated_true_anomaly_normalized],
        'Tx_h': [Tx_h],
        'Ty_h': [Ty_h],
        'Isp': [Isp],
        't': [t/(365*24*60*60)],
        'u_IspEff': [u_IspEff],
        'u_PowerThrottle': [u_PowerThrottle],
        'theta_thrust': [theta_thrust]
    })
    fittest_path = output_dir / f"fittest_solution_{timestamp}.xlsx"
    fittest_solution.to_excel(fittest_path, index=False, engine='openpyxl')


def evaluate_individual(args_tuple):
    """
    Evaluate a single individual's fitness. Must be at module level for pickling.
    """
    (
        current_generation, generations, population_size, individual_nr,
        individual_chromosome, n_hidden_layers, n_neuronsPerLayer,
        activation_function, total_simulation_time_thrust_phase, rtol, atol,
        fitness_settings, mu_propellantPlusPayload_interval,
        C3_interval, Pi_launch_angle_interval,
        fix_C3, fixed_C3, fix_launch_angle, fixed_launch_angle_rad, fix_mu, fixed_mu,
        enable_jga, config_Isp, config_efficiency, config_power_cap, individual_seed,
        config_model, refine_tol
    ) = args_tuple
    
    print(f"Gen {current_generation}/{generations} - Individual {individual_nr}/{population_size}")

    # Seed the worker. The only randomness here is the reinitialisation of a dead
    # individual below, and an unseeded worker makes that step irreproducible.
    set_all_seeds(individual_seed)
    
    # Copy chromosome to avoid mutation issues
    individual_chromosome = np.array(individual_chromosome, dtype=np.float32)
    
    # Apply fixed initial conditions individually if configured
    if fix_C3:
        individual_chromosome[0] = fixed_C3
    if fix_launch_angle:
        individual_chromosome[1] = fixed_launch_angle_rad
    if fix_mu:
        individual_chromosome[2] = fixed_mu
    
    # Simulate trajectory
    simulation_results = simulate_trajectory(
        individual_chromosome, fitness_settings, n_hidden_layers, n_neuronsPerLayer,
        activation_function, total_simulation_time_thrust_phase, rtol, atol,
        enable_jga=enable_jga, Isp_config=config_Isp, efficiency_config=config_efficiency,
        power_cap_ratio=config_power_cap, **config_model
    )
    
    (x, y, v_magnitude, Tx_h, Ty_h, Isp, t, delta_v, m_sc, m_EPS, m_structure,
     m_payload, m_propellant, JGA_results, t_200AU, P_0, u_IspEff, u_PowerThrottle,
     theta_thrust, flight_path_angle, accumulated_true_anomaly_normalized) = simulation_results
    
    # Assess fitness
    fitness_score, subFitnessScores = evaluate_fitness(
        x, y, JGA_results['v_mag_afterJGA'].values[0], m_payload,
        t_200AU, fitness_settings, P_0, enable_jga=enable_jga, m_EPS=m_EPS
    )
    
    # Resimulate with tighter tolerances if fitness is high
    if fitness_score > 3.5:
        if refine_tol is None:          # the v1.0.0 scheme
            rtol_new, atol_new = 1e-6, 1e-6
            if fitness_score > 4.5:
                rtol_new, atol_new = 1e-7, 1e-7
        else:
            rtol_new, atol_new = refine_tol, refine_tol
        
    # The integration is deterministic, so a re-simulation at the tolerance just used returns
    # exactly the same result; skipping it changes nothing but the run time.
    refined = fitness_score > 3.5 and (rtol_new, atol_new) != (rtol, atol)
    if refined:
        simulation_results = simulate_trajectory(
            individual_chromosome, fitness_settings, n_hidden_layers, n_neuronsPerLayer,
            activation_function, total_simulation_time_thrust_phase, rtol_new, atol_new,
            enable_jga=enable_jga, Isp_config=config_Isp, efficiency_config=config_efficiency,
            power_cap_ratio=config_power_cap, **config_model
        )
        
        (x, y, v_magnitude, Tx_h, Ty_h, Isp, t, delta_v, m_sc, m_EPS, m_structure,
         m_payload, m_propellant, JGA_results, t_200AU, P_0, u_IspEff, u_PowerThrottle,
         theta_thrust, flight_path_angle, accumulated_true_anomaly_normalized) = simulation_results
        
        fitness_score, subFitnessScores = evaluate_fitness(
            x, y, JGA_results['v_mag_afterJGA'].values[0], m_payload,
            t_200AU, fitness_settings, P_0, enable_jga=enable_jga, m_EPS=m_EPS
        )
    
    # What the design genes actually set in this evaluation (their clipped values), and the
    # stored genes clipped too, so that mutation cannot walk them outside their bounds
    import functions_trajectory_simulator_solve_ivp as _sim
    Isp_used, cap_used = float(_sim.global_Isp_config), _sim.P_CAP_RATIO
    design_genes = config_model.get('design_genes') or []
    if design_genes:
        n = len(design_genes)
        for k, (name, lo, hi) in enumerate(design_genes):
            scale = 1000.0 if name == "Isp" else 1.0
            i = len(individual_chromosome) - n + k
            individual_chromosome[i] = min(max(individual_chromosome[i], lo / scale), hi / scale)

    # Reinitialize if fitness is zero
    if fitness_score == 0:
        individual_chromosome = initialize_individual(
            n_hidden_layers, n_neuronsPerLayer, activation_function,
            mu_propellantPlusPayload_interval, C3_interval, Pi_launch_angle_interval,
            [((lo / 1000, hi / 1000) if nm == "Isp" else (lo, hi)) for nm, lo, hi in design_genes] or None,
            2 + (config_model.get('steering') == 'tilt')
        )
    
    return {
        'Isp_used': Isp_used, 'cap_used': cap_used,
        'individual_nr': individual_nr,
        'fitness_score': fitness_score,
        'subFitnessScores': subFitnessScores,
        'individual_chromosome': individual_chromosome,
        'JGA_results': JGA_results,
        'x': x, 'y': y, 'v_magnitude': v_magnitude,
        'Tx_h': Tx_h, 'Ty_h': Ty_h, 'Isp': Isp,
        't': t, 'delta_v': delta_v, 'm_sc': m_sc,
        'm_EPS': m_EPS, 'm_structure': m_structure,
        'm_payload': m_payload, 'm_propellant': m_propellant,
        't_200AU': t_200AU, 'P_0': P_0,
        'u_IspEff': u_IspEff, 'u_PowerThrottle': u_PowerThrottle,
        'theta_thrust': theta_thrust, 'flight_path_angle': flight_path_angle,
        'accumulated_true_anomaly_normalized': accumulated_true_anomaly_normalized,
        'refined': bool(refined),
    }


def cmd_simulate(args):
    """Run a single trajectory simulation."""
    # Load config
    config = load_config(args.config)
    
    # Load chromosome
    chromosome = load_chromosome(args.chromosome)
    individual_chromosome = np.array(chromosome, dtype=np.float32)
    # The chromosome must have the layout of the config: network size, steering and design genes
    n_genes = (_compute_expected_genome_length(config.neuro.n_hidden_layers, config.neuro.n_neurons_per_layer,
                                               2 + (config.neuro.steering == "tilt"))
               + len(config.electric_propulsion.design_genes()))
    if len(individual_chromosome) != n_genes:
        raise ValueError(f"The chromosome has {len(individual_chromosome)} genes, the config "
                         f"{args.config} expects {n_genes}: use the chromosome made with this config")

    # Set up output directory
    run_id = config.output.run_id or generate_run_id()
    output_dir = Path(config.output.output_dir) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set seeds for reproducibility
    set_all_seeds(config.evolution.seed)
    
    # Get activation function
    activation_function = get_activation_function(config.neuro.activation_name)
    
    # Build fitness settings dict for backward compatibility
    fitness_settings = config.fitness.to_dict()
    fitness_settings['factor_M0'] = config.electric_propulsion.technology_factor
    
    # Apply fixed initial conditions individually if configured
    if config.initial_conditions.fix_C3:
        individual_chromosome[0] = config.initial_conditions.fixed_C3
    if config.initial_conditions.fix_launch_angle:
        individual_chromosome[1] = config.initial_conditions.fixed_launch_angle_rad
    if config.initial_conditions.fix_mu:
        individual_chromosome[2] = config.initial_conditions.fixed_mu
    
    print(f"Running simulation with config: {args.config}")
    print(f"Chromosome length: {len(individual_chromosome)}")
    print(f"JGA enabled: {config.simulation.enable_jga}")
    print(f"Output directory: {output_dir}")
    # A config with refine_tol is flown at it: the optimiser re-scores every promising design at
    # that tolerance, so a stored design reproduces its record there
    if config.simulation.refine_tol is not None:
        rtol = atol = config.simulation.refine_tol
        print(f"Integration tolerance: rtol = atol = {rtol:g} (simulation.refine_tol)")
    else:
        rtol, atol = config.simulation.rtol, config.simulation.atol
    
    # Run simulation
    simulation_results = simulate_trajectory(
        individual_chromosome,
        fitness_settings,
        config.neuro.n_hidden_layers,
        config.neuro.n_neurons_per_layer,
        activation_function,
        config.simulation.total_simulation_time_thrust_phase,
        rtol,
        atol,
        enable_jga=config.simulation.enable_jga,
        Isp_config=config.electric_propulsion.Isp,
        efficiency_config=config.electric_propulsion.efficiency,
        power_cap_ratio=config.electric_propulsion.power_cap_ratio,
        kappa_inside=config.electric_propulsion.kappa_inside,
        kappa_outside=config.electric_propulsion.kappa_outside,
        alpha_model=config.electric_propulsion.alpha_model,
        alpha_array_ref=config.electric_propulsion.alpha_array_ref,
        alpha_ppu_ref=config.electric_propulsion.alpha_ppu_ref,
        technology_factor=config.electric_propulsion.technology_factor,
        fast_eval=config.simulation.fast_eval,
        design_genes=config.electric_propulsion.design_genes() or None,
        guard_m_proppay=config.simulation.guard_m_proppay_kg,
        guard_mu_proppay=config.simulation.guard_mu_proppay,
        steering=config.neuro.steering
    )
    
    (x, y, v_magnitude, Tx_h, Ty_h, Isp, t, delta_v, m_sc, m_EPS, m_structure, 
     m_payload, m_propellant, JGA_results, t_200AU, P_0, u_IspEff, u_PowerThrottle, 
     theta_thrust, flight_path_angle, accumulated_true_anomaly_normalized) = simulation_results
    
    # Fallback: if t_200AU was not computed (e.g. spacecraft did not cross 5.2 AU
    # event boundary during thrust phase) but has solar escape velocity at the
    # final integration state, compute coast-phase t_200AU from that state.
    # This is a post-processing step for cmd_simulate reporting only and does not
    # affect optimizer logic or trajectory dynamics.
    if not np.isfinite(t_200AU):
        AU_val = 1.496e11
        r_final = np.sqrt(x[-1]**2 + y[-1]**2)
        # Reconstruct velocity components from the full solve_ivp output
        # v_magnitude is already available; for determine_t_200AU we need vx, vy.
        # Re-derive from trajectory arrays (last point):
        if len(x) >= 2:
            # Use finite-difference approximation of velocity at final point
            dt_last = t[-1] - t[-2]
            if dt_last > 0:
                vx_final = (x[-1] - x[-2]) / dt_last
                vy_final = (y[-1] - y[-2]) / dt_last
            else:
                vx_final = 0.0
                vy_final = 0.0
        else:
            vx_final = 0.0
            vy_final = 0.0
        v_final_mag = np.sqrt(vx_final**2 + vy_final**2)
        v_esc_final = np.sqrt(2 * GM_sun / r_final)
        if v_final_mag > v_esc_final:
            state_final = [x[-1], y[-1], vx_final, vy_final, m_sc[-1], delta_v[-1]]
            t_200AU = determine_t_200AU(state_final, t[-1],
                                         rtol, atol)
            if np.isfinite(t_200AU):
                print(f"[simulate] Fallback coast t_200AU: {t_200AU / (365.25 * 24 * 3600):.2f} years")
    
    # Evaluate fitness
    fitness_score, subFitnessScores = evaluate_fitness(
        x, y, JGA_results['v_mag_afterJGA'].values[0], m_payload,
        t_200AU, fitness_settings, P_0, enable_jga=config.simulation.enable_jga, m_EPS=m_EPS
    )
    
    print(f"\n=== Simulation Results ===")
    print(f"Fitness Score: {fitness_score:.4f}")
    print(f"Payload Mass: {m_payload:.2f} kg")
    print(f"Time to 200 AU: {t_200AU / (365.25 * 24 * 3600):.2f} years" if np.isfinite(t_200AU) else "Time to 200 AU: Not reachable")
    print(f"Initial Power P_0: {P_0:.2f} W")
    if config.simulation.enable_jga:
        if pd.notna(JGA_results['v_mag_afterJGA'].values[0]):
            print(f"Velocity after JGA: {JGA_results['v_mag_afterJGA'].values[0]:.2f} m/s")
            print(f"JGA delta-v: {JGA_results['JGA_delta_v'].values[0]:.2f} m/s")
        else:
            print("WARNING: JGA was enabled but did not trigger - the trajectory never crossed "
                  "the 5.2 AU gravity-assist distance (or integration ended at the perihelion "
                  "guard), so no assist was applied. Any reported t_200AU is a coast estimate "
                  "WITHOUT the gravity assist and will not match the paper. Check the chromosome "
                  "and config; for the shipped reference cases this should not occur.")
    else:
        print(f"(JGA disabled - JGA-specific metrics not applicable)")
    
    # Create summary
    jga_v_after = float(JGA_results['v_mag_afterJGA'].values[0]) if config.simulation.enable_jga and pd.notna(JGA_results['v_mag_afterJGA'].values[0]) else None
    jga_dv = float(JGA_results['JGA_delta_v'].values[0]) if config.simulation.enable_jga and pd.notna(JGA_results['JGA_delta_v'].values[0]) else None
    scalars = {
        'm_payload': float(m_payload),
        't_200AU_years': float(t_200AU / (365.25 * 24 * 3600)) if np.isfinite(t_200AU) else None,
        't_200AU_seconds': float(t_200AU) if np.isfinite(t_200AU) else None,
        'P_0': float(P_0),
        'v_after_jga': jga_v_after,
        'jga_delta_v': jga_dv,
        'm_sc_initial': float(m_sc[0]),
        'm_sc_final': float(m_sc[-1]),
        'm_propellant': float(m_propellant),
        'm_structure': float(m_structure),
        'm_EPS': float(m_EPS),
        'delta_v_total': float(delta_v[-1]),
        'subFitnessScores': {k: float(v) if pd.notna(v) else None 
                           for k, v in subFitnessScores.iloc[0].to_dict().items()}
    }
    # Factor objective: the power cap, and the specific power maturation factor M at which this
    # design delivers the goal payload, with the specific powers and masses it implies
    goal = config.fitness.factor_goal_kg
    if goal is not None:
        import functions_trajectory_simulator_solve_ivp as _sim
        ep = config.electric_propulsion
        print(f"Specific impulse: {_sim.global_Isp_config:.1f} s")   # the Isp gene's clipped value, if free
        scalars.update(Isp_s=float(_sim.global_Isp_config))
        c = _sim.P_CAP_RATIO   # the cap gene's clipped value, as the optimiser reads it
        if c is not None:
            print(f"Power cap ratio c: {c:.3f}")
        else:
            # uncapped, the "peak" mass model rates the power processing at the design-perihelion peak
            c = (1 / fitness_settings['R_SolarOBerth_Design']) ** _sim.KAPPA_INSIDE
            print(f"Power cap: none; power processing rated at the design-perihelion peak, c = {c:.3f}")
        P_cap = c * P_0
        print(f"Power cap P_cap = c * P_0: {P_cap / 1e3:.2f} kW")
        scalars.update(power_cap_ratio=float(c), P_cap=float(P_cap))
        margin = m_payload + m_EPS - goal
        if margin <= 0:
            print(f"The goal payload of {goal:g} kg does not fit: payload + EPS mass - goal = {margin:.2f} kg")
        else:
            M = ep.technology_factor * m_EPS / margin
            print(f"Specific power maturation factor M: {M:.4f}")
            scalars.update(maturation_factor_M=float(M))
            if ep.alpha_model == "peak":
                alpha_A, alpha_PP = M * ep.alpha_array_ref, M * ep.alpha_ppu_ref
                m_A, m_PP = P_0 / alpha_A, P_cap / alpha_PP
                print(f"Array specific power at 1 AU: {alpha_A:.2f} W/kg")
                print(f"Power-processing specific power: {alpha_PP:.2f} W/kg")
                print(f"Array mass at M: {m_A:.2f} kg")
                print(f"Power-processing mass at M: {m_PP:.2f} kg")
                scalars.update(alpha_array_at_M=float(alpha_A), alpha_PP_at_M=float(alpha_PP),
                               m_array_at_M=float(m_A), m_PP_at_M=float(m_PP))
            else:
                print('(alpha_model "fixed" prices the whole EPS at one specific power: no array and '
                      'power-processing split)')
    
    summary = create_summary(
        config=config,
        chromosome=individual_chromosome.tolist(),
        fitness_score=fitness_score,
        scalars=scalars,
        seed=config.evolution.seed
    )
    
    # Save summary
    summary_path = save_summary(summary, output_dir, "summary.json")
    print(f"\nSummary saved to: {summary_path}")
    
    # Save plot if configured
    if config.output.save_plots:
        try:
            plot_and_save_trajectory(
                x, y, v_magnitude, Tx_h, Ty_h, Isp, JGA_results, 
                individual_chromosome, 0, 1, fitness_score, subFitnessScores,
                m_sc, m_EPS, m_structure, m_payload, m_propellant, delta_v, 
                t_200AU, P_0, u_IspEff, u_PowerThrottle, theta_thrust, 
                flight_path_angle, accumulated_true_anomaly_normalized, t,
                config.evolution.seed, str(output_dir)
            )
            print(f"Trajectory plot saved to: {output_dir}")
        except Exception as e:
            print(f"Warning: Could not save plot: {e}")
    
    return 0


def cmd_optimize(args):
    """Run evolutionary optimization with parallel evaluation."""
    import concurrent.futures
    import multiprocessing
    
    # Set spawn mode for Windows compatibility (must be done before creating pool)
    multiprocessing.set_start_method('spawn', force=True)
    
    # Load config
    config = load_config(args.config)
    
    # Set up output directory with JGA status in folder name
    run_id = config.output.run_id or generate_run_id()
    jga_status = "JGA" if config.simulation.enable_jga else "noJGA"
    run_id_with_jga = f"{run_id}-{jga_status}"
    output_dir = Path(config.output.output_dir) / run_id_with_jga
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Set seeds for reproducibility
    seed = config.evolution.seed
    set_all_seeds(seed)
    
    # Get activation function
    activation_function = get_activation_function(config.neuro.activation_name)
    
    # Build fitness settings dict
    fitness_settings = config.fitness.to_dict()
    fitness_settings['factor_M0'] = config.electric_propulsion.technology_factor
    
    # Get intervals
    C3_interval = config.launch_intervals.get_C3_interval()
    Pi_launch_angle_interval = config.launch_intervals.get_launch_angle_interval_rad()
    mu_propellantPlusPayload_interval = config.launch_intervals.get_mu_interval()
    
    # Load warm start chromosome if configured
    warm_start_chromosome = None
    if config.init.init_mode == "warm" and config.init.warm_start_chromosome_path:
        warm_start_chromosome = load_chromosome(config.init.warm_start_chromosome_path)
        print(f"Loaded warm start chromosome from: {config.init.warm_start_chromosome_path}")
        # A free launch energy or launch angle stored as exactly zero could never move under
        # the multiplicative mutation; seed it at the middle of its initial interval instead.
        ic0 = config.initial_conditions
        for idx, free, interval in ((0, not ic0.fix_C3, config.launch_intervals.get_C3_interval()),
                                    (1, not ic0.fix_launch_angle,
                                     config.launch_intervals.get_launch_angle_interval_rad())):
            if free and abs(warm_start_chromosome[idx]) < 1e-12:
                warm_start_chromosome[idx] = float(np.mean(interval))
                print(f"warm start: gene {idx} was 0 and is free; seeded at {warm_start_chromosome[idx]:.4g}")
    elif config.init.init_mode == "warm":
        print("Warning: init_mode is \"warm\" but no init.warm_start_chromosome_path is set; "
              "the population starts from random controllers")

    print(f"Starting optimization with config: {args.config}")
    print(f"Population size: {config.evolution.population_size}")
    print(f"Generations: {config.evolution.generations}")
    print(f"JGA enabled: {config.simulation.enable_jga}")
    print(f"Init mode: {config.init.init_mode}")
    print(f"Output directory: {output_dir}")
    
    # Suppress FutureWarnings
    warnings.simplefilter(action='ignore', category=FutureWarning)
    
    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d-%Hh%Mm%Ss")
    
    # Trajectory figures directory (only subfolder)
    trajectory_figures_dir = output_dir / "figures"
    trajectory_figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Prepare fitness statistics CSV file (saved directly in output_dir)
    if config.output.save_excel:
        combined_xlsx_path = output_dir / f'fitness-statistics-{timestamp}.csv'
        with open(combined_xlsx_path, 'w') as f:
            f.write('generation,max_fitness,min_fitness,avg_fitness,var_fitness,'
                    'best_payload_kg,best_t200_yr,best_rmin_AU,best_P_rated_kW,'
                    'f_oberth,f_jupiter,f_escape,f_time,f_payload,wall_s,n_new,n_new_cum\n')
    
    # Initialize best fitness
    best_fitness = -np.inf
    best_chromosome = None
    best_diag, best_traj, gen_diag = None, None, None
    t_start = datetime.now()

    # Network outputs: two, or three with steering "tilt"; the crossovers and the mutation read it
    import functions_evolutionary
    n_outputs = 2 + (config.neuro.steering == "tilt")
    functions_evolutionary.N_OUTPUTS = n_outputs
    
    # Initialize first generation
    chromosomes = initialize_first_gen(
        config.evolution.population_size, 
        config.neuro.n_hidden_layers, 
        config.neuro.n_neurons_per_layer,
        activation_function, 
        mu_propellantPlusPayload_interval,
        C3_interval, 
        Pi_launch_angle_interval,
        init_mode=config.init.init_mode,
        warm_start_chromosome=warm_start_chromosome,
        warm_start_mix_fraction=config.init.warm_start_mix_fraction,
        design_intervals=config.electric_propulsion.design_intervals() or None,
        warm_ic_spread=config.evolution.warm_ic_spread,
        n_outputs=n_outputs
    )
    functions_evolutionary.IC_MUTATION_SCALE = config.evolution.ic_mutation_scale
    if config.evolution.mutation_mode not in ("multiplicative", "additive"):
        raise ValueError(f"unknown evolution.mutation_mode {config.evolution.mutation_mode!r}")
    functions_evolutionary.MUTATION_MODE = config.evolution.mutation_mode
    
    # Evolution parameters
    population_size = config.evolution.population_size
    generations = config.evolution.generations
    n_hidden_layers = config.neuro.n_hidden_layers
    n_neuronsPerLayer = config.neuro.n_neurons_per_layer
    mutation_rate = config.evolution.mutation_rate
    mutation_std_dev = config.evolution.mutation_std_dev
    
    # Simulation parameters
    rtol = config.simulation.rtol
    atol = config.simulation.atol
    total_simulation_time_thrust_phase = config.simulation.total_simulation_time_thrust_phase
    enable_jga = config.simulation.enable_jga
    
    # Fixed initial conditions (individual flags)
    fix_C3 = config.initial_conditions.fix_C3
    fixed_C3 = config.initial_conditions.fixed_C3
    fix_launch_angle = config.initial_conditions.fix_launch_angle
    fixed_launch_angle_rad = config.initial_conditions.fixed_launch_angle_rad
    fix_mu = config.initial_conditions.fix_mu
    fixed_mu = config.initial_conditions.fixed_mu
    
    # Electric propulsion parameters
    Isp = config.electric_propulsion.Isp
    efficiency = config.electric_propulsion.efficiency
    power_cap_ratio = config.electric_propulsion.power_cap_ratio
    model_kwargs = dict(
        kappa_inside=config.electric_propulsion.kappa_inside,
        kappa_outside=config.electric_propulsion.kappa_outside,
        alpha_model=config.electric_propulsion.alpha_model,
        alpha_array_ref=config.electric_propulsion.alpha_array_ref,
        alpha_ppu_ref=config.electric_propulsion.alpha_ppu_ref,
        technology_factor=config.electric_propulsion.technology_factor,
        fast_eval=config.simulation.fast_eval,
        design_genes=config.electric_propulsion.design_genes() or None,
        guard_m_proppay=config.simulation.guard_m_proppay_kg,
        guard_mu_proppay=config.simulation.guard_mu_proppay,
        steering=config.neuro.steering,
    )
    refine_tol = config.simulation.refine_tol
    
    # Number of parallel workers
    n_workers = config.evolution.n_workers if hasattr(config.evolution, 'n_workers') else None
    if n_workers is None or n_workers <= 0:
        n_workers = max(1, multiprocessing.cpu_count() - 1)
    
    print(f"Using {n_workers} parallel workers")
    
    # Fitness statistics
    max_fitness_list, min_fitness_list, avg_fitness_list, var_fitness_list = [], [], [], []
    
    # Copy cache and simulation count (evolution.cache_copies, evolution.max_simulations).
    # A slot's key is its genome exactly as the worker simulates it: float32, with the fixed launch genes
    # written in. A key seen in the previous generation with a non-zero fitness is the same simulation,
    # because evaluation is deterministic; zero-fitness results are not kept, since the worker replaces
    # those genomes with seeded random ones.
    cache_copies = bool(getattr(config.evolution, 'cache_copies', False))
    max_simulations = getattr(config.evolution, 'max_simulations', None)
    prev_results = {}
    n_new_cum = 0

    def _sim_key(chrom):
        g = np.array(chrom, dtype=np.float32)
        if fix_C3:
            g[0] = fixed_C3
        if fix_launch_angle:
            g[1] = fixed_launch_angle_rad
        if fix_mu:
            g[2] = fixed_mu
        return g.tobytes()

    # Stagnation restart and the population side file. Each is off by default, which leaves the
    # v1.0.0 GA unchanged.
    restart_window = config.evolution.restart_window_sims
    restart_min_gain = config.evolution.restart_min_gain
    restart_band = tuple(config.evolution.restart_band)
    attempt, attempt_start_gen, attempt_start_sims = 0, 1, 0
    attempt_best, attempt_best_rec, attempt_hist, attempts = -np.inf, None, [], []
    design_names = [nm for nm, _, _ in config.electric_propulsion.design_genes()]
    n_net = _compute_expected_genome_length(n_hidden_layers, n_neuronsPerLayer, n_outputs) - 3

    # Optimiser: "ga" is the v1.0.0 genetic algorithm; "cma" replaces the tournament selection by separable
    # CMA-ES with IPOP restarts (cma_driver.py), with the same workers, statistics, budget and stagnation
    # rule. Each attempt's founder phase, until a genome is alive, is the GA's own.
    optimizer = config.evolution.optimizer
    cma_drv = None
    if optimizer == "cma":
        from cma_driver import CMADriver
        if n_hidden_layers:
            raise ValueError("optimizer 'cma' expects n_hidden_layers 0: create_genome stores only the input and output layers")
        blocks, start = [], 3
        for fan_in, n_out in ([(4, n_neuronsPerLayer)] + [(n_neuronsPerLayer, n_neuronsPerLayer)] * n_hidden_layers
                              + [(n_neuronsPerLayer, n_outputs)]):
            blocks.append((start, start + n_out * (1 + fan_in), 1.0 / np.sqrt(3.0 * fan_in)))
            start += n_out * (1 + fan_in)
        # Scaled by the initial intervals, boxed wider, since the GA, unbounded on the launch genes, can leave
        # its initial intervals. The boxes are the simulator's admissible C3 (0 to 150), the angle up to -30 deg with the GA's sign, and mu below 0.7,
        # where the EPS mass would vanish; the design genes keep the worker's clip.
        scalars = [(0, *C3_interval, 0.0, 150.0), (1, *Pi_launch_angle_interval, -np.radians(30.0), 0.0),
                   (2, *mu_propellantPlusPayload_interval, 0.05, 0.69)]
        scalars += [(start + k, lo, hi, lo, hi) for k, (lo, hi) in enumerate(config.electric_propulsion.design_intervals())]
        cma_drv = CMADriver(len(chromosomes[0]), blocks, [(s[0], *map(float, s[1:])) for s in scalars],
                            seed=seed, popsize=config.evolution.cma_popsize, sigma0=config.evolution.cma_sigma0)
    elif optimizer != "ga":
        raise ValueError(f"unknown evolution.optimizer {optimizer!r}")

    pop_path = output_dir / f'population-{timestamp}.csv' if config.evolution.log_population else None
    if pop_path:
        with open(pop_path, 'w') as f:
            f.write('generation,attempt,n_new,n_new_cum,n_refined,n_dead,n_0_1,n_1_2,n_2_3,n_3_4,n_ge4,'
                    'best_fitness,best_r_peri_AU,best_t_peri_yr,best_r_aph_before_AU,best_thrust_on,'
                    'best_P_rated_kW,sd_C3,sd_angle,sd_mu,' + ''.join(f'sd_{nm},' for nm in design_names)
                    + 'net_spread' + (',sigma,popsize' if cma_drv else '') + '\n')

    def _archive_attempt(ended, end_generation):
        """Keep the current attempt's best: a line in the record and its chromosome in a file."""
        rec = dict(attempt_best_rec or {}, attempt=attempt, start_generation=attempt_start_gen,
                   end_generation=end_generation, start_sims=attempt_start_sims, end_sims=n_new_cum,
                   ended=ended)
        chrom = rec.pop('chromosome', None)
        if chrom is not None:
            save_chromosome(chrom, output_dir / f"attempt-{attempt}_best_chromosome.json",
                            metadata={'generation': rec['generation'], 'fitness_score': rec['fitness'],
                                      'attempt': attempt})
        attempts.append(rec)

    # Evolution loop with parallel evaluation using ProcessPoolExecutor
    current_generation = 0   # the summary and the record read it, also when no generation is requested
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        for current_generation in range(1, generations + 1):
            generation_fitness_scores = []
            
            print(f"\n=== Generation {current_generation}/{generations} ===")
            
            # Prepare arguments for parallel evaluation. The worker seed is taken modulo 2**32, the range
            # np.random.seed accepts.
            args_list = [
                (
                    current_generation, generations, population_size, individual_nr,
                    chromosomes[individual_nr - 1], n_hidden_layers, n_neuronsPerLayer,
                    activation_function, total_simulation_time_thrust_phase, rtol, atol,
                    fitness_settings, mu_propellantPlusPayload_interval,
                    C3_interval, Pi_launch_angle_interval,
                    fix_C3, fixed_C3, fix_launch_angle, fixed_launch_angle_rad, fix_mu, fixed_mu,
                    enable_jga, Isp, efficiency, power_cap_ratio,
                    (seed + 1000003 * current_generation + individual_nr) % 2**32, model_kwargs,
                    refine_tol,
                )
                for individual_nr in range(1, population_size + 1)
            ]
            keys = [_sim_key(chromosomes[i]) for i in range(population_size)]
            is_new = [k not in prev_results for k in keys]
            n_new = sum(is_new)
            n_new_cum += n_new
            
            # Evaluate individuals in parallel (with the cache, only the genomes not simulated before)
            if cache_copies:
                todo = [i for i in range(population_size) if keys[i] not in prev_results]
                print(f"Generation {current_generation}: Evaluating {len(todo)} new individuals in parallel "
                      f"({population_size - len(todo)} re-used)...")
                fresh = dict(zip(todo, executor.map(evaluate_individual, [args_list[i] for i in todo])))
                results = [fresh[i] if i in fresh else dict(prev_results[keys[i]], individual_nr=i + 1)
                           for i in range(population_size)]
            else:
                print(f"Generation {current_generation}: Evaluating {population_size} individuals in parallel...")
                results = list(executor.map(evaluate_individual, args_list))
            print(f"Generation {current_generation}: Evaluation complete.")
            n_refined = sum(1 for i in range(population_size) if is_new[i] and results[i].get('refined'))
            prev_results = {keys[i]: results[i] for i in range(population_size) if results[i]['fitness_score'] != 0}
        
            # Track best in generation
            gen_best_fitness = -np.inf
            gen_best_result = None
            
            # Process results
            for res in results:
                individual_nr = res['individual_nr']
                fitness_score = res['fitness_score']
                individual_chromosome = res['individual_chromosome']
                
                chromosomes[individual_nr - 1] = individual_chromosome
                generation_fitness_scores.append(fitness_score)
                
                if fitness_score > gen_best_fitness:
                    gen_best_fitness = fitness_score
                    gen_best_result = res
            
            # Physics of this generation's best, for the statistics file and the record
            gen_diag = run_record.trajectory_diagnostics(
                gen_best_result, fitness_settings, power_cap_ratio=gen_best_result['cap_used'],
                kappa_inside=model_kwargs['kappa_inside'],
                kappa_outside=model_kwargs['kappa_outside'],
                guard_m=config.simulation.guard_m_proppay_kg,
                guard_mu=config.simulation.guard_mu_proppay)

            # Update best overall
            if gen_best_fitness > best_fitness:
                best_fitness = gen_best_fitness
                best_chromosome = gen_best_result['individual_chromosome']
                ch = gen_best_result['individual_chromosome']
                best_diag = dict(gen_diag, generation=current_generation, components={
                    k: float(v) for k, v in
                    gen_best_result['subFitnessScores'].iloc[0].items()},
                    chosen={'C3_km2_s2': float(ch[0]), 'launch_angle_rad': float(ch[1]),
                            'mu_prop_pay': float(ch[2]),
                            'Isp_s': gen_best_result['Isp_used'],
                            'power_cap_ratio': gen_best_result['cap_used']})
                best_traj = {k: np.asarray(gen_best_result[k]) for k in
                             ('x', 'y', 't', 'v_magnitude', 'm_sc', 'delta_v',
                              'Tx_h', 'Ty_h', 'u_PowerThrottle', 'theta_thrust', 'Isp')}
                
                # Save best chromosome
                save_chromosome(
                    list(best_chromosome), 
                    output_dir / "best_chromosome.json",
                    metadata={
                        'generation': current_generation,
                        'fitness_score': float(best_fitness)
                    }
                )
                print(f"New best fitness: {best_fitness:.4f} at generation {current_generation}")
                
                # Save fittest_solution to output_dir with timestamp
                try:
                    save_fittest_to_output_dir(
                        gen_best_fitness, run_id, gen_best_result['individual_nr'], current_generation,
                        gen_best_result['subFitnessScores'], gen_best_result['individual_chromosome'],
                        gen_best_result['JGA_results'], gen_best_result['x'], gen_best_result['y'],
                        gen_best_result['v_magnitude'], gen_best_result['Tx_h'], gen_best_result['Ty_h'],
                        gen_best_result['Isp'], gen_best_result['t'], gen_best_result['delta_v'],
                        gen_best_result['m_sc'], gen_best_result['m_EPS'], gen_best_result['m_structure'],
                        gen_best_result['m_payload'], gen_best_result['m_propellant'],
                        gen_best_result['t_200AU'], gen_best_result['P_0'], rtol, atol, n_hidden_layers,
                        n_neuronsPerLayer, activation_function, total_simulation_time_thrust_phase,
                        mutation_rate, mutation_std_dev, gen_best_result['u_IspEff'],
                        gen_best_result['u_PowerThrottle'], gen_best_result['theta_thrust'],
                        gen_best_result['flight_path_angle'],
                        gen_best_result['accumulated_true_anomaly_normalized'], seed, output_dir, timestamp
                    )
                except Exception as e:
                    print(f"Warning: Could not save fittest_solution.xlsx: {e}")
            
            # The current attempt's best (with restarts off, the run's best)
            if gen_best_fitness > attempt_best:
                attempt_best = gen_best_fitness
                attempt_best_rec = dict(
                    {k: gen_diag[k] for k in ('m_payload_kg', 't_200AU_yr', 'r_perihelion_AU', 't_perihelion_yr',
                                              'r_aphelion_before_perihelion_AU', 'P_rated_kW')},
                    fitness=float(gen_best_fitness), generation=current_generation, sims=n_new_cum,
                    components={k: float(v) for k, v in gen_best_result['subFitnessScores'].iloc[0].items()},
                    chromosome=[float(g) for g in gen_best_result['individual_chromosome']])

            if pop_path:
                fs = np.asarray(generation_fitness_scores, dtype=float)
                pop = np.asarray([chromosomes[i] for i in np.flatnonzero(fs > 0)], dtype=float)
                sds = ([float(pop[:, j].std()) for j in range(3)]
                       + [float(pop[:, pop.shape[1] - len(design_names) + k].std()) for k in range(len(design_names))]
                       if len(pop) >= 2 else [np.nan] * (3 + len(design_names)))
                spread = np.nan
                if len(pop) >= 2:
                    net = pop[:, 3:3 + n_net]
                    d = np.sqrt(((net[:, None, :] - net[None, :, :]) ** 2).mean(axis=2))
                    spread = float(d[np.triu_indices(len(net), 1)].mean() / max(np.sqrt((net ** 2).mean()), 1e-30))
                counts = [int((fs == 0).sum()), int(((fs > 0) & (fs < 1)).sum())] + \
                         [int(((fs >= a) & (fs < a + 1)).sum()) for a in (1, 2, 3)] + [int((fs >= 4).sum())]
                with open(pop_path, 'a') as f:
                    f.write(f"{current_generation},{attempt},{n_new},{n_new_cum},{n_refined},"
                            + ','.join(map(str, counts))
                            + f",{gen_best_fitness},{gen_diag['r_perihelion_AU']:.5f},{gen_diag['t_perihelion_yr']:.4f},"
                            f"{gen_diag['r_aphelion_before_perihelion_AU']:.4f},{gen_diag['thrust_on_fraction']:.4f},"
                            f"{gen_diag['P_rated_kW']:.3f}," + ','.join(f"{s:.6g}" for s in sds) + f",{spread:.6g}"
                            + (f",{cma_drv.sigma:.6g},{population_size}" if cma_drv else "") + "\n")

            # Save trajectory plot for the fittest individual of the generation if configured
            # (CMA-ES keeps no slot for the best, so individual #1 is not the fittest there)
            if config.output.save_plots:
                plot_result = gen_best_result
                if plot_result:
                    try:
                        plot_and_save_trajectory(
                            plot_result['x'], plot_result['y'], plot_result['v_magnitude'],
                            plot_result['Tx_h'], plot_result['Ty_h'], plot_result['Isp'],
                            plot_result['JGA_results'], plot_result['individual_chromosome'],
                            current_generation, plot_result['individual_nr'], plot_result['fitness_score'], plot_result['subFitnessScores'],
                            plot_result['m_sc'], plot_result['m_EPS'], plot_result['m_structure'],
                            plot_result['m_payload'], plot_result['m_propellant'], plot_result['delta_v'],
                            plot_result['t_200AU'], plot_result['P_0'], plot_result['u_IspEff'],
                            plot_result['u_PowerThrottle'], plot_result['theta_thrust'],
                            plot_result['flight_path_angle'], plot_result['accumulated_true_anomaly_normalized'],
                            plot_result['t'], seed, str(trajectory_figures_dir)
                        )
                        print(f"Saved trajectory plot for fittest individual (Gen {current_generation}, Ind {plot_result['individual_nr']}, Fitness {plot_result['fitness_score']:.4f})")
                    except Exception as e:
                        print(f"Warning: Could not save trajectory plot for Gen {current_generation}: {e}")
            
            # Update fittest_solution.xlsx every 10 generations, if this generation holds the run's best
            # (CMA-ES keeps no elite, so a later generation can be worse)
            if current_generation % 10 == 0 and gen_best_result and gen_best_fitness >= best_fitness:
                try:
                    save_fittest_to_output_dir(
                        gen_best_fitness, run_id, gen_best_result['individual_nr'], current_generation,
                        gen_best_result['subFitnessScores'], gen_best_result['individual_chromosome'],
                        gen_best_result['JGA_results'], gen_best_result['x'], gen_best_result['y'],
                        gen_best_result['v_magnitude'], gen_best_result['Tx_h'], gen_best_result['Ty_h'],
                        gen_best_result['Isp'], gen_best_result['t'], gen_best_result['delta_v'],
                        gen_best_result['m_sc'], gen_best_result['m_EPS'], gen_best_result['m_structure'],
                        gen_best_result['m_payload'], gen_best_result['m_propellant'],
                        gen_best_result['t_200AU'], gen_best_result['P_0'], rtol, atol, n_hidden_layers,
                        n_neuronsPerLayer, activation_function, total_simulation_time_thrust_phase,
                        mutation_rate, mutation_std_dev, gen_best_result['u_IspEff'],
                        gen_best_result['u_PowerThrottle'], gen_best_result['theta_thrust'],
                        gen_best_result['flight_path_angle'],
                        gen_best_result['accumulated_true_anomaly_normalized'], seed, output_dir, timestamp
                    )
                    print(f"Updated fittest_solution_{timestamp}.xlsx at generation {current_generation}")
                except Exception as e:
                    print(f"Warning: Could not update fittest_solution.xlsx: {e}")
            
            # Perform selection. CMA-ES updates its distribution (its next batch is drawn below); in its founder
            # phase, until a genome is alive, the next generation is the GA's.
            if cma_drv is not None:
                cma_drv.tell(generation_fitness_scores, chromosomes)
            if cma_drv is None or cma_drv.mode == "founder":
                chromosomes = tournament_selection(
                    chromosomes, generation_fitness_scores, n_hidden_layers,
                    n_neuronsPerLayer, mutation_rate, mutation_std_dev
                )
        
            # Record statistics
            max_fitness_list.append(np.max(generation_fitness_scores))
            min_fitness_list.append(np.min(generation_fitness_scores))
            avg_fitness_list.append(np.mean(generation_fitness_scores))
            var_fitness_list.append(np.var(generation_fitness_scores))
            
            print(f"Generation {current_generation}: Max={max_fitness_list[-1]:.4f}, "
                  f"Avg={avg_fitness_list[-1]:.4f}, Min={min_fitness_list[-1]:.4f}")
            
            # Save statistics
            if config.output.save_excel:
                sub = gen_best_result['subFitnessScores'].iloc[0]
                t200_txt = ('' if gen_diag['t_200AU_yr'] is None
                            else format(gen_diag['t_200AU_yr'], '.5f'))
                with open(combined_xlsx_path, 'a') as f:
                    f.write(f"{current_generation},{max_fitness_list[-1]},{min_fitness_list[-1]},"
                            f"{avg_fitness_list[-1]},{var_fitness_list[-1]},"
                            f"{gen_diag['m_payload_kg']:.3f},{t200_txt},"
                            f"{gen_diag['r_min_AU']:.5f},{gen_diag['P_rated_kW']:.3f},"
                            f"{sub['Solar Oberth']:.5f},{sub['Approach Jupiter']:.5f},"
                            f"{sub['Solar Escape']:.5f},{sub['Time to 200 AU']:.5f},"
                            f"{sub['Payload']:.5f},"
                            f"{(datetime.now() - t_start).total_seconds():.1f},{n_new},{n_new_cum}\n")

            if max_simulations and n_new_cum >= max_simulations:
                print(f"Simulation budget reached: {n_new_cum} new simulations after generation {current_generation}")
                break

            # Stagnation restart: the attempt's best is in the band and gained less than the minimum over
            # the last window of new simulations. The new population is drawn cold from the main stream.
            attempt_hist.append((n_new_cum, attempt_best))
            stalled = False
            if restart_window:
                past = [b for c, b in attempt_hist if c <= n_new_cum - restart_window]
                stalled = bool(past and restart_band[0] <= attempt_best < restart_band[1]
                               and attempt_best - past[-1] < restart_min_gain)
            if cma_drv is None and stalled:
                print(f"Restart after generation {current_generation}: attempt {attempt} best {attempt_best:.4f} "
                      f"gained {attempt_best - past[-1]:.4f} over {restart_window} new simulations")
                _archive_attempt('stagnated', current_generation)
                chromosomes = initialize_first_gen(
                    population_size, n_hidden_layers, n_neuronsPerLayer, activation_function,
                    mu_propellantPlusPayload_interval, C3_interval, Pi_launch_angle_interval,
                    init_mode="cold", design_intervals=config.electric_propulsion.design_intervals() or None,
                    n_outputs=n_outputs)
                prev_results = {}
                attempt += 1
                attempt_start_gen, attempt_start_sims = current_generation + 1, n_new_cum
                attempt_best, attempt_best_rec, attempt_hist = -np.inf, None, []
            elif cma_drv is not None:
                # CMA-ES restarts (IPOP: doubled population, a new cold population for the founder phase) on the
                # same rule, or when pycma stops while the attempt is below the escape stage; stopped beyond it,
                # it starts again at the attempt's best.
                cma_stop = cma_drv.stop()
                if stalled or (cma_stop and attempt_best < 3):
                    ended = 'stagnated' if stalled else 'cma-stop: ' + ','.join(cma_stop)
                    print(f"CMA-ES restart after generation {current_generation}: attempt {attempt} best "
                          f"{attempt_best:.4f}, {ended}")
                    _archive_attempt(ended, current_generation)
                    cma_drv.restart()
                    chromosomes = initialize_first_gen(
                        config.evolution.population_size, n_hidden_layers, n_neuronsPerLayer, activation_function,
                        mu_propellantPlusPayload_interval, C3_interval, Pi_launch_angle_interval,
                        init_mode="cold", design_intervals=config.electric_propulsion.design_intervals() or None,
                        n_outputs=n_outputs)
                    prev_results = {}
                    attempt += 1
                    attempt_start_gen, attempt_start_sims = current_generation + 1, n_new_cum
                    attempt_best, attempt_best_rec, attempt_hist = -np.inf, None, []
                elif cma_stop:
                    print(f"CMA-ES stopped after generation {current_generation} ({','.join(cma_stop)}); "
                          f"started again at the attempt's best")
                    cma_drv.restart(x0_genome=attempt_best_rec['chromosome'])
                if cma_drv.mode == "cma":
                    chromosomes = cma_drv.ask()
                population_size = len(chromosomes)

    if restart_window or cma_drv is not None:
        _archive_attempt('budget' if max_simulations and n_new_cum >= max_simulations else 'generations',
                         current_generation)
    
    # Final summary
    print(f"\n=== Optimization Complete ===")
    print(f"Best fitness: {best_fitness:.4f}")
    print(f"Results saved to: {output_dir}")
    print(f"  - best_chromosome.json")
    print(f"  - fitness-statistics-{timestamp}.csv")
    print("  - fittest_solution_<timestamp>.xlsx")
    print(f"  - optimization_summary.json")
    print(f"  - figures/ (trajectory plots)")
    
    # Save final summary
    final_summary = {
        'run_id': run_id,
        'config_path': str(args.config),
        'best_fitness': float(best_fitness),
        'generations_completed': current_generation,
        'population_size': config.evolution.population_size,
        'seed': seed,
        'enable_jga': enable_jga
    }
    save_json(output_dir / "optimization_summary.json", final_summary)

    # One self-contained record per run: design point, outcome, trust flags, provenance.
    record = {
        'run_id': run_id,
        'label': run_record.run_label(config),
        'config_path': str(args.config),
        'started': t_start.isoformat(timespec='seconds'),
        'finished': datetime.now().isoformat(timespec='seconds'),
        'wall_seconds': round((datetime.now() - t_start).total_seconds(), 1),
        'code': run_record.code_provenance(),
        'design': run_record.design_point(config),
        'evolution': {
            'population_size': config.evolution.population_size,
            'generations_requested': generations,
            'generations_completed': current_generation,
            'simulations_new': n_new_cum,
            'cache_copies': cache_copies,
            'max_simulations': max_simulations,
            'restart_window_sims': restart_window,
            'restart_min_gain': restart_min_gain if restart_window else None,
            'restart_band': list(restart_band) if restart_window else None,
            'log_population': bool(pop_path),
            'optimizer': optimizer,
            'mutation_rate': mutation_rate,
            'mutation_std_dev': mutation_std_dev,
            'mutation_mode': config.evolution.mutation_mode,
            'ic_mutation_scale': config.evolution.ic_mutation_scale,
            'seed': seed,
            'init_mode': config.init.init_mode,
            'warm_start_mix_fraction': config.init.warm_start_mix_fraction,
            'warm_start_chromosome_path': config.init.warm_start_chromosome_path,
        },
        'simulation': {
            'rtol': rtol,
            'atol': atol,
            'refine_tol': refine_tol,
            'fast_eval': config.simulation.fast_eval,
        },
        'best': dict(best_diag or {}, fitness=float(best_fitness)),
        'best_chromosome': ([float(g) for g in best_chromosome]
                            if best_chromosome is not None else None),
    }
    if restart_window or cma_drv is not None:
        record['attempts'] = attempts
    if cma_drv is not None:
        record['cma'] = dict(cma_drv.summary(), popsize0=config.evolution.cma_popsize, diagonal=True)
    save_json(output_dir / "run_record.json", record)
    if best_traj is not None:
        np.savez_compressed(output_dir / "best_trajectory.npz", **best_traj)
    print("  - run_record.json")
    print("  - best_trajectory.npz")
    
    return 0


def main():
    parser = argparse.ArgumentParser(
        description="SOMBRERO Trajectory Optimization CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py simulate --config configs/paper_jga.json --chromosome configs/best_chromosome_jga.json
  python run.py optimize --config configs/paper_jga.json
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Simulate subcommand
    simulate_parser = subparsers.add_parser(
        'simulate', 
        help='Run a single trajectory simulation with a given chromosome'
    )
    simulate_parser.add_argument(
        '--config', '-c', 
        required=True, 
        help='Path to configuration JSON file'
    )
    simulate_parser.add_argument(
        '--chromosome', '-chr', 
        required=True, 
        help='Path to chromosome JSON file'
    )
    
    # Optimize subcommand
    optimize_parser = subparsers.add_parser(
        'optimize', 
        help='Run evolutionary optimization'
    )
    optimize_parser.add_argument(
        '--config', '-c', 
        required=True, 
        help='Path to configuration JSON file'
    )
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return 1
    
    if args.command == 'simulate':
        return cmd_simulate(args)
    elif args.command == 'optimize':
        return cmd_optimize(args)
    
    return 1


if __name__ == "__main__":
    sys.exit(main())
