"""One machine-readable record per optimisation run.

v1.0.0 logs the fitness trace, the best chromosome and a spreadsheet of the fittest
trajectory. That is enough to document a single run but not to build a table from many
runs that differ in launch energy, power cap and specific impulse: the design point and
the outcome have to be read back out of the configuration and a re-simulation.

This module collects both into `run_record.json`, together with the provenance of the code
that produced them and the flags that say whether a row can be trusted: whether a hard
thrust guard bound, whether the flight reached Jupiter's distance (a flight stopped by the
perihelion guard does not), and how long the cap was active.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

AU = 1.496e11
YEAR = 365.25 * 24 * 3600
MU_STRUCTURE = 0.3          # mirrors functions_trajectory_simulator_solve_ivp
GUARD_M_PROPPAY = 250.0     # kg
GUARD_MU_PROPPAY = 0.1      # fraction of launch mass
R_PERIHELION_GUARD = 0.15   # AU
R_JUPITER = 5.2             # AU
ATA_WRAP = 1.6              # revolutions; the controller input is wrapped above this


def code_provenance(repo_dir=None):
    """Commit, working-tree state and library versions, so a record identifies its code."""
    repo_dir = Path(repo_dir or __file__).resolve().parent
    out = {"python": sys.version.split()[0]}
    for mod in ("numpy", "scipy", "torch", "pandas", "cma"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    try:
        git = lambda *a: subprocess.run(("git",) + a, cwd=repo_dir, capture_output=True,
                                        text=True, timeout=10).stdout.strip()
        out["commit"] = git("rev-parse", "HEAD") or None
        # outside a git repository (a downloaded archive) there is no commit and no working-tree state
        out["dirty"] = bool(git("status", "--porcelain")) if out["commit"] else None
    except Exception:
        out["commit"], out["dirty"] = None, None
    return out


def trajectory_diagnostics(res, fitness_settings, power_cap_ratio=None, alpha_SEP=200.0,
                           kappa_inside=1.5, kappa_outside=1.5,
                           guard_m=GUARD_M_PROPPAY, guard_mu=GUARD_MU_PROPPAY):
    """Physics of one evaluated individual, from the arrays `evaluate_individual` returns.

    `m_sc` and `delta_v` come back at full solver length while `x`, `y`, `t` are truncated
    at the terminal event, so everything is sliced to the length of `t` first. The power law
    is the simulator's piecewise one, P_1AU * r^-kappa with kappa switching at 1 AU.
    """
    x, y = np.asarray(res["x"]), np.asarray(res["y"])
    n = len(np.asarray(res["t"]))
    t = np.asarray(res["t"])[:n]
    m_sc = np.asarray(res["m_sc"])[:n]
    dv = np.asarray(res["delta_v"])[:n]
    uP = np.asarray(res["u_PowerThrottle"])[:n]
    Tx, Ty = np.asarray(res["Tx_h"])[:n], np.asarray(res["Ty_h"])[:n]
    R = np.hypot(x[:n], y[:n]) / AU
    m0, P_0, m_EPS = float(m_sc[0]), float(res["P_0"]), float(res["m_EPS"])

    P_uncapped = P_0 * (1.0 / R) ** np.where(R < 1.0, kappa_inside, kappa_outside)
    P_avail = P_uncapped.copy()
    if power_cap_ratio is not None:
        P_avail = np.minimum(P_avail, power_cap_ratio * P_0)
    thrusting = np.hypot(Tx, Ty) > 0
    P_rated = float(P_avail[thrusting].max()) if thrusting.any() else float(P_avail.max())

    m_PropPay = m_sc - MU_STRUCTURE * m0 - m_EPS
    mu_PropPay = m_PropPay / m0
    commanded = (uP > 0) & (R <= R_JUPITER)
    capped = P_avail >= (power_cap_ratio or np.inf) * P_0 - 1e-9
    dt = np.diff(t, prepend=t[0])

    # perihelion, and the aphelion the trajectory pumps out to before diving in
    inside = R < R_JUPITER * (1 - 1e-9)
    i_end = int(np.argmax(~inside)) if (~inside).any() else n - 1
    i_peri = int(np.argmin(R[:i_end + 1])) if i_end > 0 else int(np.argmin(R))
    i_aph = int(np.argmax(R[:i_peri + 1])) if i_peri > 0 else 0

    # The controller's accumulated-true-anomaly input is wrapped by a full revolution once it
    # exceeds 1.6 inside 3 AU (a constant of the v1.0.0 code; its reference trajectories peak at
    # 1.56). A run that crosses it steers through a discontinuity and is not a design point.
    ata = np.asarray(res["accumulated_true_anomaly_normalized"])[:n]
    # The stored input is the wrapped one, so the test uses the geometry: the polar angle from the
    # launch point, unwrapped, which the controller's input tracks before the wrap.
    geo = np.unwrap(np.arctan2(y[:n], x[:n])) / (2 * np.pi)
    geo = geo - geo[0]
    wrap_fired = bool(((geo > ATA_WRAP) & (R < 3.0)).any())

    t200 = res.get("t_200AU", np.nan)
    jga = res.get("JGA_results")
    jga_dv = float(jga["JGA_delta_v"].values[0]) if jga is not None else None
    if jga_dv is not None and not np.isfinite(jga_dv):
        jga_dv = None   # no assist (Jupiter's distance not reached); NaN is not valid JSON

    # The specific impulse of the flight, computed over the thrust arcs as impulse per propellant weight,
    # sum(T dt) / sum(T/Isp dt).
    Isp = np.asarray(res["Isp"], dtype=float)[:n] if "Isp" in res else None
    Tw = np.hypot(Tx, Ty) * dt
    has_isp = Isp is not None and thrusting.any() and (Tw[thrusting] > 0).any()
    isp_eff = float(Tw[thrusting].sum() / (Tw[thrusting] / Isp[thrusting]).sum()) if has_isp else None

    return {
        "m0_kg": m0,
        "P_1AU_kW": P_0 / 1e3,
        "P_rated_kW": P_rated / 1e3,
        "peak_factor_used": P_rated / P_0,
        "m_EPS_kg": m_EPS,
        "m_structure_kg": float(res["m_structure"]),
        "m_propellant_kg": float(res["m_propellant"]),
        "m_payload_kg": float(res["m_payload"]),
        "delta_v_m_s": float(dv[-1]),
        "t_200AU_yr": float(t200 / YEAR) if np.isfinite(t200) else None,
        "r_min_AU": float(R.min()),
        "r_perihelion_AU": float(R[i_peri]),
        "r_aphelion_before_perihelion_AU": float(R[i_aph]),
        "t_perihelion_yr": float(t[i_peri] / YEAR),
        "thrust_on_fraction": float(thrusting.mean()),
        "Isp_effective_s": isp_eff,
        "max_accum_true_anomaly": float(ata.max()),
        "max_geometric_true_anomaly_inside_3AU": float(geo[R < 3.0].max()) if (R < 3.0).any() else None,
        "jga_delta_v_m_s": jga_dv,
        "flags": {
            # a guard that cuts commanded thrust makes the payload an artefact of the guard
            "guard_mass_bound": bool((commanded & (m_PropPay < guard_m)).any()),
            "guard_fraction_bound": bool((commanded & (mu_PropPay < guard_mu)).any()),
            "min_mu_PropPay": float(mu_PropPay.min()),
            "min_m_PropPay_kg": float(m_PropPay.min()),
            "true_anomaly_wrap_fired": wrap_fired,
            # cannot fire: the arrays end before the event sample. A run stopped by the 0.15 AU guard
            # never reaches 5.2 AU and has no arrival time (reached_5_2_AU and t200_finite are false);
            # the flag stays so that every record has the keys of those in data/runs/.
            "perihelion_guard_hit": bool(R.min() <= R_PERIHELION_GUARD * (1 + 1e-9)),
            "reached_5_2_AU": bool(R.max() >= R_JUPITER * (1 - 1e-9)),
            "t200_finite": bool(np.isfinite(t200)),
            "cap_active_days": float(dt[capped & thrusting].sum() / 86400.0),
            "cap_shed_kWd": float((P_uncapped - P_avail)[thrusting].dot(
                dt[thrusting]) / 86400.0 / 1e3),
        },
    }


def design_point(config):
    """The design variables that distinguish one run from another."""
    ic, ep, fit = config.initial_conditions, config.electric_propulsion, config.fitness
    return {
        "case": "JGA" if config.simulation.enable_jga else "direct",
        "C3_km2_s2": ic.fixed_C3 if ic.fix_C3 else None,
        "C3_fixed": ic.fix_C3,
        "launch_angle_rad": ic.fixed_launch_angle_rad if ic.fix_launch_angle else None,
        "mu_prop_pay": ic.fixed_mu if ic.fix_mu else None,
        "mu_fixed": ic.fix_mu,
        "Isp_s": ep.Isp,
        "efficiency": ep.efficiency,
        "power_cap_ratio": getattr(ep, "power_cap_ratio", None),
        "kappa_inside": getattr(ep, "kappa_inside", 1.5),
        "kappa_outside": getattr(ep, "kappa_outside", 1.5),
        "alpha_model": getattr(ep, "alpha_model", "fixed"),
        "alpha_array_ref": getattr(ep, "alpha_array_ref", None),
        "alpha_ppu_ref": getattr(ep, "alpha_ppu_ref", None),
        "technology_factor": getattr(ep, "technology_factor", None),
        "alpha_SEP_W_kg": 200.0,
        "mu_structure": MU_STRUCTURE,
        "R_SOM_design_AU": fit.R_SolarOBerth_Design,
        "R_SOM_upper_AU": fit.R_SolarOberth_UpperBound,
        "oberth_shape": getattr(fit, "oberth_shape", "peaked"),
        "steering": getattr(config.neuro, "steering", "half"),
        "t_mission_target_yr": fit.t_mission_target / YEAR,
        "m_payload_target_kg": fit.m_payload_target,
    }


def run_label(config):
    """Short label of the design point as the config sets it: route, launch energy, power cap,
    specific impulse and mass fraction. The power cap and the specific impulse appear with the
    config's fixed values, also where free_cap and free_Isp make them genes."""
    d = design_point(config)
    cap = d["power_cap_ratio"]
    parts = [d["case"],
             f"C3_{d['C3_km2_s2']:g}" if d["C3_km2_s2"] is not None else "C3free",
             f"cap_{cap:g}" if cap is not None else "uncapped",
             f"Isp_{d['Isp_s']:g}",
             f"mu_{d['mu_prop_pay']:.4g}" if d["mu_prop_pay"] is not None else "mufree"]
    return "-".join(parts)
