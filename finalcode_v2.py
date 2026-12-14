"""
Stochastic Multi-Objective Co-Optimization of PV / BESS / EVCS (with V2G and IEEE 1547-2018 Smart Inverters) on Radial Distribution (Modified IEEE 33-Bus and Standard Baran & Wu IEEE 69-Bus).

Implements all upgrades:
  1. Multi-period (24-h AC-QSTS) stochastic co-optimization (56 decision variables: PV/EVCS/BESS buses, PV MW, BESS MW & MWh, PV/BESS Volt-VAR
     biases, 24 hourly BESS setpoints, and 24 hourly V2G dispatch modulation factors) over k-means reduced probability-weighted PV/load/EV scenarios,
     enforcing strict BESS SoC limits and 24-h energy neutrality.
  2. Multi-metaheuristic benchmarking:
     - Single-objective (PSO, APSO, GA with tournament+elitism, GWO with persistent alpha/beta/delta archive, WOA with persistent leader) over 
       30 independent trials (default) with Friedman + Iman-Davenport test, dynamic best-ranked control Wilcoxon + Holm-Bonferroni correction,
       all-pairs Wilcoxon matrix, Vargha-Delaney A12, and Cliff's delta.
     - Multi-objective (NSGA-II vs. MOPSO) using Deb's Constrained-Domination Principle (CDP), evaluated via exact 3-D Hypervolume (HV) and Schott's
       Spacing (SP), plus TOPSIS compromise selection & weight sensitivity.
  3. Deeper electrical & EV modeling:
     - Feeder-scaled DER capacity bounds and 1.10x smart-inverter oversizing (P^2 + Q^2 <= (1.10 * P_rated)^2) with IEEE 1547-2018 Volt-VAR deadband
       and optional PV-STATCOM Q-at-night standby loss modeling.
     - Energy-balanced stochastic EV fleet model (60 EVs, arrival/dwell/SoC, 7/50 kW chargers, 30-port & 0.30 MW caps) with pre-checked V2G recharge
       feasibility and unmet-energy tracking across uncoordinated, coordinated, and V2G modes; realistic candidate bus set for EVCS siting.
     - Cyclic BESS degradation cost, full DER vs. total feeder NPC breakdown, 6-stage ablation study, and 100-day out-of-sample Monte Carlo validation.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import json
import multiprocessing as mp
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandapower as pp
import pandapower.networks as pn

from scipy.stats import f as f_dist
from scipy.stats import friedmanchisquare, wilcoxon


# =============================================================================
# 1. GLOBAL CONFIGURATION & FEEDER-PARAMETERIZED SPECIFICATIONS
# =============================================================================

V_MIN = 0.95
V_MAX = 1.05

# Multi-objective seeds (5 independent runs each for NSGA-II and MOPSO)
SEEDS = [7, 17, 27, 37, 47]

# Single-objective comparative benchmark trials (Q1 standard: 25-30)
BENCHMARK_TRIALS = 30

# Active network case ("33" or "69") and runtime toggles
NETWORK_CASE = "33"
WORKERS = 1
PV_NIGHT_VAR = False
UNCONSTRAINED_EV_BUS = False
ACTIVE_EV_MODE = "v2g"

# Modified IEEE 33-bus commercial corridor addition
COMMERCIAL_FEEDER_BUS = 17  # 0-based (Bus 18)
COMMERCIAL_FEEDER_P_MW = 0.20
COMMERCIAL_FEEDER_Q_MVAR = 0.08
THERMAL_RATING_FACTOR = 0.90

# Line ampacity calibration (replaces inert stock max_i_ka = 89999 kA)
AMPACITY_MARGIN = 1.50
AMPACITY_MIN_KA = 0.10

# Smart inverter parameters (IEEE 1547-2018 Volt-VAR + 1.10x oversizing)
INVERTER_OVERSIZE_FACTOR = 1.10
PV_NIGHT_STANDBY_LOSS_FRAC = 0.015  # 1.5% active standby loss if Q-at-night on
VOLT_VAR_V1 = 0.95
VOLT_VAR_V2 = 0.98
VOLT_VAR_V3 = 1.02
VOLT_VAR_V4 = 1.05

# BESS physical & degradation parameters
DT_H = 1.0
SOC_MIN = 0.20
SOC_MAX = 0.90
SOC_INITIAL = 0.50
ETA_CH = 0.95
ETA_DIS = 0.95
BESS_DEGRADATION_COST_PER_MWH = 35.0  # USD per MWh throughput

# Economic parameters (20-year lifecycle)
PV_COST_PER_MW = 650_000.0
BESS_POWER_COST_PER_MW = 300_000.0
BESS_ENERGY_COST_PER_MWH = 180_000.0
ANNUAL_OM_FRACTION = 0.02
DISCOUNT_RATE = 0.08
PROJECT_LIFETIME_YEARS = 20

# Time-of-use electricity tariff ($/kWh)
TOU_TARIFF = np.array(
    [0.075] * 6
    + [0.105] * 4
    + [0.095] * 6
    + [0.180] * 5
    + [0.110] * 3,
    dtype=float,
)

# Feeder-specific sizing limits and realistic commercial/residential EVCS buses
# (0-based bus indices; excludes slack-adjacent low-impedance laterals so EV
# mode studies reflect realistic distribution corridor siting)
NETWORK_SPECS: dict[str, dict] = {
    "33": {
        "n_bus": 33,
        "pv_max_mw": 1.50,
        "bess_max_mw": 1.00,
        "bess_max_mwh": 4.00,
        "ev_candidate_buses": [
            5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
            23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
        ],
        "loss_scale_mw": 0.25,
        "vdev_scale": 0.15,
        "npc_scale_usd": 35_000_000.0,
    },
    "69": {
        "n_bus": 69,
        "pv_max_mw": 2.00,
        "bess_max_mw": 1.50,
        "bess_max_mwh": 6.00,
        "ev_candidate_buses": [
            10, 11, 16, 17, 20, 48, 49, 50, 58, 59, 60, 61, 62, 63, 64,
        ],
        "loss_scale_mw": 0.25,
        "vdev_scale": 0.15,
        "npc_scale_usd": 35_000_000.0,
    },
}

# Decision vector (DIM = 56):
#   0      : PV bus (0-based)
#   1      : EVCS bus (index into ev_candidate_buses or 1..n_bus-1)
#   2      : BESS bus (0-based)
#   3      : PV capacity (MW)
#   4      : BESS power rating (MW)
#   5      : BESS energy capacity (MWh)
#   6      : PV Volt-VAR bias (p.u. of Q_lim, in [-0.25, 0.25])
#   7      : BESS Volt-VAR bias (p.u. of Q_lim, in [-0.25, 0.25])
#   8..31  : 24 hourly BESS active power setpoints (MW, +discharge / -charge)
#   32..55 : 24 hourly V2G aggregator dispatch authorizations (in [0.0, 1.0])
DIM = 56

EV_MODES = ("uncoordinated", "coordinated", "v2g")


def get_bounds(network_case: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return feeder-parameterized lower and upper decision bounds."""
    case = network_case or NETWORK_CASE
    spec = NETWORK_SPECS[case]
    n_bus = spec["n_bus"]
    ev_hi = (n_bus - 1) if UNCONSTRAINED_EV_BUS else (len(spec["ev_candidate_buses"]) - 1)
    ev_lo = 1 if UNCONSTRAINED_EV_BUS else 0

    lo = np.array(
        [1, ev_lo, 1, 0.10, 0.10, 0.25, -0.25, -0.25]
        + [-spec["bess_max_mw"]] * 24
        + [0.0] * 24,
        dtype=float,
    )
    hi = np.array(
        [n_bus - 1, ev_hi, n_bus - 1,
         spec["pv_max_mw"], spec["bess_max_mw"], spec["bess_max_mwh"],
         0.25, 0.25]
        + [spec["bess_max_mw"]] * 24
        + [1.0] * 24,
        dtype=float,
    )
    return lo, hi


# =============================================================================
# 1b. IEEE 69-BUS DATA (Baran & Wu radial feeder, 12.66 kV, 10 MVA base)
# =============================================================================
IEEE69_BRANCHES = """1 2 0.0005 0.0012
2 3 0.0005 0.0012
3 4 0.0015 0.0036
4 5 0.0251 0.0294
5 6 0.3660 0.1864
6 7 0.3811 0.1941
7 8 0.0922 0.0470
8 9 0.0493 0.0251
9 10 0.8190 0.2707
10 11 0.1872 0.0619
11 12 0.7114 0.2351
12 13 1.0300 0.3400
13 14 1.0440 0.3450
14 15 1.0580 0.3496
15 16 0.1966 0.0650
16 17 0.3744 0.1238
17 18 0.0047 0.0016
18 19 0.3276 0.1083
19 20 0.2106 0.0690
20 21 0.3416 0.1129
21 22 0.0140 0.0046
22 23 0.1591 0.0526
23 24 0.3463 0.1145
24 25 0.7488 0.2475
25 26 0.3089 0.1021
26 27 0.1732 0.0572
3 28 0.0044 0.0108
28 29 0.0640 0.1565
29 30 0.3978 0.1315
30 31 0.0702 0.0232
31 32 0.3510 0.1160
32 33 0.8390 0.2816
33 34 1.7080 0.5646
34 35 1.4740 0.4873
3 36 0.0044 0.0108
36 37 0.0640 0.1565
37 38 0.1053 0.1230
38 39 0.0304 0.0355
39 40 0.0018 0.0021
40 41 0.7283 0.8509
41 42 0.3100 0.3623
42 43 0.0410 0.0478
43 44 0.0092 0.0116
44 45 0.1089 0.1373
45 46 0.0009 0.0012
4 47 0.0034 0.0084
47 48 0.0851 0.2083
48 49 0.2898 0.7091
49 50 0.0822 0.2011
8 51 0.0928 0.0473
51 52 0.3319 0.1114
9 53 0.1740 0.0886
53 54 0.2030 0.1034
54 55 0.2842 0.1447
55 56 0.2813 0.1433
56 57 1.5900 0.5337
57 58 0.7837 0.2630
58 59 0.3042 0.1006
59 60 0.3861 0.1172
60 61 0.5075 0.2585
61 62 0.0974 0.0496
62 63 0.1450 0.0738
63 64 0.7105 0.3619
64 65 1.0410 0.5302
11 66 0.2012 0.0611
66 67 0.0047 0.0014
12 68 0.7394 0.2444
68 69 0.0047 0.0016"""

IEEE69_LOADS_KW_KVAR = {
    6: (2.6, 2.2), 7: (40.4, 30), 8: (75, 54), 9: (30, 22), 10: (28, 19),
    11: (145, 104), 12: (145, 104), 13: (8, 5), 14: (8, 5.5), 16: (45.5, 30),
    17: (60, 35), 18: (60, 35), 20: (1, 0.6), 21: (114, 81), 22: (5, 3.5),
    24: (28, 20), 26: (14, 10), 27: (14, 10), 28: (26, 18.6), 29: (26, 18.6),
    33: (14, 10), 34: (19.5, 14), 35: (6, 4), 36: (26, 18.55), 37: (26, 18.55),
    39: (24, 17), 40: (24, 17), 41: (1.2, 1), 43: (6, 4.3), 45: (39.22, 26.3),
    46: (39.22, 26.3), 48: (79, 56.4), 49: (384.7, 274.5), 50: (384.7, 274.5),
    51: (40.5, 28.3), 52: (3.6, 2.7), 53: (4.35, 3.5), 54: (26.4, 19),
    55: (24, 17.2), 59: (100, 72), 61: (1244, 888), 62: (32, 23),
    64: (227, 162), 65: (59, 42), 66: (18, 13), 67: (18, 13), 68: (28, 20),
    69: (28, 20),
}


def get_out_dir(custom_dir: Path | None = None) -> Path:
    out = Path(custom_dir).resolve() if custom_dir is not None else (
        Path(__file__).resolve().parent / "results_q1"
    )
    out.mkdir(parents=True, exist_ok=True)
    return out


# =============================================================================
# 2. NETWORK BUILDER
# =============================================================================

def _assign_ampacity(net: pp.pandapowerNet) -> None:
    """Derive realistic thermal ratings from base-case (100% load) currents."""
    probe = copy.deepcopy(net)
    pp.runpp(probe, algorithm="nr", init="flat", calculate_voltage_angles=False, numba=False)
    i_base = probe.res_line.i_ka.to_numpy(dtype=float)
    rating = np.maximum(AMPACITY_MARGIN * i_base, AMPACITY_MIN_KA) * THERMAL_RATING_FACTOR
    net.line["max_i_ka"] = rating
    net.line["max_loading_percent"] = 100.0

def run_loadflow(net: pp.pandapowerNet) -> pp.pandapowerNet:
    pp.runpp(
        net,
        algorithm="nr",
        init="flat",
        calculate_voltage_angles=True,
        enforce_q_lims=True,
        max_iteration=30,
        tolerance_mva=1e-8,
        check_connectivity=False,
        numba=False,
    )
    if not net.converged:
        raise RuntimeError("AC Newton-Raphson load flow did not converge.")
    return net
    
def _build_ieee69() -> pp.pandapowerNet:
    net = pp.create_empty_network(name="IEEE 69-bus", sn_mva=10.0)
    for _ in range(69):
        pp.create_bus(net, vn_kv=12.66)
    pp.create_ext_grid(net, bus=0, vm_pu=1.0)
    for row in IEEE69_BRANCHES.strip().splitlines():
        f, t, r, x = row.split()
        pp.create_line_from_parameters(
            net,
            from_bus=int(f) - 1,
            to_bus=int(t) - 1,
            length_km=1.0,
            r_ohm_per_km=float(r),
            x_ohm_per_km=float(x),
            c_nf_per_km=0.0,
            max_i_ka=1.0,
        )
    for bus, (p_kw, q_kvar) in IEEE69_LOADS_KW_KVAR.items():
        pp.create_load(net, bus=bus - 1, p_mw=p_kw / 1000.0, q_mvar=q_kvar / 1000.0)
    return net


@lru_cache(maxsize=4)
def _cached_base_network(network_case: str) -> pp.pandapowerNet:
    if network_case == "33":
        net = pn.case33bw()
        if len(net.bus) != 33:
            raise RuntimeError("Expected exactly 33 buses.")
        pp.create_load(
            net,
            bus=COMMERCIAL_FEEDER_BUS,
            p_mw=COMMERCIAL_FEEDER_P_MW,
            q_mvar=COMMERCIAL_FEEDER_Q_MVAR,
            name="Added commercial EV corridor feeder",
        )
    elif network_case == "69":
        net = _build_ieee69()
        if len(net.bus) != 69 or len(net.line) != 68:
            raise RuntimeError("Expected exactly 69 buses and 68 lines.")
    else:
        raise ValueError(f"NETWORK_CASE must be '33' or '69', got {network_case!r}.")

    _assign_ampacity(net)
    return net


def make_network(network_case: str | None = None) -> pp.pandapowerNet:
    return copy.deepcopy(_cached_base_network(network_case or NETWORK_CASE))


def get_bus_count(network_case: str | None = None) -> int:
    return NETWORK_SPECS[network_case or NETWORK_CASE]["n_bus"]


# =============================================================================
# 3. AC POWER FLOW & ELECTRICAL INDICES
# =============================================================================

def scale_loads(net: pp.pandapowerNet, factor: float) -> None:
    net.load.loc[:, "p_mw"] *= factor
    net.load.loc[:, "q_mvar"] *= factor


def total_active_loss_mw(net: pp.pandapowerNet) -> float:
    line_loss = float(net.res_line.pl_mw.sum()) if len(net.res_line) else 0.0
    trafo_loss = float(net.res_trafo.pl_mw.sum()) if len(net.res_trafo) else 0.0
    return line_loss + trafo_loss


def voltage_deviation(net: pp.pandapowerNet) -> float:
    v = net.res_bus.vm_pu.to_numpy(dtype=float)
    return float(np.sum((v - 1.0) ** 2))


def voltage_stability_index(net: pp.pandapowerNet) -> float:
    """Minimum receiving-end line VSI (Chakravorty & Das, vectorised)."""
    if len(net.line) == 0:
        return float("nan")
    line = net.line[net.line.in_service.astype(bool)]
    if len(line) == 0:
        return float("nan")

    idx = line.index.to_numpy()
    fb = line.from_bus.to_numpy(dtype=int)
    base_mva = float(net.sn_mva)
    bus_pos = net.bus.index.get_indexer(fb)

    v_send = net.res_bus.vm_pu.to_numpy(dtype=float)[bus_pos]
    vn_kv = net.bus.vn_kv.to_numpy(dtype=float)[bus_pos]
    z_base = vn_kv ** 2 / base_mva
    length = line.length_km.to_numpy(dtype=float)

    r_pu = line.r_ohm_per_km.to_numpy(dtype=float) * length / z_base
    x_pu = line.x_ohm_per_km.to_numpy(dtype=float) * length / z_base
    p_pu = -net.res_line.loc[idx, "p_to_mw"].to_numpy(dtype=float) / base_mva
    q_pu = -net.res_line.loc[idx, "q_to_mvar"].to_numpy(dtype=float) / base_mva

    vsi = (
        v_send ** 4
        - 4.0 * (p_pu * x_pu - q_pu * r_pu) ** 2
        - 4.0 * (p_pu * r_pu + q_pu * x_pu) * (v_send ** 2)
    )
    return float(np.min(vsi))


def volt_var_ieee1547(v_pu: float, bias_pu: float = 0.0) -> float:
    """IEEE 1547-2018 Category B piecewise-linear Volt-VAR curve with deadband.

    Returns normalized reactive output in [-1.0, +1.0] (+ = capacitive injection).
    Deadband: [V2=0.98, V3=1.02]; saturation: V1=0.95 (+1.0), V4=1.05 (-1.0).
    """
    if v_pu <= VOLT_VAR_V1:
        q_base = 1.0
    elif v_pu < VOLT_VAR_V2:
        q_base = (VOLT_VAR_V2 - v_pu) / (VOLT_VAR_V2 - VOLT_VAR_V1)
    elif v_pu <= VOLT_VAR_V3:
        q_base = 0.0
    elif v_pu < VOLT_VAR_V4:
        q_base = -(v_pu - VOLT_VAR_V3) / (VOLT_VAR_V4 - VOLT_VAR_V3)
    else:
        q_base = -1.0
    return float(np.clip(q_base + bias_pu, -1.0, 1.0))


def result_summary(net: pp.pandapowerNet, case_name: str) -> dict:
    v = net.res_bus.vm_pu
    return {
        "case": case_name,
        "min_voltage_pu": float(v.min()),
        "min_voltage_bus": int(v.idxmin()) + 1,
        "max_voltage_pu": float(v.max()),
        "max_voltage_bus": int(v.idxmax()) + 1,
        "active_losses_mw": total_active_loss_mw(net),
        "voltage_deviation_pu2": voltage_deviation(net),
        "minimum_vsi": voltage_stability_index(net),
        "converged": bool(net.converged),
    }


# =============================================================================
# 4. ENERGY-BALANCED STOCHASTIC EV / V2G MODEL
# =============================================================================

def ev_profile_detailed(
    seed: int,
    mode: str = "coordinated",
    v2g_hourly_auth: np.ndarray | None = None,
) -> dict:
    """Stochastic 60-EV fleet charging / V2G profile with strict recharge parity.

    Fixes two critical defects in the prior version:
      1. Pre-verifies each EV's non-peak recharge headroom BEFORE authorizing
         V2G discharge, ensuring vehicles return to their 80% target SoC.
      2. Removes the station-wide charging lockout during discharge hours so
         multi-port EVCS charging and V2G net naturally at the station bus.
    """
    if mode not in EV_MODES:
        raise ValueError(f"Unknown EV charging mode: {mode}")

    rng = np.random.default_rng(seed)
    n_ev = 60

    arrivals = np.clip(np.rint(rng.normal(17.5, 3.0, n_ev)).astype(int), 0, 22)
    stays = rng.integers(2, 8, n_ev)
    departures = np.minimum(24, arrivals + stays)
    capacities = rng.uniform(35.0, 85.0, n_ev)
    initial_soc = rng.uniform(0.15, 0.75, n_ev)
    charger_kw = np.where(rng.random(n_ev) < 0.25, 50.0, 7.0)

    solar_credit = np.maximum(0.0, np.sin(np.pi * (np.arange(24) - 6) / 12))
    auth = (
        np.ones(24, dtype=float)
        if v2g_hourly_auth is None
        else np.clip(np.asarray(v2g_hourly_auth, dtype=float), 0.0, 1.0)
    )

    port_count = np.zeros(24, dtype=int)
    ev_mw = np.zeros(24, dtype=float)

    total_req_grid_mwh = 0.0
    total_discharged_mwh = 0.0
    total_unmet_mwh = 0.0
    n_met = 0
    n_active = 0

    for i in range(n_ev):
        arrival = int(arrivals[i])
        departure = int(departures[i])
        available = list(range(arrival, departure))
        if not available:
            continue
        n_active += 1

        pmax = min(float(charger_kw[i]) / 1000.0, 0.05)
        required_batt_mwh = max(0.0, (0.80 - float(initial_soc[i])) * float(capacities[i]) / 1000.0)
        req_grid_mwh = required_batt_mwh / ETA_CH
        total_req_grid_mwh += req_grid_mwh

        if mode == "uncoordinated":
            order = available
        else:
            order = sorted(
                available,
                key=lambda h: (TOU_TARIFF[h] - 0.035 * solar_credit[h], h),
            )

        discharged = 0.0
        discharge_hours: set[int] = set()

        if mode == "v2g" and initial_soc[i] > 0.40:
            # Peak hours eligible for V2G export (tariff >= 0.18 $/kWh)
            peak_hours = [
                h for h in sorted(available, key=lambda h: (-TOU_TARIFF[h], h))
                if TOU_TARIFF[h] >= 0.15 and auth[h] > 0.05
            ]
            # Non-peak hours available to recharge both baseline demand and V2G export
            non_peak_hours = [h for h in available if h not in peak_hours]

            if peak_hours and non_peak_hours:
                # Pre-check recharge headroom (conservative 85% port availability factor)
                recharge_cap_mwh = sum(
                    min(pmax, max(0.0, 0.30 - ev_mw[h]))
                    for h in non_peak_hours
                    if port_count[h] < 30
                )
                surplus_recharge_grid_mwh = max(0.0, recharge_cap_mwh - req_grid_mwh)
                max_repayable_v2g_mwh = surplus_recharge_grid_mwh * ETA_CH * ETA_DIS

                soc_v2g_budget = (
                    (float(initial_soc[i]) - 0.25)
                    * float(capacities[i]) / 1000.0
                    * ETA_DIS
                )
                discharge_budget = min(soc_v2g_budget, max_repayable_v2g_mwh, 0.025)

                for h in peak_hours:
                    if discharge_budget <= 1e-10:
                        break
                    if port_count[h] >= 30:
                        continue
                    headroom = max(0.0, 0.30 + ev_mw[h])  # allows net export down to -0.30 MW
                    if headroom <= 1e-10:
                        continue
                    power = min(pmax * float(auth[h]), discharge_budget, headroom)
                    if power <= 1e-10:
                        continue
                    ev_mw[h] -= power
                    discharged += power
                    discharge_budget -= power
                    port_count[h] += 1
                    discharge_hours.add(h)

        total_discharged_mwh += discharged
        remaining = req_grid_mwh + discharged / (ETA_DIS * ETA_CH)

        # Prioritize non-peak hours first in V2G mode, then fallback to any non-discharge hour
        charge_order = (
            [h for h in order if h not in discharge_hours]
            if mode == "v2g"
            else order
        )

        for h in charge_order:
            if remaining <= 1e-10:
                break
            if port_count[h] >= 30:
                continue
            headroom = max(0.0, 0.30 - ev_mw[h])
            if headroom <= 1e-10:
                continue
            power = min(pmax, remaining, headroom)
            if power <= 1e-10:
                continue
            ev_mw[h] += power
            remaining -= power
            port_count[h] += 1

        if remaining > 1e-6:
            total_unmet_mwh += remaining
        else:
            n_met += 1

    return {
        "ev_mw": ev_mw,
        "required_grid_mwh": float(total_req_grid_mwh),
        "delivered_net_mwh": float(np.sum(ev_mw)),
        "discharged_mwh": float(total_discharged_mwh),
        "unmet_mwh": float(total_unmet_mwh),
        "target_soc_met_pct": 100.0 * n_met / max(1, n_active),
    }


def ev_profile(
    seed: int,
    mode: str = "coordinated",
    v2g_hourly_auth: np.ndarray | None = None,
) -> np.ndarray:
    return ev_profile_detailed(seed, mode, v2g_hourly_auth)["ev_mw"]


# =============================================================================
# 5. STOCHASTIC PV/LOAD MODELS & K-MEANS SCENARIO REDUCTION
# =============================================================================

def stochastic_profiles(
    seed: int,
    ev_mode: str = "coordinated",
    v2g_hourly_auth: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    hour = np.arange(24)

    pv = np.maximum(0.0, np.sin(np.pi * (hour - 6) / 12))
    season_factor = rng.uniform(0.75, 1.15)
    cloud_factor = rng.lognormal(mean=0.0, sigma=0.12, size=24)
    pv = np.clip(pv * season_factor * cloud_factor, 0.0, 1.0)

    daily_load = np.array([
        0.62, 0.58, 0.55, 0.54, 0.56, 0.62, 0.72, 0.82,
        0.88, 0.90, 0.91, 0.90, 0.88, 0.87, 0.88, 0.91,
        0.96, 1.00, 0.98, 0.94, 0.88, 0.80, 0.72, 0.66,
    ])
    seasonal_factor = rng.uniform(0.90, 1.15)
    load_profile = np.clip(
        daily_load * seasonal_factor * rng.normal(1.0, 0.025, 24),
        0.70,
        1.25,
    )

    ev_info = ev_profile_detailed(seed + 991, ev_mode, v2g_hourly_auth)
    return pv, ev_info["ev_mw"], load_profile, ev_info


def generate_reduced_scenarios(
    master_seed: int,
    n_clusters: int = 5,
    n_pool: int = 400,
) -> list[tuple[int, float]]:
    """Generate a large Monte Carlo pool and reduce via k-means medoids.

    Returns a list of (scenario_seed, probability_weight) pairs summing to 1.0.
    """
    if n_clusters <= 1:
        return [(master_seed, 1.0)]

    pool_seeds = [master_seed + 1009 * k for k in range(n_pool)]
    feats = np.empty((n_pool, 48), dtype=float)
    for i, sd in enumerate(pool_seeds):
        pv, _, load, _ = stochastic_profiles(sd, "coordinated")
        feats[i, :24] = pv
        feats[i, 24:] = load

    # Standardize features for Euclidean k-means clustering
    mu = feats.mean(axis=0)
    sigma = np.where(feats.std(axis=0) > 1e-9, feats.std(axis=0), 1.0)
    Z = (feats - mu) / sigma

    rng = np.random.default_rng(master_seed + 4242)
    # K-means++ initialization
    centers = [Z[int(rng.integers(0, n_pool))]]
    for _ in range(1, n_clusters):
        d2 = np.min(
            np.stack([np.sum((Z - c) ** 2, axis=1) for c in centers], axis=1),
            axis=1,
        )
        probs = d2 / max(float(d2.sum()), 1e-12)
        centers.append(Z[int(rng.choice(n_pool, p=probs))])
    C = np.asarray(centers)

    labels = np.zeros(n_pool, dtype=int)
    for _ in range(30):
        dists = np.sum((Z[:, None, :] - C[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(n_clusters):
            members = np.where(labels == k)[0]
            if len(members) > 0:
                C[k] = Z[members].mean(axis=0)

    scenarios: list[tuple[int, float]] = []
    for k in range(n_clusters):
        members = np.where(labels == k)[0]
        if len(members) == 0:
            continue
        # Select cluster medoid (closest actual realization to centroid)
        d_c = np.sum((Z[members] - C[k]) ** 2, axis=1)
        medoid_idx = int(members[int(np.argmin(d_c))])
        scenarios.append((pool_seeds[medoid_idx], float(len(members)) / n_pool))

    # Normalize weights cleanly
    w_sum = sum(w for _, w in scenarios)
    return [(sd, w / w_sum) for sd, w in scenarios]


# =============================================================================
# 6. DECISION VECTOR DECODING & BESS SCHEDULE REPAIR
# =============================================================================

def decode_ev_bus(ev_gene: float, network_case: str | None = None) -> int:
    case = network_case or NETWORK_CASE
    spec = NETWORK_SPECS[case]
    if UNCONSTRAINED_EV_BUS:
        return int(np.clip(np.rint(ev_gene), 1, spec["n_bus"] - 1))
    cands = spec["ev_candidate_buses"]
    idx = int(np.clip(np.rint(ev_gene), 0, len(cands) - 1))
    return int(cands[idx])


def repair_schedule(
    x: np.ndarray,
    network_case: str | None = None,
) -> np.ndarray:
    """Project decision vector onto feasible bus, BESS SoC, neutrality, and V2G bounds."""
    case = network_case or NETWORK_CASE
    spec = NETWORK_SPECS[case]
    n_bus = spec["n_bus"]
    lo, hi = get_bounds(case)

    z = np.clip(np.asarray(x, dtype=float), lo, hi).copy()

    # Decode and enforce distinct non-slack buses (PV, EVCS, BESS)
    ev_gene = int(np.clip(np.rint(z[1]), lo[1], hi[1]))
    ev_bus = decode_ev_bus(ev_gene, case)
    z[1] = float(ev_gene)

    used = {ev_bus}
    for j in (0, 2):
        b = int(np.clip(np.rint(z[j]), 1, n_bus - 1))
        if b in used:
            b = next(k for k in range(1, n_bus) if k not in used)
        z[j] = float(b)
        used.add(b)

    # Enforce BESS power bounds and 24-h cyclic energy neutrality
    pmax = float(z[4])
    energy = float(z[5])
    p = np.clip(z[8:32], -pmax, pmax)

    charge_energy = float(np.sum(-p[p < 0]) * ETA_CH * DT_H)
    discharge_energy = float(np.sum(p[p > 0]) * DT_H / ETA_DIS)

    if charge_energy <= 1e-12 or discharge_energy <= 1e-12:
        p[:] = 0.0
    elif discharge_energy > charge_energy:
        p[p > 0] *= charge_energy / discharge_energy
    else:
        p[p < 0] *= discharge_energy / charge_energy

    def soc_path_is_feasible(scale: float) -> bool:
        soc_val = SOC_INITIAL
        for power in p * scale:
            if power < 0:
                soc_val += (-power) * ETA_CH * DT_H / energy
            else:
                soc_val -= power * DT_H / (ETA_DIS * energy)
            if soc_val < SOC_MIN - 1e-9 or soc_val > SOC_MAX + 1e-9:
                return False
        return abs(soc_val - SOC_INITIAL) <= 1e-7

    if not soc_path_is_feasible(1.0):
        lo_s, hi_s = 0.0, 1.0
        for _ in range(60):
            mid = 0.5 * (lo_s + hi_s)
            if soc_path_is_feasible(mid):
                lo_s = mid
            else:
                hi_s = mid
        p *= lo_s

    z[8:32] = p
    z[32:56] = np.clip(z[32:56], 0.0, 1.0)
    return z


# =============================================================================
# 7. 24-HOUR AC-QSTS EVALUATION (WITH DEB CDP VIOLATION & FULL ECONOMICS)
# =============================================================================

def evaluate_scenario_24h(
    x: np.ndarray,
    scenario_seed: int,
    ev_mode: str = "v2g",
    network_case: str | None = None,
    enable_pv: bool = True,
    enable_bess: bool = True,
    enable_smart_inverter: bool = True,
    enable_ev: bool = True,
    pv_night_var: bool | None = None,
) -> tuple[np.ndarray, float, pd.DataFrame, dict]:
    """Run 24-h AC-QSTS load flow and return (objectives, cv, hourly_df, econ_info).

    Objectives (all minimized):
      f0: Mean hourly active network loss (MW)
      f1: Mean hourly voltage deviation + 0.01 * mean(1 / VSI)
      f2: 20-year Total Feeder Lifecycle Net Present Cost (USD)
          (CAPEX + PV(O&M) + PV(Year-10 BESS repl) + PV(BESS degradation)
           + PV(net substation energy purchase))

    Constraint violation (cv >= 0, handled via Deb's CDP):
      Mean hourly sum of voltage limit violations + thermal overload violations.
    """
    case = network_case or NETWORK_CASE
    use_night_var = PV_NIGHT_VAR if pv_night_var is None else pv_night_var

    x = repair_schedule(x, case)
    pv_bus = int(np.rint(x[0]))
    ev_bus = decode_ev_bus(x[1], case)
    bess_bus = int(np.rint(x[2]))

    pv_mw = float(x[3]) if enable_pv else 0.0
    bess_mw = float(x[4]) if enable_bess else 0.0
    bess_mwh = float(x[5]) if enable_bess else 0.0

    pv_q_bias = float(x[6]) if enable_smart_inverter else 0.0
    bess_q_bias = float(x[7]) if enable_smart_inverter else 0.0

    p_bess = x[8:32] if enable_bess else np.zeros(24, dtype=float)
    v2g_auth = x[32:56] if (enable_ev and ev_mode == "v2g") else None

    pv_prof, ev_prof, load_prof, ev_info = stochastic_profiles(
        scenario_seed, ev_mode, v2g_auth,
    )
    if not enable_ev:
        ev_prof = np.zeros(24, dtype=float)

    s_pv_rated = INVERTER_OVERSIZE_FACTOR * pv_mw
    s_bess_rated = INVERTER_OVERSIZE_FACTOR * bess_mw

    net = make_network(case)
    base_load_idx = net.load.index.to_numpy().copy()
    base_load_p = net.load.p_mw.to_numpy(dtype=float).copy()
    base_load_q = net.load.q_mvar.to_numpy(dtype=float).copy()

    pv_idx = pp.create_sgen(net, bus=pv_bus, p_mw=0.0, q_mvar=0.0, name="PV inverter")
    pv_standby_idx = pp.create_load(net, bus=pv_bus, p_mw=0.0, q_mvar=0.0, name="PV night standby")
    ev_load_idx = pp.create_load(net, bus=ev_bus, p_mw=0.0, q_mvar=0.0, name="EV charging")
    ev_sgen_idx = pp.create_sgen(net, bus=ev_bus, p_mw=0.0, q_mvar=0.0, name="EV V2G")
    bess_sgen_idx = pp.create_sgen(net, bus=bess_bus, p_mw=0.0, q_mvar=0.0, name="BESS discharge")
    bess_load_idx = pp.create_load(net, bus=bess_bus, p_mw=0.0, q_mvar=0.0, name="BESS charge")

    losses: list[float] = []
    vdev: list[float] = []
    inv_vsi: list[float] = []
    violations: list[float] = []
    grid_cost_daily: list[float] = []
    hourly_rows: list[dict] = []

    soc = SOC_INITIAL
    bess_throughput_mwh = 0.0

    for h in range(24):
        f_load = float(load_prof[h])
        net.load.loc[base_load_idx, "p_mw"] = base_load_p * f_load
        net.load.loc[base_load_idx, "q_mvar"] = base_load_q * f_load

        # PV active power
        p_pv = float(pv_mw * pv_prof[h])
        if enable_pv and enable_smart_inverter and (use_night_var or p_pv >= 0.01 * max(pv_mw, 1e-9)):
            qpv_lim = float(np.sqrt(max(0.0, s_pv_rated ** 2 - p_pv ** 2)))
        else:
            qpv_lim = 0.0

        net.sgen.at[pv_idx, "p_mw"] = p_pv
        net.sgen.at[pv_idx, "q_mvar"] = 0.0
        net.load.at[pv_standby_idx, "p_mw"] = 0.0

        # EV charging / V2G export
        ev_p = float(ev_prof[h])
        if ev_p >= 0.0:
            net.load.at[ev_load_idx, "p_mw"] = ev_p
            net.load.at[ev_load_idx, "q_mvar"] = 0.05 * ev_p
            net.sgen.at[ev_sgen_idx, "p_mw"] = 0.0
        else:
            net.load.at[ev_load_idx, "p_mw"] = 0.0
            net.load.at[ev_load_idx, "q_mvar"] = 0.0
            net.sgen.at[ev_sgen_idx, "p_mw"] = -ev_p
        net.sgen.at[ev_sgen_idx, "q_mvar"] = 0.0

        # BESS active power & SoC transition
        soc_start = soc
        p = float(p_bess[h])
        bess_throughput_mwh += abs(p) * DT_H

        net.sgen.at[bess_sgen_idx, "q_mvar"] = 0.0
        net.load.at[bess_load_idx, "q_mvar"] = 0.0

        if enable_bess and bess_mwh > 1e-9:
            if p >= 0.0:
                soc -= p * DT_H / (ETA_DIS * bess_mwh)
                net.sgen.at[bess_sgen_idx, "p_mw"] = p
                net.load.at[bess_load_idx, "p_mw"] = 0.0
            else:
                soc += (-p) * ETA_CH * DT_H / bess_mwh
                net.sgen.at[bess_sgen_idx, "p_mw"] = 0.0
                net.load.at[bess_load_idx, "p_mw"] = -p
            qb_lim = (
                float(np.sqrt(max(0.0, s_bess_rated ** 2 - p ** 2)))
                if enable_smart_inverter
                else 0.0
            )
        else:
            net.sgen.at[bess_sgen_idx, "p_mw"] = 0.0
            net.load.at[bess_load_idx, "p_mw"] = 0.0
            qb_lim = 0.0

        # First AC power flow (sense local bus voltages)
        run_loadflow(net)

        if enable_smart_inverter and (qpv_lim > 1e-9 or qb_lim > 1e-9):
            vpv = float(net.res_bus.at[pv_bus, "vm_pu"])
            vbess = float(net.res_bus.at[bess_bus, "vm_pu"])

            q_pv = volt_var_ieee1547(vpv, pv_q_bias) * qpv_lim if qpv_lim > 1e-9 else 0.0
            q_bess = volt_var_ieee1547(vbess, bess_q_bias) * qb_lim if qb_lim > 1e-9 else 0.0

            net.sgen.at[pv_idx, "q_mvar"] = q_pv
            # Account for nighttime PV-STATCOM inverter standby losses if enabled
            if use_night_var and p_pv < 0.01 * max(pv_mw, 1e-9) and abs(q_pv) > 1e-9:
                net.load.at[pv_standby_idx, "p_mw"] = PV_NIGHT_STANDBY_LOSS_FRAC * abs(q_pv)

            if abs(q_bess) > 1e-9:
                if p >= 0.0:
                    net.sgen.at[bess_sgen_idx, "q_mvar"] = q_bess
                else:
                    net.load.at[bess_load_idx, "q_mvar"] = -q_bess

            # Second AC power flow with IEEE 1547-2018 Volt-VAR response
            run_loadflow(net)
        else:
            q_pv = 0.0
            q_bess = 0.0

        if enable_bess and (soc < SOC_MIN - 1e-6 or soc > SOC_MAX + 1e-6):
            raise ValueError("SOC constraint violated after schedule repair.")

        v = net.res_bus.vm_pu.to_numpy(dtype=float)
        loss_h = total_active_loss_mw(net)
        vdev_h = voltage_deviation(net)
        vsi_h = voltage_stability_index(net)

        losses.append(loss_h)
        vdev.append(vdev_h)
        inv_vsi.append(1.0 / max(float(vsi_h), 1e-6))

        voltage_violation = float(
            np.maximum(0.0, V_MIN - v).sum() + np.maximum(0.0, v - V_MAX).sum()
        )

        line_loading = net.res_line.loading_percent.to_numpy(dtype=float)
        line_limits = (
            net.line.max_loading_percent.to_numpy(dtype=float)
            if "max_loading_percent" in net.line
            else np.full(len(line_loading), 100.0)
        )
        valid_lines = np.isfinite(line_loading) & net.line.in_service.to_numpy(dtype=bool)
        thermal_violation = float(
            np.maximum(0.0, line_loading[valid_lines] - line_limits[valid_lines]).sum() / 100.0
        )
        violations.append(voltage_violation + thermal_violation)

        grid_exchange_mw = float(net.res_ext_grid.p_mw.sum())
        import_mw = max(0.0, grid_exchange_mw)
        export_mw = max(0.0, -grid_exchange_mw)
        grid_cost_daily.append(
            (import_mw - 0.50 * export_mw) * float(TOU_TARIFF[h]) * 1000.0
        )

        max_loading = float(line_loading[valid_lines].max()) if np.any(valid_lines) else float("nan")

        hourly_rows.append({
            "hour": h,
            "load_scale": f_load,
            "pv_bus_number": pv_bus + 1,
            "evcs_bus_number": ev_bus + 1,
            "bess_bus_number": bess_bus + 1,
            "pv_p_mw": p_pv,
            "pv_q_mvar": q_pv,
            "ev_net_mw": ev_p,
            "bess_p_mw": p,
            "bess_q_mvar": q_bess,
            "bess_soc_start_pu": soc_start,
            "bess_soc_end_pu": soc,
            "min_voltage_pu": float(v.min()),
            "min_voltage_bus": int(np.argmin(v)) + 1,
            "max_voltage_pu": float(v.max()),
            "active_losses_mw": loss_h,
            "voltage_deviation_pu2": vdev_h,
            "minimum_vsi": vsi_h,
            "line_max_loading_percent": max_loading,
            "voltage_violation_pu": voltage_violation,
            "thermal_violation_pu": thermal_violation,
        })

    # Lifecycle economic breakdown
    pv_factor = sum(1.0 / (1.0 + DISCOUNT_RATE) ** yr for yr in range(1, PROJECT_LIFETIME_YEARS + 1))
    capex = (
        pv_mw * PV_COST_PER_MW
        + bess_mw * BESS_POWER_COST_PER_MW
        + bess_mwh * BESS_ENERGY_COST_PER_MWH
    )
    annual_om = ANNUAL_OM_FRACTION * capex
    annual_degradation = bess_throughput_mwh * BESS_DEGRADATION_COST_PER_MWH * 365.0
    annual_grid_cost = float(np.sum(grid_cost_daily)) * 365.0
    replacement_pv = (
        0.65 * (bess_mw * BESS_POWER_COST_PER_MW + bess_mwh * BESS_ENERGY_COST_PER_MWH)
        / (1.0 + DISCOUNT_RATE) ** 10
    )

    der_lifecycle_cost = capex + (annual_om + annual_degradation) * pv_factor + replacement_pv
    grid_energy_pv = annual_grid_cost * pv_factor
    total_npc = der_lifecycle_cost + grid_energy_pv

    objectives = np.array([
        float(np.mean(losses)),
        float(np.mean(vdev) + 0.01 * np.mean(inv_vsi)),
        float(total_npc),
    ], dtype=float)
    mean_cv = float(np.mean(violations))

    econ_info = {
        "capex_usd": float(capex),
        "der_lifecycle_cost_usd": float(der_lifecycle_cost),
        "grid_energy_pv_usd": float(grid_energy_pv),
        "total_npc_usd": float(total_npc),
        "annual_degradation_usd": float(annual_degradation),
        "bess_daily_throughput_mwh": float(bess_throughput_mwh),
        "ev_required_grid_mwh": ev_info["required_grid_mwh"],
        "ev_delivered_net_mwh": ev_info["delivered_net_mwh"],
        "ev_discharged_mwh": ev_info["discharged_mwh"],
        "ev_unmet_mwh": ev_info["unmet_mwh"],
        "ev_target_soc_met_pct": ev_info["target_soc_met_pct"],
    }

    return objectives, mean_cv, pd.DataFrame(hourly_rows), econ_info


def evaluate_stochastic_objectives(
    x: np.ndarray,
    scenarios: list[tuple[int, float]],
    ev_mode: str = "v2g",
    network_case: str | None = None,
) -> tuple[np.ndarray, float]:
    """Probability-weighted expected objectives and constraint violation over scenarios."""
    obj_acc = np.zeros(3, dtype=float)
    cv_acc = 0.0
    for sc_seed, weight in scenarios:
        obj, cv, _, _ = evaluate_scenario_24h(x, sc_seed, ev_mode, network_case)
        obj_acc += weight * obj
        cv_acc += weight * cv
    return obj_acc, float(cv_acc)


# =============================================================================
# 8. DEB'S CONSTRAINED DOMINATION, NSGA-II, MOPSO & MO QUALITY INDICATORS
# =============================================================================

def dominates_cdp(
    f_a: np.ndarray,
    cv_a: float,
    f_b: np.ndarray,
    cv_b: float,
    tol: float = 1e-9,
) -> bool:
    """Deb's Constrained-Domination Principle (CDP)."""
    a_feas = cv_a <= tol
    b_feas = cv_b <= tol
    if a_feas and not b_feas:
        return True
    if not a_feas and b_feas:
        return False
    if not a_feas and not b_feas:
        return cv_a < cv_b - tol
    return bool(np.all(f_a <= f_b) and np.any(f_a < f_b))


def nondominated_sort_cdp(F: np.ndarray, CV: np.ndarray) -> list[list[int]]:
    n_pop = len(F)
    S: list[list[int]] = [[] for _ in range(n_pop)]
    n = np.zeros(n_pop, dtype=int)
    fronts: list[list[int]] = [[]]

    for p in range(n_pop):
        for q in range(n_pop):
            if p == q:
                continue
            if dominates_cdp(F[p], float(CV[p]), F[q], float(CV[q])):
                S[p].append(q)
            elif dominates_cdp(F[q], float(CV[q]), F[p], float(CV[p])):
                n[p] += 1
        if n[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding(F: np.ndarray, front: list[int]) -> np.ndarray:
    d = np.zeros(len(front), dtype=float)
    if len(front) <= 2:
        return np.full(len(front), np.inf)
    for j in range(F.shape[1]):
        order = np.argsort(F[front, j])
        d[order[0]] = np.inf
        d[order[-1]] = np.inf
        lo = F[front[order[0]], j]
        hi = F[front[order[-1]], j]
        if hi - lo > 1e-15:
            for k in range(1, len(front) - 1):
                d[order[k]] += (F[front[order[k + 1]], j] - F[front[order[k - 1]], j]) / (hi - lo)
    return d


def _hv_2d_exact(points_2d: np.ndarray, ref_2d: np.ndarray) -> float:
    """Exact 2-D hypervolume for minimization points strictly below ref_2d."""
    valid = points_2d[np.all(points_2d < ref_2d, axis=1)]
    if len(valid) == 0:
        return 0.0
    order = np.argsort(valid[:, 0])
    pts = valid[order]
    hv = 0.0
    best_y = float(ref_2d[1])
    for x, y in pts:
        if y < best_y:
            hv += (float(ref_2d[0]) - float(x)) * (best_y - float(y))
            best_y = float(y)
    return float(hv)


def hypervolume_3d_exact(points: np.ndarray, ref_point: np.ndarray) -> float:
    """Exact 3-D hypervolume via z-slicing into 2-D front areas (minimization)."""
    pts = np.asarray(points, dtype=float)
    ref = np.asarray(ref_point, dtype=float)
    if pts.ndim != 2 or len(pts) == 0 or pts.shape[1] != 3:
        return 0.0
    valid = pts[np.all(pts < ref, axis=1)]
    if len(valid) == 0:
        return 0.0

    # Sort ascending by objective 2 (z-axis)
    order = np.argsort(valid[:, 2])
    valid = valid[order]
    hv = 0.0
    n = len(valid)
    for i in range(n):
        z_curr = float(valid[i, 2])
        z_next = float(valid[i + 1, 2]) if (i + 1 < n) else float(ref[2])
        dz = z_next - z_curr
        if dz > 0.0:
            area_2d = _hv_2d_exact(valid[: i + 1, :2], ref[:2])
            hv += area_2d * dz
    return float(hv)


def spacing_metric(points: np.ndarray) -> float:
    """Schott's spacing metric (SP) on normalized front (lower is more uniform)."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return 0.0
    d_min = np.empty(len(pts), dtype=float)
    for i in range(len(pts)):
        dists = np.sum(np.abs(pts - pts[i]), axis=1)
        dists[i] = np.inf
        d_min[i] = float(np.min(dists))
    return float(np.sqrt(np.mean((d_min - np.mean(d_min)) ** 2)))


def _sbx_and_mutation(
    p1: np.ndarray,
    p2: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    rng: np.random.Generator,
    pc: float = 0.9,
    pm: float | None = None,
    eta_c: float = 15.0,
    sigma_mut: float = 0.08,
) -> np.ndarray:
    """Simulated Binary Crossover (SBX) + Gaussian mutation."""
    d = len(lo)
    if pm is None:
        pm = max(1.0 / d, 0.05)

    if rng.random() < pc:
        u = rng.random(d)
        beta = np.where(
            u <= 0.5,
            (2.0 * u) ** (1.0 / (eta_c + 1.0)),
            (1.0 / np.maximum(2.0 * (1.0 - u), 1e-12)) ** (1.0 / (eta_c + 1.0)),
        )
        c1 = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
        c2 = 0.5 * ((1.0 - beta) * p1 + (1.0 + beta) * p2)
        child = c1 if rng.random() < 0.5 else c2
    else:
        child = p1.copy()

    mut_mask = rng.random(d) < pm
    if np.any(mut_mask):
        child[mut_mask] += rng.normal(0.0, sigma_mut, int(mut_mask.sum())) * (hi[mut_mask] - lo[mut_mask])
    return child


def run_nsga2(
    seed: int,
    scenarios: list[tuple[int, float]],
    population: int = 32,
    generations: int = 40,
    ev_mode: str = "v2g",
    network_case: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NSGA-II with Deb's Constrained-Domination Principle."""
    case = network_case or NETWORK_CASE
    rng = np.random.default_rng(seed)
    lo, hi = get_bounds(case)

    X = np.array([repair_schedule(rng.uniform(lo, hi), case) for _ in range(population)])
    evals = [evaluate_stochastic_objectives(x, scenarios, ev_mode, case) for x in X]
    F = np.array([e[0] for e in evals], dtype=float)
    CV = np.array([e[1] for e in evals], dtype=float)

    for gen in range(generations):
        rank = np.full(population, np.inf)
        crowd_score = np.zeros(population)
        fronts = nondominated_sort_cdp(F, CV)
        for front_rank, front in enumerate(fronts):
            rank[front] = front_rank
            cv_vals = crowding(F, front)
            for local_i, member_i in enumerate(front):
                crowd_score[member_i] = cv_vals[local_i]

        def tournament() -> int:
            i, j = rng.integers(0, population, 2)
            if rank[i] < rank[j] or (rank[i] == rank[j] and crowd_score[i] >= crowd_score[j]):
                return int(i)
            return int(j)

        children = []
        while len(children) < population:
            a, b = tournament(), tournament()
            child = _sbx_and_mutation(X[a], X[b], lo, hi, rng)
            children.append(repair_schedule(child, case))

        C = np.array(children)
        c_evals = [evaluate_stochastic_objectives(x, scenarios, ev_mode, case) for x in C]
        CF = np.array([e[0] for e in c_evals], dtype=float)
        CCV = np.array([e[1] for e in c_evals], dtype=float)

        Z = np.vstack([X, C])
        ZF = np.vstack([F, CF])
        ZCV = np.concatenate([CV, CCV])

        keep: list[int] = []
        for front in nondominated_sort_cdp(ZF, ZCV):
            if len(keep) + len(front) <= population:
                keep.extend(front)
            else:
                cd = crowding(ZF, front)
                order = np.argsort(-cd)
                remaining = population - len(keep)
                keep.extend(np.array(front)[order[:remaining]].tolist())
                break

        X, F, CV = Z[keep], ZF[keep], ZCV[keep]
        if (gen + 1) % max(1, generations // 5) == 0 or gen == generations - 1:
            n_feas = int(np.sum(CV <= 1e-9))
            pf_size = len(nondominated_sort_cdp(F, CV)[0])
            print(
                f"[NSGA-II | IEEE {case}-Bus] Seed={seed} Gen={gen + 1}/{generations} "
                f"PF={pf_size} Feasible={n_feas}/{population}",
                flush=True,
            )

    return X, F, CV


def run_mopso(
    seed: int,
    scenarios: list[tuple[int, float]],
    population: int = 32,
    generations: int = 40,
    ev_mode: str = "v2g",
    network_case: str | None = None,
    archive_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-Objective PSO (MOPSO) with Deb's CDP and crowding-distance archive."""
    case = network_case or NETWORK_CASE
    rng = np.random.default_rng(seed + 137)
    lo, hi = get_bounds(case)
    vmax = 0.25 * (hi - lo)
    max_arch = archive_size or (2 * population)

    X = np.array([repair_schedule(rng.uniform(lo, hi), case) for _ in range(population)])
    V = np.zeros_like(X)
    evals = [evaluate_stochastic_objectives(x, scenarios, ev_mode, case) for x in X]
    F = np.array([e[0] for e in evals], dtype=float)
    CV = np.array([e[1] for e in evals], dtype=float)

    P_X, P_F, P_CV = X.copy(), F.copy(), CV.copy()

    def update_archive(
        aX: np.ndarray, aF: np.ndarray, aCV: np.ndarray,
        nX: np.ndarray, nF: np.ndarray, nCV: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cX = np.vstack([aX, nX]) if len(aX) else nX.copy()
        cF = np.vstack([aF, nF]) if len(aF) else nF.copy()
        cCV = np.concatenate([aCV, nCV]) if len(aCV) else nCV.copy()

        _, uniq = np.unique(np.round(cX, 7), axis=0, return_index=True)
        cX, cF, cCV = cX[uniq], cF[uniq], cCV[uniq]

        front0 = nondominated_sort_cdp(cF, cCV)[0]
        cX, cF, cCV = cX[front0], cF[front0], cCV[front0]
        if len(cX) > max_arch:
            cd = crowding(cF, list(range(len(cX))))
            keep = np.argsort(-cd)[:max_arch]
            cX, cF, cCV = cX[keep], cF[keep], cCV[keep]
        return cX, cF, cCV

    A_X, A_F, A_CV = update_archive(np.empty((0, DIM)), np.empty((0, 3)), np.empty(0), X, F, CV)

    for gen in range(generations):
        progress = gen / max(1, generations - 1)
        w = 0.72 - 0.32 * progress
        c1, c2 = 1.6, 1.6

        # Select leaders from archive biased toward higher crowding distance
        cd = crowding(A_F, list(range(len(A_X))))
        finite_cd = np.where(np.isfinite(cd), cd, np.max(cd[np.isfinite(cd)], initial=1.0) * 2.0 + 1.0)
        probs = finite_cd / max(float(finite_cd.sum()), 1e-12)

        leader_idx = rng.choice(len(A_X), size=population, p=probs)
        leaders = A_X[leader_idx]

        r1 = rng.random(X.shape)
        r2 = rng.random(X.shape)
        V = np.clip(w * V + c1 * r1 * (P_X - X) + c2 * r2 * (leaders - X), -vmax, vmax)
        cand = X + V

        # Turbulence mutation (decays over generations)
        pm = 0.15 * (1.0 - progress) ** 1.5
        for i in range(population):
            if rng.random() < pm:
                j = int(rng.integers(0, DIM))
                cand[i, j] += rng.normal(0.0, 0.10) * (hi[j] - lo[j])

        X = np.array([repair_schedule(v, case) for v in cand])
        evals = [evaluate_stochastic_objectives(x, scenarios, ev_mode, case) for x in X]
        F = np.array([e[0] for e in evals], dtype=float)
        CV = np.array([e[1] for e in evals], dtype=float)

        # Update personal bests via CDP
        for i in range(population):
            if dominates_cdp(F[i], float(CV[i]), P_F[i], float(P_CV[i])):
                P_X[i], P_F[i], P_CV[i] = X[i], F[i], CV[i]
            elif not dominates_cdp(P_F[i], float(P_CV[i]), F[i], float(CV[i])) and rng.random() < 0.5:
                P_X[i], P_F[i], P_CV[i] = X[i], F[i], CV[i]

        A_X, A_F, A_CV = update_archive(A_X, A_F, A_CV, X, F, CV)

        if (gen + 1) % max(1, generations // 5) == 0 or gen == generations - 1:
            n_feas = int(np.sum(A_CV <= 1e-9))
            print(
                f"[MOPSO   | IEEE {case}-Bus] Seed={seed} Gen={gen + 1}/{generations} "
                f"Archive={len(A_X)} Feasible={n_feas}/{len(A_X)}",
                flush=True,
            )

    return A_X, A_F, A_CV


# =============================================================================
# 9. TOPSIS & WEIGHT SENSITIVITY
# =============================================================================

def topsis_select(
    objectives: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[int, np.ndarray]:
    F = np.asarray(objectives, dtype=float)
    if F.ndim != 2 or len(F) == 0:
        raise ValueError("TOPSIS requires a non-empty 2-D objective matrix.")

    denom = np.sqrt(np.sum(F ** 2, axis=0))
    R = F / np.where(denom > 0, denom, 1.0)

    w = np.full(F.shape[1], 1.0 / F.shape[1]) if weights is None else np.asarray(weights, dtype=float)
    if np.any(w < 0) or np.sum(w) <= 0:
        raise ValueError("TOPSIS weights must be non-negative with positive sum.")
    w = w / w.sum()

    V = R * w
    ideal_best = V.min(axis=0)
    ideal_worst = V.max(axis=0)
    d_best = np.sqrt(np.sum((V - ideal_best) ** 2, axis=1))
    d_worst = np.sqrt(np.sum((V - ideal_worst) ** 2, axis=1))
    closeness = d_worst / np.maximum(d_best + d_worst, 1e-15)
    return int(np.argmax(closeness)), closeness


def run_topsis_sensitivity(
    X_pf: np.ndarray,
    F_pf: np.ndarray,
    out_dir: Path,
    network_case: str,
) -> pd.DataFrame:
    """Evaluate TOPSIS selection robustness across 4 decision-maker weightings."""
    schemes = {
        "Equal (1/3, 1/3, 1/3)": np.array([1.0, 1.0, 1.0]) / 3.0,
        "Loss-Focused (0.6, 0.2, 0.2)": np.array([0.6, 0.2, 0.2]),
        "Voltage/VSI-Focused (0.2, 0.6, 0.2)": np.array([0.2, 0.6, 0.2]),
        "Cost-Focused (0.2, 0.2, 0.6)": np.array([0.2, 0.2, 0.6]),
    }
    rows = []
    for name, w in schemes.items():
        idx, cl = topsis_select(F_pf, weights=w)
        r = repair_schedule(X_pf[idx], network_case)
        rows.append({
            "weight_scheme": name,
            "pareto_id": idx,
            "topsis_closeness": float(cl[idx]),
            "pv_bus": int(np.rint(r[0])) + 1,
            "evcs_bus": decode_ev_bus(r[1], network_case) + 1,
            "bess_bus": int(np.rint(r[2])) + 1,
            "pv_mw": float(r[3]),
            "bess_mw": float(r[4]),
            "bess_mwh": float(r[5]),
            "mean_loss_mw": float(F_pf[idx, 0]),
            "voltage_vsi_idx": float(F_pf[idx, 1]),
            "total_npc_usd": float(F_pf[idx, 2]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "topsis_weight_sensitivity.csv", index=False)
    return df


# =============================================================================
# 10. CROSS-PLATFORM MULTIPROCESSING & MULTI-OBJECTIVE STUDY
# =============================================================================

def _configure_worker(network_case: str, pv_night_var: bool, unconstrained_ev: bool) -> None:
    global NETWORK_CASE, PV_NIGHT_VAR, UNCONSTRAINED_EV_BUS
    NETWORK_CASE = network_case
    PV_NIGHT_VAR = pv_night_var
    UNCONSTRAINED_EV_BUS = unconstrained_ev


def _mo_task(args):
    alg, seed, scenarios, population, generations, ev_mode, network_case, pv_night_var, uncon_ev = args
    _configure_worker(network_case, pv_night_var, uncon_ev)
    t0 = time.time()
    if alg == "NSGA-II":
        X, F, CV = run_nsga2(seed, scenarios, population, generations, ev_mode, network_case)
    else:
        X, F, CV = run_mopso(seed, scenarios, population, generations, ev_mode, network_case)
    return alg, seed, X, F, CV, time.time() - t0


def _meta_task(args):
    name, trial, seed, scenarios, population, generations, ev_mode, network_case, pv_night_var, uncon_ev = args
    _configure_worker(network_case, pv_night_var, uncon_ev)
    t0 = time.time()
    _, score, hist = run_single_metaheuristic(
        name, seed, scenarios, population, generations, ev_mode, network_case,
    )
    print(
        f"[Benchmark | IEEE {network_case}-Bus] trial {trial + 1:2d} "
        f"{name:<4} best={score:9.4f}  ({time.time() - t0:5.1f}s)",
        flush=True,
    )
    return name, trial, seed, score, hist


def _make_pool():
    if WORKERS <= 1:
        return None
    # Use "fork" on POSIX for speed, "spawn" on Windows for safety
    ctx_name = "fork" if os.name == "posix" else "spawn"
    return cf.ProcessPoolExecutor(
        max_workers=WORKERS,
        mp_context=mp.get_context(ctx_name),
    )


def _pmap(fn, tasks, pool):
    return [fn(t) for t in tasks] if pool is None else list(pool.map(fn, tasks))


def run_pareto_and_topsis(
    scenarios: list[tuple[int, float]],
    population: int,
    generations: int,
    ev_mode: str,
    out_dir: Path,
    pool=None,
) -> dict:
    case = NETWORK_CASE
    print("=" * 72)
    print(f"MULTI-OBJECTIVE BENCHMARK (NSGA-II vs. MOPSO) + TOPSIS | IEEE {case}-Bus")
    print(f"Seeds: {SEEDS} | EV Mode: {ev_mode} | Scenarios: {len(scenarios)}")
    print("=" * 72, flush=True)

    tasks = []
    for alg in ("NSGA-II", "MOPSO"):
        for sd in SEEDS:
            tasks.append((
                alg, sd, scenarios, population, generations, ev_mode,
                case, PV_NIGHT_VAR, UNCONSTRAINED_EV_BUS,
            ))

    results = _pmap(_mo_task, tasks, pool)

    # Global objective normalization bounds across all multi-objective runs for fair HV/SP
    all_F_global = np.vstack([r[3] for r in results])
    f_min = all_F_global.min(axis=0)
    f_max = np.where(all_F_global.max(axis=0) > f_min, all_F_global.max(axis=0), f_min + 1.0)
    ref_pt = np.array([1.1, 1.1, 1.1], dtype=float)

    indicator_rows = []
    by_alg: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {"NSGA-II": [], "MOPSO": []}

    for alg, sd, X, F, CV, elapsed in results:
        by_alg[alg].append((X, F, CV))
        f0_idx = nondominated_sort_cdp(F, CV)[0]
        F0, CV0 = F[f0_idx], CV[f0_idx]
        feas_mask = CV0 <= 1e-9
        F_feas = F0[feas_mask] if np.any(feas_mask) else F0
        F_norm = (F_feas - f_min) / (f_max - f_min)
        hv = hypervolume_3d_exact(F_norm, ref_pt) if np.any(feas_mask) else 0.0
        sp = spacing_metric(F_norm)
        indicator_rows.append({
            "algorithm": alg,
            "seed": sd,
            "front_size": len(F0),
            "feasible_front_size": int(np.sum(feas_mask)),
            "min_cv": float(np.min(CV0)),
            "hypervolume_norm": hv,
            "spacing_norm": sp,
            "runtime_s": round(elapsed, 2),
        })

    ind_df = pd.DataFrame(indicator_rows)
    ind_df.to_csv(out_dir / "mo_benchmark_indicators.csv", index=False)

    # Save merged Pareto fronts for both NSGA-II and MOPSO
    merged_fronts = {}
    for alg in ("NSGA-II", "MOPSO"):
        Xa = np.vstack([t[0] for t in by_alg[alg]])
        Fa = np.vstack([t[1] for t in by_alg[alg]])
        CVa = np.concatenate([t[2] for t in by_alg[alg]])
        _, uniq = np.unique(np.round(Xa, 7), axis=0, return_index=True)
        uniq = np.sort(uniq)
        Xa, Fa, CVa = Xa[uniq], Fa[uniq], CVa[uniq]
        pf_idx = nondominated_sort_cdp(Fa, CVa)[0]
        merged_fronts[alg] = (Xa[pf_idx], Fa[pf_idx], CVa[pf_idx])

    # Export MOPSO merged front for plotting comparison
    mX, mF, mCV = merged_fronts["MOPSO"]
    pd.DataFrame({
        "mean_loss_mw": mF[:, 0],
        "voltage_vsi_idx": mF[:, 1],
        "total_npc_usd": mF[:, 2],
        "constraint_violation": mCV,
    }).to_csv(out_dir / "mopso_pareto_front.csv", index=False)

    # Select TOPSIS compromise from NSGA-II merged Pareto front (preferring feasible points)
    X_pf, F_pf, CV_pf = merged_fronts["NSGA-II"]
    feas_only = CV_pf <= 1e-9
    if np.any(feas_only):
        X_pf, F_pf, CV_pf = X_pf[feas_only], F_pf[feas_only], CV_pf[feas_only]

    best_idx, closeness = topsis_select(F_pf)
    best_x = repair_schedule(X_pf[best_idx], case)

    # Sensitivity across 4 TOPSIS weightings
    run_topsis_sensitivity(X_pf, F_pf, out_dir, case)

    # Evaluate representative scenario 0 for detailed 24-h profile CSV
    best_obj, best_cv, best_hourly, best_econ = evaluate_scenario_24h(
        best_x, scenario_seed=scenarios[0][0], ev_mode=ev_mode, network_case=case,
    )

    records = []
    for i, (sol, obj, cv_i) in enumerate(zip(X_pf, F_pf, CV_pf)):
        r = repair_schedule(sol, case)
        records.append({
            "pareto_id": i,
            "topsis_closeness": float(closeness[i]),
            "selected_topsis": bool(i == best_idx),
            "pv_bus": int(np.rint(r[0])) + 1,
            "ev_bus": decode_ev_bus(r[1], case) + 1,
            "bess_bus": int(np.rint(r[2])) + 1,
            "pv_mw": float(r[3]),
            "bess_mw": float(r[4]),
            "bess_mwh": float(r[5]),
            "mean_loss_mw": float(obj[0]),
            "voltage_vsi_idx": float(obj[1]),
            "total_npc_usd": float(obj[2]),
            "constraint_violation": float(cv_i),
        })

    pareto_df = pd.DataFrame(records)
    pareto_df.to_csv(out_dir / "pareto_topsis_results.csv", index=False)
    best_hourly.to_csv(out_dir / "topsis_best_24h.csv", index=False)

    return {
        "best_x": best_x,
        "best_obj": best_obj,
        "best_cv": best_cv,
        "best_econ": best_econ,
        "pareto_df": pareto_df,
        "hourly_df": best_hourly,
        "mo_indicators": ind_df,
    }


# =============================================================================
# 11. FEASIBILITY-FIRST SCALAR FITNESS (FOR SINGLE-OBJECTIVE BENCHMARK)
# =============================================================================

def scalar_compromise_fitness(
    x: np.ndarray,
    scenarios: list[tuple[int, float]],
    ev_mode: str = "v2g",
    network_case: str | None = None,
) -> float:
    case = network_case or NETWORK_CASE
    spec = NETWORK_SPECS[case]
    f, cv = evaluate_stochastic_objectives(x, scenarios, ev_mode, case)
    norm_obj = (
        f[0] / spec["loss_scale_mw"]
        + f[1] / spec["vdev_scale"]
        + f[2] / spec["npc_scale_usd"]
    )
    if cv > 1e-9:
        # Strict feasibility-first hierarchy: any feasible solution beats any infeasible one
        return float(100.0 + 1000.0 * cv + norm_obj)
    return float(norm_obj)


# =============================================================================
# 12. REPAIRED METAHEURISTICS: PSO, APSO, GA (TOURNAMENT+ELITISM), GWO, WOA
# =============================================================================

def run_single_metaheuristic(
    name: str,
    seed: int,
    scenarios: list[tuple[int, float]],
    population: int = 32,
    generations: int = 40,
    ev_mode: str = "v2g",
    network_case: str | None = None,
) -> tuple[np.ndarray, float, list[float]]:
    """Run one single-objective metaheuristic with proper elitism/leader memory."""
    name = name.upper()
    if name not in {"PSO", "GA", "GWO", "WOA", "APSO"}:
        raise ValueError(f"Unknown algorithm: {name}")
    if population < 4:
        raise ValueError("Population must be at least 4.")

    case = network_case or NETWORK_CASE
    rng = np.random.default_rng(seed)
    lo, hi = get_bounds(case)
    vmax = 0.25 * (hi - lo)

    X = np.array([repair_schedule(rng.uniform(lo, hi), case) for _ in range(population)])
    fit = np.array([scalar_compromise_fitness(x, scenarios, ev_mode, case) for x in X], dtype=float)

    best_idx = int(np.argmin(fit))
    best_x = X[best_idx].copy()
    best_score = float(fit[best_idx])
    best_hist: list[float] = []

    # PSO / APSO state
    V = np.zeros_like(X)
    P = X.copy()
    PF = fit.copy()

    # Persistent GWO alpha, beta, delta leader archive
    top3 = np.argsort(fit)[:3]
    alpha_x, beta_x, delta_x = X[top3[0]].copy(), X[top3[1]].copy(), X[top3[2]].copy()
    alpha_f, beta_f, delta_f = float(fit[top3[0]]), float(fit[top3[1]]), float(fit[top3[2]])

    for t in range(generations):
        if name in ("PSO", "APSO"):
            gbest = P[int(np.argmin(PF))].copy()
            r1 = rng.random(X.shape)
            r2 = rng.random(X.shape)
            if name == "PSO":
                inertia, c1, c2 = 0.72, 1.49, 1.49
            else:
                prog = t / max(1, generations - 1)
                inertia = 0.90 - 0.50 * prog
                c1 = 2.50 - 1.50 * prog
                c2 = 0.50 + 1.50 * prog

            V = np.clip(inertia * V + c1 * r1 * (P - X) + c2 * r2 * (gbest - X), -vmax, vmax)
            new = X + V

        elif name == "GA":
            # Binary tournament selection + SBX crossover + Gaussian mutation + top-2 elitism
            n_elites = 2
            elite_idx = np.argsort(fit)[:n_elites]
            new = np.empty_like(X)
            for e_i, idx_e in enumerate(elite_idx):
                new[e_i] = X[idx_e].copy()

            def ga_tournament() -> int:
                i, j = rng.integers(0, population, 2)
                return int(i if fit[i] <= fit[j] else j)

            for i in range(n_elites, population):
                a, b = ga_tournament(), ga_tournament()
                new[i] = _sbx_and_mutation(X[a], X[b], lo, hi, rng, pc=0.9, sigma_mut=0.07)

        elif name == "GWO":
            # Standard GWO using persistent alpha, beta, delta archive
            a_coeff = 2.0 * (1.0 - t / max(1, generations))
            leaders = (alpha_x, beta_x, delta_x)
            new = np.empty_like(X)
            for i in range(population):
                proposals = []
                for leader in leaders:
                    r1 = rng.random(DIM)
                    r2 = rng.random(DIM)
                    A = 2.0 * a_coeff * r1 - a_coeff
                    C = 2.0 * r2
                    D = np.abs(C * leader - X[i])
                    proposals.append(leader - A * D)
                new[i] = (proposals[0] + proposals[1] + proposals[2]) / 3.0

        elif name == "WOA":
            # Standard WOA using persistent global best_x
            a_param = 2.0 * (1.0 - t / max(1, generations))
            new = np.empty_like(X)
            for i in range(population):
                r = rng.random()
                A_val = 2.0 * a_param * r - a_param
                C_val = 2.0 * r
                if rng.random() < 0.5:
                    if abs(A_val) < 1.0:
                        new[i] = best_x - A_val * np.abs(C_val * best_x - X[i])
                    else:
                        rand_x = X[int(rng.integers(population))]
                        new[i] = rand_x - A_val * np.abs(C_val * rand_x - X[i])
                else:
                    l_param = rng.uniform(-1.0, 1.0)
                    new[i] = (
                        np.abs(best_x - X[i]) * np.exp(l_param) * np.cos(2.0 * np.pi * l_param)
                        + best_x
                    )

        X = np.array([repair_schedule(v, case) for v in new])
        fit = np.array([scalar_compromise_fitness(x, scenarios, ev_mode, case) for x in X], dtype=float)

        if name in ("PSO", "APSO"):
            improved = fit < PF
            P[improved] = X[improved]
            PF[improved] = fit[improved]
            pi = int(np.argmin(PF))
            if float(PF[pi]) < best_score:
                best_score = float(PF[pi])
                best_x = P[pi].copy()

        elif name == "GWO":
            for i in range(population):
                fi = float(fit[i])
                if fi < alpha_f:
                    delta_f, delta_x = beta_f, beta_x.copy()
                    beta_f, beta_x = alpha_f, alpha_x.copy()
                    alpha_f, alpha_x = fi, X[i].copy()
                elif fi < beta_f:
                    delta_f, delta_x = beta_f, beta_x.copy()
                    beta_f, beta_x = fi, X[i].copy()
                elif fi < delta_f:
                    delta_f, delta_x = fi, X[i].copy()
            if alpha_f < best_score:
                best_score = alpha_f
                best_x = alpha_x.copy()

        cur_i = int(np.argmin(fit))
        if float(fit[cur_i]) < best_score:
            best_score = float(fit[cur_i])
            best_x = X[cur_i].copy()

        best_hist.append(best_score)

    return best_x, best_score, best_hist


# =============================================================================
# 13. STATISTICAL RIGOR: HOLM-BONFERRONI, IMAN-DAVENPORT, A12 & CLIFF'S DELTA
# =============================================================================

def _holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    adjusted = [np.nan] * m
    valid = [(idx, p) for idx, p in enumerate(p_values) if np.isfinite(p)]
    if not valid:
        return adjusted
    valid.sort(key=lambda pair: pair[1])
    running_max = 0.0
    for rank_i, (orig_idx, p_val) in enumerate(valid):
        adj = min(1.0, p_val * (len(valid) - rank_i))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = float(running_max)
    return adjusted


def vargha_delaney_a12(a: np.ndarray, b: np.ndarray) -> float:
    """Vargha-Delaney A12 effect size (for minimization: P(a < b) + 0.5*P(a == b))."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff < 0) + 0.5 * np.sum(diff == 0)) / (len(a) * len(b)))


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta in [-1, 1] (for minimization: +1 means a strictly lower than b)."""
    return 2.0 * vargha_delaney_a12(a, b) - 1.0


# =============================================================================
# 14. SINGLE-OBJECTIVE BENCHMARK SUITE
# =============================================================================

def run_benchmark_suite(
    trials: int,
    scenarios: list[tuple[int, float]],
    population: int,
    generations: int,
    ev_mode: str,
    out_dir: Path,
    pool=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    case = NETWORK_CASE
    names = ["PSO", "APSO", "GA", "GWO", "WOA"]
    rows = []
    histories: dict[str, list[list[float]]] = {n: [] for n in names}

    tasks = []
    for trial in range(trials):
        seed = SEEDS[trial % len(SEEDS)] + 1000 * (trial // len(SEEDS))
        for name in names:
            tasks.append((
                name, trial, seed, scenarios, population, generations, ev_mode,
                case, PV_NIGHT_VAR, UNCONSTRAINED_EV_BUS,
            ))

    for name, trial, seed, score, hist in _pmap(_meta_task, tasks, pool):
        rows.append({"algorithm": name, "trial": trial + 1, "seed": seed, "best_score": score})
        histories[name].append(hist)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "benchmark_trials.csv", index=False)

    conv_rows = []
    for trial in range(trials):
        for name in names:
            for it, score in enumerate(histories[name][trial], start=1):
                conv_rows.append({
                    "trial": trial + 1,
                    "algorithm": name,
                    "iteration": it,
                    "best_score": score,
                })
    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(out_dir / "benchmark_convergence.csv", index=False)

    stats = (
        df.groupby("algorithm")["best_score"]
        .agg(["mean", "std", "median", "min", "max"])
        .reset_index()
    )
    piv = df.pivot(index="trial", columns="algorithm", values="best_score")
    ranks = (
        piv.rank(axis=1, method="average")
        .mean(axis=0)
        .rename("mean_rank_lower_is_better")
        .reset_index()
    )
    stats = stats.merge(ranks, on="algorithm").sort_values("mean_rank_lower_is_better").reset_index(drop=True)
    stats.to_csv(out_dir / "benchmark_statistics.csv", index=False)

    # Friedman + Iman-Davenport test
    groups_map = {n: piv[n].to_numpy(dtype=float) for n in names}
    try:
        fried = friedmanchisquare(*(groups_map[n] for n in names))
        fried_stat, fried_p = float(fried.statistic), float(fried.pvalue)
        k_alg, n_tr = len(names), trials
        denom = n_tr * (k_alg - 1) - fried_stat
        if denom > 1e-12:
            iman_f = ((n_tr - 1) * fried_stat) / denom
            iman_p = float(1.0 - f_dist.cdf(iman_f, k_alg - 1, (k_alg - 1) * (n_tr - 1)))
        else:
            iman_f, iman_p = np.inf, 0.0
    except ValueError:
        fried_stat, fried_p, iman_f, iman_p = np.nan, np.nan, np.nan, np.nan

    # Dynamic best-ranked control Wilcoxon + Holm-Bonferroni + Effect sizes
    control_alg = str(stats.loc[0, "algorithm"])
    other_algs = [n for n in stats["algorithm"] if n != control_alg]

    tests = []
    raw_p = []
    for other in other_algs:
        g_ctrl, g_oth = groups_map[control_alg], groups_map[other]
        try:
            w = wilcoxon(g_ctrl, g_oth, zero_method="wilcox", alternative="two-sided")
            w_stat, w_p = float(w.statistic), float(w.pvalue)
        except ValueError:
            w_stat, w_p = np.nan, np.nan
        raw_p.append(w_p)
        tests.append({
            "control_algorithm": control_alg,
            "comparison": f"{control_alg} vs {other}",
            "wilcoxon_statistic": w_stat,
            "p_value": w_p,
            "median_diff_control_minus_other": float(np.median(g_ctrl - g_oth)),
            "vargha_delaney_A12": vargha_delaney_a12(g_ctrl, g_oth),
            "cliffs_delta": cliffs_delta(g_ctrl, g_oth),
            "friedman_chi2": fried_stat,
            "friedman_p_value": fried_p,
            "iman_davenport_F": iman_f,
            "iman_davenport_p_value": iman_p,
        })

    adj_p = _holm_bonferroni_adjust(raw_p)
    for item, p_adj in zip(tests, adj_p):
        item["holm_bonferroni_p_value"] = p_adj
        item["significant_alpha_0_05"] = bool(np.isfinite(p_adj) and p_adj < 0.05)

    tests_df = pd.DataFrame(tests)
    tests_df.to_csv(out_dir / "benchmark_statistical_tests.csv", index=False)

    # All-pairs Wilcoxon matrix with Holm-Bonferroni adjustment
    pair_rows = []
    pair_raw_p = []
    ordered_names = list(stats["algorithm"])
    for i in range(len(ordered_names)):
        for j in range(i + 1, len(ordered_names)):
            a, b = ordered_names[i], ordered_names[j]
            ga, gb = groups_map[a], groups_map[b]
            try:
                w = wilcoxon(ga, gb, zero_method="wilcox", alternative="two-sided")
                w_stat, w_p = float(w.statistic), float(w.pvalue)
            except ValueError:
                w_stat, w_p = np.nan, np.nan
            pair_raw_p.append(w_p)
            pair_rows.append({
                "alg_A": a,
                "alg_B": b,
                "wilcoxon_statistic": w_stat,
                "p_value": w_p,
                "median_diff_A_minus_B": float(np.median(ga - gb)),
                "vargha_delaney_A12": vargha_delaney_a12(ga, gb),
                "cliffs_delta": cliffs_delta(ga, gb),
            })
    for item, p_adj in zip(pair_rows, _holm_bonferroni_adjust(pair_raw_p)):
        item["holm_bonferroni_p_value"] = p_adj
        item["significant_alpha_0_05"] = bool(np.isfinite(p_adj) and p_adj < 0.05)
    pd.DataFrame(pair_rows).to_csv(out_dir / "benchmark_all_pairs_wilcoxon.csv", index=False)

    return stats, tests_df


# =============================================================================
# 15. BASELINE SWEEP, EV MODE STUDY, ABLATION STUDY & 100-DAY OOS VALIDATION
# =============================================================================

def run_baseline_sweep(out_dir: Path) -> pd.DataFrame:
    case = NETWORK_CASE
    print("=" * 72)
    print(f"BASELINE IEEE {case}-BUS LOADING SWEEP (NO DER)")
    print("=" * 72)
    rows = []
    for pct in (100, 110, 120, 130):
        net = make_network(case)
        scale_loads(net, pct / 100.0)
        run_loadflow(net)
        rows.append(result_summary(net, f"{pct}% load"))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(out_dir / "baseline_loading_sweep.csv", index=False)
    return df


def run_ev_mode_study(
    best_x: np.ndarray,
    out_dir: Path,
    seeds: tuple[int, ...] = (7, 17, 27, 37, 47),
) -> pd.DataFrame:
    """Evaluate TOPSIS design across uncoordinated, coordinated, and V2G modes."""
    case = NETWORK_CASE
    rows = []
    profiles = []
    for mode in EV_MODES:
        for sd in seeds:
            obj, cv, hourly, econ = evaluate_scenario_24h(best_x, sd, mode, case)
            rows.append({
                "ev_mode": mode,
                "seed": sd,
                "mean_loss_mw": float(hourly.active_losses_mw.mean()),
                "min_voltage_pu": float(hourly.min_voltage_pu.min()),
                "peak_ev_charge_mw": float(hourly.ev_net_mw.max()),
                "peak_v2g_export_mw": float(max(0.0, -hourly.ev_net_mw.min())),
                "ev_required_grid_mwh": econ["ev_required_grid_mwh"],
                "ev_energy_net_mwh": econ["ev_delivered_net_mwh"],
                "ev_discharged_mwh": econ["ev_discharged_mwh"],
                "ev_unmet_mwh": econ["ev_unmet_mwh"],
                "ev_target_soc_met_pct": econ["ev_target_soc_met_pct"],
                "voltage_vsi_idx": float(obj[1]),
                "constraint_violation": float(cv),
                "total_npc_usd": float(obj[2]),
            })
            profiles.append(pd.DataFrame({
                "ev_mode": mode,
                "seed": sd,
                "hour": hourly.hour,
                "ev_net_mw": hourly.ev_net_mw,
                "active_losses_mw": hourly.active_losses_mw,
                "min_voltage_pu": hourly.min_voltage_pu,
            }))
    summary = (
        pd.DataFrame(rows).drop(columns="seed")
        .groupby("ev_mode", sort=False).mean().reset_index()
    )
    summary.to_csv(out_dir / "ev_mode_comparison.csv", index=False)
    pd.concat(profiles, ignore_index=True).to_csv(out_dir / "ev_mode_hourly.csv", index=False)
    return summary


def run_ablation_study(
    best_x: np.ndarray,
    scenarios: list[tuple[int, float]],
    out_dir: Path,
) -> pd.DataFrame:
    """6-stage component ablation isolating PV, BESS, Smart Inverter, and V2G value."""
    case = NETWORK_CASE
    configs = [
        ("1. Base (No DER, No EV)", dict(enable_pv=False, enable_bess=False, enable_smart_inverter=False, enable_ev=False, ev_mode="uncoordinated")),
        ("2. Base + Uncoordinated EV", dict(enable_pv=False, enable_bess=False, enable_smart_inverter=False, enable_ev=True, ev_mode="uncoordinated")),
        ("3. PV Only (Unity PF) + EV", dict(enable_pv=True, enable_bess=False, enable_smart_inverter=False, enable_ev=True, ev_mode="uncoordinated")),
        ("4. PV + BESS (Unity PF) + EV", dict(enable_pv=True, enable_bess=True, enable_smart_inverter=False, enable_ev=True, ev_mode="uncoordinated")),
        ("5. PV + BESS + IEEE1547 VV + Coord EV", dict(enable_pv=True, enable_bess=True, enable_smart_inverter=True, enable_ev=True, ev_mode="coordinated")),
        ("6. Proposed Full (PV+BESS+VV+V2G)", dict(enable_pv=True, enable_bess=True, enable_smart_inverter=True, enable_ev=True, ev_mode="v2g")),
    ]
    rows = []
    base_loss = None
    base_npc = None
    for label, kwargs in configs:
        loss_acc = v_min_acc = vsi_acc = load_acc = cv_acc = npc_acc = der_acc = 0.0
        for sc_seed, w in scenarios:
            obj, cv, hr, econ = evaluate_scenario_24h(best_x, sc_seed, network_case=case, **kwargs)
            loss_acc += w * float(hr.active_losses_mw.mean())
            v_min_acc += w * float(hr.min_voltage_pu.min())
            vsi_acc += w * float(hr.minimum_vsi.min())
            load_acc += w * float(hr.line_max_loading_percent.max())
            cv_acc += w * cv
            npc_acc += w * econ["total_npc_usd"]
            der_acc += w * econ["der_lifecycle_cost_usd"]
        if base_loss is None:
            base_loss, base_npc = loss_acc, npc_acc
        rows.append({
            "configuration": label,
            "mean_loss_kw": loss_acc * 1000.0,
            "loss_reduction_vs_base_pct": 100.0 * (base_loss - loss_acc) / max(base_loss, 1e-12),
            "worst_min_voltage_pu": v_min_acc,
            "worst_min_vsi": vsi_acc,
            "max_line_loading_pct": load_acc,
            "mean_constraint_violation": cv_acc,
            "der_lifecycle_cost_usd": der_acc,
            "total_npc_usd": npc_acc,
            "net_lifecycle_savings_usd": base_npc - npc_acc,
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ablation_study.csv", index=False)
    return df


def validate_out_of_sample(
    best_x: np.ndarray,
    out_dir: Path,
    ev_mode: str = "v2g",
    n_days: int = 100,
) -> pd.DataFrame:
    """Out-of-sample Monte Carlo stress test on unseen stochastic days."""
    case = NETWORK_CASE
    rows = []
    for k in range(n_days):
        sd = 900_001 + 37 * k
        obj, cv, hr, econ = evaluate_scenario_24h(best_x, sd, ev_mode, case)
        rows.append({
            "day": k + 1,
            "seed": sd,
            "mean_loss_kw": float(hr.active_losses_mw.mean()) * 1000.0,
            "peak_loss_kw": float(hr.active_losses_mw.max()) * 1000.0,
            "min_voltage_pu": float(hr.min_voltage_pu.min()),
            "max_voltage_pu": float(hr.max_voltage_pu.max()),
            "min_vsi": float(hr.minimum_vsi.min()),
            "max_line_loading_pct": float(hr.line_max_loading_percent.max()),
            "voltage_feasible": bool(hr.min_voltage_pu.min() >= V_MIN - 1e-6 and hr.max_voltage_pu.max() <= V_MAX + 1e-6),
            "thermal_feasible": bool(hr.line_max_loading_percent.max() <= 100.0 + 1e-6),
            "constraint_violation": float(cv),
            "ev_unmet_mwh": econ["ev_unmet_mwh"],
            "total_npc_usd": float(obj[2]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "oos_validation_days.csv", index=False)

    loss_sorted = np.sort(df["mean_loss_kw"].to_numpy())
    cvar95_loss = float(loss_sorted[int(np.floor(0.95 * n_days)):].mean())
    summary = pd.DataFrame([{
        "n_unseen_days": n_days,
        "mean_loss_kw": float(df["mean_loss_kw"].mean()),
        "std_loss_kw": float(df["mean_loss_kw"].std()),
        "cvar95_loss_kw": cvar95_loss,
        "mean_min_voltage_pu": float(df["min_voltage_pu"].mean()),
        "worst_min_voltage_pu": float(df["min_voltage_pu"].min()),
        "p05_min_voltage_pu": float(df["min_voltage_pu"].quantile(0.05)),
        "voltage_feasibility_rate_pct": 100.0 * float(df["voltage_feasible"].mean()),
        "thermal_feasibility_rate_pct": 100.0 * float(df["thermal_feasible"].mean()),
        "mean_min_vsi": float(df["min_vsi"].mean()),
        "mean_ev_unmet_mwh": float(df["ev_unmet_mwh"].mean()),
    }])
    summary.to_csv(out_dir / "oos_validation_summary.csv", index=False)
    return summary


# =============================================================================
# 16. PEAK-HOUR BUS VOLTAGE PROFILE SNAPSHOT (FOR JOURNAL FIGURE)
# =============================================================================

def compute_peak_bus_voltages(
    best_x: np.ndarray,
    scenario_seed: int,
    ev_mode: str,
    out_dir: Path,
) -> pd.DataFrame:
    """Compare all-bus voltage profile at peak stress hour (Hour 18) before vs. after."""
    case = NETWORK_CASE
    _, _, load_prof, _ = stochastic_profiles(scenario_seed, ev_mode)
    f_peak = float(load_prof[18])

    # Base case (no DER)
    net_base = make_network(case)
    scale_loads(net_base, f_peak)
    run_loadflow(net_base)
    v_base = net_base.res_bus.vm_pu.to_numpy(dtype=float)

    # Optimized case at hour 18
    x = repair_schedule(best_x, case)
    pv_bus = int(np.rint(x[0]))
    ev_bus = decode_ev_bus(x[1], case)
    bess_bus = int(np.rint(x[2]))
    pv_mw, bess_mw = float(x[3]), float(x[4])
    pv_q_bias, bess_q_bias = float(x[6]), float(x[7])
    p_bess_18 = float(x[8 + 18])
    pv_prof, ev_prof, _, _ = stochastic_profiles(scenario_seed, ev_mode, x[32:56])
    p_pv_18 = float(pv_mw * pv_prof[18])
    ev_p_18 = float(ev_prof[18])

    net_opt = make_network(case)
    scale_loads(net_opt, f_peak)
    pv_idx = pp.create_sgen(net_opt, bus=pv_bus, p_mw=p_pv_18, q_mvar=0.0)
    if ev_p_18 >= 0:
        pp.create_load(net_opt, bus=ev_bus, p_mw=ev_p_18, q_mvar=0.05 * ev_p_18)
    else:
        pp.create_sgen(net_opt, bus=ev_bus, p_mw=-ev_p_18, q_mvar=0.0)
    if p_bess_18 >= 0:
        bess_idx = pp.create_sgen(net_opt, bus=bess_bus, p_mw=p_bess_18, q_mvar=0.0)
    else:
        bess_idx = pp.create_load(net_opt, bus=bess_bus, p_mw=-p_bess_18, q_mvar=0.0)

    run_loadflow(net_opt)
    s_pv = INVERTER_OVERSIZE_FACTOR * pv_mw
    s_bess = INVERTER_OVERSIZE_FACTOR * bess_mw
    qpv_lim = float(np.sqrt(max(0.0, s_pv ** 2 - p_pv_18 ** 2))) if (PV_NIGHT_VAR or p_pv_18 >= 0.01 * pv_mw) else 0.0
    qb_lim = float(np.sqrt(max(0.0, s_bess ** 2 - p_bess_18 ** 2)))

    q_pv = volt_var_ieee1547(float(net_opt.res_bus.at[pv_bus, "vm_pu"]), pv_q_bias) * qpv_lim
    q_bess = volt_var_ieee1547(float(net_opt.res_bus.at[bess_bus, "vm_pu"]), bess_q_bias) * qb_lim
    net_opt.sgen.at[pv_idx, "q_mvar"] = q_pv
    if p_bess_18 >= 0:
        net_opt.sgen.at[bess_idx, "q_mvar"] = q_bess
    else:
        net_opt.load.at[bess_idx, "q_mvar"] = -q_bess
    run_loadflow(net_opt)
    v_opt = net_opt.res_bus.vm_pu.to_numpy(dtype=float)

    df = pd.DataFrame({
        "bus": np.arange(1, len(v_base) + 1),
        "v_base_pu": v_base,
        "v_optimized_pu": v_opt,
    })
    df.to_csv(out_dir / "peak_bus_voltage_profile.csv", index=False)
    return df


# =============================================================================
# 17. PUBLICATION-GRADE FIGURES (300 DPI PNG + VECTOR PDF)
# =============================================================================

def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_plots(out_dir: Path) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    tag = f"IEEE {NETWORK_CASE}-bus"
    P = pd.read_csv(out_dir / "pareto_topsis_results.csv")
    PM = pd.read_csv(out_dir / "mopso_pareto_front.csv")
    H = pd.read_csv(out_dir / "topsis_best_24h.csv")
    B = pd.read_csv(out_dir / "baseline_loading_sweep.csv")
    T = pd.read_csv(out_dir / "benchmark_trials.csv")
    C = pd.read_csv(out_dir / "benchmark_convergence.csv")
    S = pd.read_csv(out_dir / "benchmark_statistics.csv")
    E = pd.read_csv(out_dir / "ev_mode_hourly.csv")
    ES = pd.read_csv(out_dir / "ev_mode_comparison.csv")
    VP = pd.read_csv(out_dir / "peak_bus_voltage_profile.csv")
    OOS = pd.read_csv(out_dir / "oos_validation_days.csv")

    sel = P[P.selected_topsis]

    # 1. Pareto front (NSGA-II vs MOPSO + TOPSIS)
    pairs = [
        ("mean_loss_mw", "voltage_vsi_idx"),
        ("mean_loss_mw", "total_npc_usd"),
        ("voltage_vsi_idx", "total_npc_usd"),
    ]
    lab = {
        "mean_loss_mw": "Mean active loss (MW)",
        "voltage_vsi_idx": "Voltage deviation + 0.01/VSI",
        "total_npc_usd": "20-yr Total Lifecycle NPC (USD)",
    }
    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.8), layout="constrained")
    for a, (x, y) in zip(ax, pairs):
        if len(PM) > 0:
            a.scatter(PM[x], PM[y], marker="^", s=45, c="#888888", alpha=0.65,
                      edgecolor="k", lw=0.5, label="MOPSO front")
        sc = a.scatter(P[x], P[y], c=P.topsis_closeness, cmap="viridis",
                       s=60, edgecolor="k", lw=0.6, label="NSGA-II front")
        a.scatter(sel[x], sel[y], marker="*", s=320, c="#d62728",
                  edgecolor="k", label="TOPSIS selection", zorder=6)
        a.set_xlabel(lab[x])
        a.set_ylabel(lab[y])
        a.grid(alpha=0.3)
    ax[0].legend(loc="best")
    fig.colorbar(sc, ax=ax, label="TOPSIS closeness")
    fig.suptitle(f"Multi-Objective Pareto Front: NSGA-II vs. MOPSO ({tag})")
    _save_fig(fig, out_dir, "pareto_front")

    # 2. 24-h QSTS profiles of TOPSIS design
    fig, ax = plt.subplots(3, 2, figsize=(13, 9.5))
    ax = ax.ravel()
    h = H.hour
    ax[0].bar(h, H.bess_p_mw, color=np.where(H.bess_p_mw >= 0, "#2ca02c", "#d62728"))
    ax[0].axhline(0, c="k", lw=0.6)
    ax[0].set_title("BESS active power (+ discharge / - charge)")
    ax[0].set_ylabel("MW")

    ax[1].plot(h, H.bess_soc_end_pu, marker="o", ms=4, c="#1f77b4")
    ax[1].axhline(SOC_MIN, ls="--", c="#d62728")
    ax[1].axhline(SOC_MAX, ls="--", c="#d62728")
    ax[1].set_title("BESS state of charge (24-h energy neutral)")
    ax[1].set_ylabel("p.u.")

    ax[2].plot(h, H.min_voltage_pu, label="Minimum", c="#1f77b4")
    ax[2].plot(h, H.max_voltage_pu, label="Maximum", c="#ff7f0e")
    ax[2].axhline(V_MIN, ls="--", c="#d62728")
    ax[2].axhline(V_MAX, ls="--", c="#d62728")
    ax[2].legend()
    ax[2].set_title("Bus-voltage envelope")
    ax[2].set_ylabel("p.u.")

    ax[3].plot(h, H.active_losses_mw * 1000.0, c="#ff7f0e", lw=1.8)
    ax[3].set_title("Active network losses")
    ax[3].set_ylabel("kW")

    ax[4].plot(h, H.pv_p_mw, label="PV active (MW)", c="#1f77b4")
    ax[4].plot(h, H.pv_q_mvar, label="PV reactive (MVAr)", ls=":", c="#ff7f0e")
    ax[4].plot(h, H.bess_q_mvar, label="BESS reactive (MVAr)", ls="-.", c="#9467bd")
    ax[4].plot(h, H.ev_net_mw, label="EV net (MW, V2G < 0)", c="#2ca02c")
    ax[4].axhline(0, c="k", lw=0.5)
    ax[4].legend(fontsize=7.5)
    ax[4].set_title("DER & EVCS active/reactive profiles")
    ax[4].set_ylabel("MW / MVAr")

    ax[5].plot(h, H.line_max_loading_percent, c="#9467bd", lw=1.8)
    ax[5].axhline(100, ls="--", c="#d62728")
    ax[5].set_title("Maximum line loading")
    ax[5].set_ylabel("%")

    for a in ax:
        a.set_xlabel("Hour")
        a.grid(alpha=0.3)
    fig.suptitle(f"TOPSIS-Selected Design: 24-h AC-QSTS Time Series ({tag})")
    fig.tight_layout()
    _save_fig(fig, out_dir, "topsis_best_24h_profiles")

    # 3. All-bus voltage profile (Peak Hour 18: Base vs Optimized)
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    ax.plot(VP.bus, VP.v_base_pu, marker="o", ms=3.5, c="#d62728", label="Base case (no DER)")
    ax.plot(VP.bus, VP.v_optimized_pu, marker="s", ms=3.5, c="#2ca02c", label="Optimized TOPSIS design")
    ax.axhline(V_MIN, ls="--", c="k", lw=1.0, label="ANSI lower limit (0.95 p.u.)")
    ax.axhline(V_MAX, ls=":", c="k", lw=0.9, label="ANSI upper limit (1.05 p.u.)")
    ax.set_xlabel("Bus Number")
    ax.set_ylabel("Voltage Magnitude (p.u.)")
    ax.set_title(f"Peak-Hour (Hour 18) Feeder Voltage Profile Comparison ({tag})")
    ax.grid(alpha=0.3)
    ax.legend()
    _save_fig(fig, out_dir, "voltage_profile_comparison")

    # 4. Baseline loading sweep
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ax[0].plot(B.case, B.min_voltage_pu, marker="o", c="#1f77b4")
    ax[0].axhline(V_MIN, ls="--", c="#d62728")
    ax[0].set_title("Minimum voltage (p.u.)")
    ax[1].plot(B.case, B.active_losses_mw * 1000.0, marker="o", c="#ff7f0e")
    ax[1].set_title("Active losses (kW)")
    ax[2].plot(B.case, B.minimum_vsi, marker="o", c="#2ca02c")
    ax[2].set_title("Minimum VSI")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"Baseline Loading Sweep, No DER ({tag})")
    fig.tight_layout()
    _save_fig(fig, out_dir, "baseline_loading_sweep")

    # 5. Convergence comparison with +/- 1 std shaded bands
    names = list(S.algorithm)
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for name in names:
        grp = C[C.algorithm == name].groupby("iteration")["best_score"]
        mean_c = grp.mean()
        std_c = grp.std().fillna(0.0)
        it = mean_c.index.to_numpy()
        m = mean_c.to_numpy()
        s = std_c.to_numpy()
        line, = ax.plot(it, m, lw=1.8, label=name)
        ax.fill_between(it, m - s, m + s, color=line.get_color(), alpha=0.12)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best normalized compromise fitness (mean ± 1 SD)")
    ax.set_title(f"Metaheuristic Convergence ({tag}, {T.trial.nunique()} trials)")
    ax.grid(alpha=0.3)
    ax.legend()
    _save_fig(fig, out_dir, "benchmark_convergence")

    # 6. Benchmark distribution boxplot
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.boxplot([T[T.algorithm == n].best_score for n in names], tick_labels=names)
    rng_j = np.random.default_rng(0)
    for i, n in enumerate(names, start=1):
        v = T[T.algorithm == n].best_score.to_numpy()
        ax.scatter(i + rng_j.uniform(-0.08, 0.08, len(v)), v, s=16, c="k", alpha=0.5, zorder=3)
    ax.set_ylabel("Best normalized fitness (lower is better)")
    ax.set_title(f"Metaheuristic Benchmark Distribution ({tag}, {T.trial.nunique()} trials)")
    ax.grid(alpha=0.3)
    _save_fig(fig, out_dir, "benchmark_boxplot")

    # 7. EV charging-mode comparison
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.4))
    mean_ev = E.groupby(["ev_mode", "hour"]).ev_net_mw.mean().unstack(0)[list(EV_MODES)]
    mean_ev.plot(ax=ax[0])
    ax[0].axhline(0, c="k", lw=0.6)
    ax[0].set_title("Mean EVCS net power (V2G < 0)")
    ax[0].set_ylabel("MW")
    ax[0].set_xlabel("Hour")

    mean_loss = E.groupby(["ev_mode", "hour"]).active_losses_mw.mean().unstack(0)[list(EV_MODES)]
    (mean_loss * 1000.0).plot(ax=ax[1])
    ax[1].set_title("Mean active network loss")
    ax[1].set_ylabel("kW")
    ax[1].set_xlabel("Hour")

    ax[2].bar(ES.ev_mode, ES.min_voltage_pu, color=["#d62728", "#1f77b4", "#2ca02c"][: len(ES)])
    ax[2].axhline(V_MIN, ls="--", c="k")
    lo_y = min(float(ES.min_voltage_pu.min()), V_MIN) - 0.01
    ax[2].set_ylim(lo_y, 1.0)
    ax[2].set_title("Worst-hour minimum voltage")
    ax[2].set_ylabel("p.u.")
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle(f"EV Charging Mode Comparison on TOPSIS Design ({tag})")
    fig.tight_layout()
    _save_fig(fig, out_dir, "ev_mode_comparison")

    # 8. Out-of-sample 100-day Monte Carlo validation distributions
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax[0].hist(OOS["min_voltage_pu"], bins=18, color="#1f77b4", alpha=0.8, edgecolor="k")
    ax[0].axvline(V_MIN, ls="--", c="#d62728", lw=1.4, label="0.95 p.u. limit")
    ax[0].set_xlabel("Daily minimum bus voltage (p.u.)")
    ax[0].set_ylabel("Days")
    ax[0].set_title(f"Out-of-sample minimum voltage ({len(OOS)} unseen days)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].hist(OOS["mean_loss_kw"], bins=18, color="#ff7f0e", alpha=0.8, edgecolor="k")
    ax[1].axvline(OOS["mean_loss_kw"].mean(), ls="--", c="k", lw=1.2, label="Mean")
    ax[1].set_xlabel("Daily mean active loss (kW)")
    ax[1].set_ylabel("Days")
    ax[1].set_title(f"Out-of-sample daily mean losses ({len(OOS)} unseen days)")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    fig.suptitle(f"Out-of-Sample Stochastic Validation ({tag})")
    fig.tight_layout()
    _save_fig(fig, out_dir, "oos_validation_distribution")


# =============================================================================
# 18. FULL STUDY ORCHESTRATOR FOR ONE NETWORK
# =============================================================================

def run_network_study(
    out_dir: Path,
    trials: int,
    pop: int,
    gen: int,
    n_scenarios: int,
    oos_days: int,
    ev_mode: str,
) -> None:
    t_start = time.time()
    case = NETWORK_CASE
    spec = NETWORK_SPECS[case]

    print("=" * 72)
    print(f"Q1 STOCHASTIC MULTI-OBJECTIVE STUDY - IEEE {case}-Bus")
    print(f"MO Seeds: {SEEDS} | SO Trials: {trials} | Pop: {pop} | Gen: {gen}")
    print(f"Reduced Scenarios: {n_scenarios} | OOS Days: {oos_days} | EV Mode: {ev_mode}")
    print(f"PV Night-VAR: {PV_NIGHT_VAR} | Unconstrained EV Bus: {UNCONSTRAINED_EV_BUS} | Workers: {WORKERS}")
    print("=" * 72, flush=True)

    # Step 0: k-means scenario reduction
    scenarios = generate_reduced_scenarios(master_seed=SEEDS[0], n_clusters=n_scenarios, n_pool=400)
    pd.DataFrame(scenarios, columns=["scenario_seed", "probability_weight"]).to_csv(
        out_dir / "reduced_scenarios.csv", index=False,
    )

    # Step 1: Baseline sweep
    run_baseline_sweep(out_dir)

    pool = _make_pool()
    try:
        # Step 2: NSGA-II vs MOPSO + TOPSIS + Weight Sensitivity
        pareto_results = run_pareto_and_topsis(
            scenarios=scenarios,
            population=pop,
            generations=gen,
            ev_mode=ev_mode,
            out_dir=out_dir,
            pool=pool,
        )

        best_solution = repair_schedule(pareto_results["best_x"], case)
        pd.DataFrame({
            "decision_variable": [f"x{i}" for i in range(DIM)],
            "meaning": (
                ["PV bus (0-based)", "EVCS bus gene", "BESS bus (0-based)",
                 "PV MW", "BESS MW", "BESS MWh",
                 "PV Volt-VAR bias", "BESS Volt-VAR bias"]
                + [f"BESS P hour {h} (MW, +discharge)" for h in range(24)]
                + [f"V2G dispatch auth hour {h} (0..1)" for h in range(24)]
            ),
            "value": best_solution,
        }).to_csv(out_dir / "best_solution.csv", index=False)

        # Step 3: Single-objective metaheuristic benchmark (PSO, APSO, GA, GWO, WOA)
        stats, tests = run_benchmark_suite(
            trials=trials,
            scenarios=scenarios,
            population=pop,
            generations=gen,
            ev_mode=ev_mode,
            out_dir=out_dir,
            pool=pool,
        )
    finally:
        if pool is not None:
            pool.shutdown()

    print("\nMULTI-OBJECTIVE INDICATORS (NSGA-II vs. MOPSO)")
    print(pareto_results["mo_indicators"].groupby("algorithm")[
        ["feasible_front_size", "hypervolume_norm", "spacing_norm"]
    ].agg(["mean", "std"]).to_string())

    print("\nSINGLE-OBJECTIVE BENCHMARK STATISTICS")
    print(stats.to_string(index=False))

    print("\nSTATISTICAL TEST RESULTS (DYNAMIC BEST CONTROL)")
    print(tests.to_string(index=False))

    # Step 4: EV-mode comparison, 6-stage ablation, peak voltage profile & OOS validation
    ev_summary = run_ev_mode_study(best_solution, out_dir)
    print("\nEV CHARGING-MODE STUDY (ENERGY-BALANCED)")
    print(ev_summary.to_string(index=False))

    ablation_df = run_ablation_study(best_solution, scenarios, out_dir)
    print("\n6-STAGE ABLATION STUDY")
    print(ablation_df.to_string(index=False))

    compute_peak_bus_voltages(best_solution, scenarios[0][0], ev_mode, out_dir)

    oos_summary = validate_out_of_sample(best_solution, out_dir, ev_mode=ev_mode, n_days=oos_days)
    print("\nOUT-OF-SAMPLE MONTE CARLO VALIDATION")
    print(oos_summary.to_string(index=False))

    # Step 5: Publication-quality figures (300 DPI PNG + vector PDF)
    make_plots(out_dir)

    elapsed = time.time() - t_start
    with open(out_dir / "experiment_config.json", "w") as fh:
        json.dump({
            "network": f"IEEE {case}-bus",
            "decision_variables": DIM,
            "mo_algorithms": ["NSGA-II", "MOPSO"],
            "so_algorithms": ["PSO", "APSO", "GA", "GWO", "WOA"],
            "mo_seeds": SEEDS,
            "benchmark_trials_per_algorithm": trials,
            "population": pop,
            "generations": gen,
            "reduced_scenarios": n_scenarios,
            "oos_validation_days": oos_days,
            "active_ev_mode": ev_mode,
            "pv_max_mw": spec["pv_max_mw"],
            "bess_max_mw": spec["bess_max_mw"],
            "bess_max_mwh": spec["bess_max_mwh"],
            "inverter_oversize_factor": INVERTER_OVERSIZE_FACTOR,
            "pv_night_var_enabled": PV_NIGHT_VAR,
            "unconstrained_ev_bus": UNCONSTRAINED_EV_BUS,
            "bess_degradation_cost_usd_per_mwh": BESS_DEGRADATION_COST_PER_MWH,
            "ampacity_margin": AMPACITY_MARGIN,
            "thermal_rating_derating_factor": THERMAL_RATING_FACTOR,
            "workers": WORKERS,
            "runtime_minutes": round(elapsed / 60.0, 2),
        }, fh, indent=2)

    print(f"\nCOMPLETED IEEE {case}-bus study in {elapsed / 60.0:.2f} min -> {out_dir}", flush=True)


# =============================================================================
# 19. CLI ENTRYPOINT
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Q1 Stochastic Multi-Objective DER/EVCS/BESS Optimization",
    )
    parser.add_argument("--quick", action="store_true",
                        help="Fast smoke test (trials=3, pop=10, gen=6, scenarios=2, oos=10).")
    parser.add_argument("--network", choices=["33", "69", "both"], default="both",
                        help="IEEE distribution feeder selection.")
    parser.add_argument("--trials", type=int, default=BENCHMARK_TRIALS,
                        help="Independent single-objective benchmark trials per algorithm.")
    parser.add_argument("--pop", type=int, default=32,
                        help="Population / swarm size.")
    parser.add_argument("--gen", type=int, default=40,
                        help="Number of generations / iterations.")
    parser.add_argument("--scenarios", type=int, default=5,
                        help="Number of k-means reduced stochastic scenarios.")
    parser.add_argument("--oos-days", type=int, default=100,
                        help="Number of unseen Monte Carlo days for out-of-sample validation.")
    parser.add_argument("--ev-mode", choices=list(EV_MODES), default="v2g",
                        help="EV mode co-optimized inside NSGA-II / MOPSO / benchmarks.")
    parser.add_argument("--pv-night-var", action="store_true",
                        help="Enable PV-STATCOM Q-at-night support (with 1.5%% standby loss).")
    parser.add_argument("--unconstrained-ev-bus", action="store_true",
                        help="Allow EVCS siting on any non-slack bus (default: corridor buses).")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="Parallel worker processes.")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory.")
    return parser.parse_args()


def main() -> None:
    global NETWORK_CASE, WORKERS, PV_NIGHT_VAR, UNCONSTRAINED_EV_BUS, ACTIVE_EV_MODE

    args = parse_args()
    WORKERS = max(1, args.workers)
    PV_NIGHT_VAR = bool(args.pv_night_var)
    UNCONSTRAINED_EV_BUS = bool(args.unconstrained_ev_bus)
    ACTIVE_EV_MODE = args.ev_mode

    if args.quick:
        trials, pop, gen, n_scenarios, oos_days = 3, 10, 6, 2, 10
    else:
        trials, pop, gen, n_scenarios, oos_days = (
            args.trials, args.pop, args.gen, args.scenarios, args.oos_days,
        )

    if trials < 1 or pop < 4 or gen < 1 or n_scenarios < 1 or oos_days < 1:
        raise ValueError("All run parameters (trials, pop>=4, gen, scenarios, oos_days) must be positive.")

    base_dir = get_out_dir(args.out_dir)
    cases = ["33", "69"] if args.network == "both" else [args.network]

    for case in cases:
        NETWORK_CASE = case
        out_dir = get_out_dir(base_dir / f"ieee{case}_bus") if len(cases) > 1 else base_dir
        run_network_study(out_dir, trials, pop, gen, n_scenarios, oos_days, args.ev_mode)


if __name__ == "__main__":
    main()
