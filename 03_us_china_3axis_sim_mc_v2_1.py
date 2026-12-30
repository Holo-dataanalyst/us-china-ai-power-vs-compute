import json
import math
import time
import numpy as np

# ==============================================================================
# 2025-2032 US-CHINA 3-AXIS SD SOLVER v2.1 (POST-GPT-AUDIT FINAL)
# 1-to-1 exact mirror of 02_US_CHINA_3AXIS_SFD_V2_1.mdl (Explicit Euler, dt=0.0625)
# Resolves ALL 5 P0s + 3 P1s from VIDEO-SD-011 (bot:主力-GPT audit):
#   - P0-1: Unbraked D vs physical Q independent first-hit timestamps (no 0.72/0.75 gap)
#   - P0-2: Unified end-user revenue basis ($18B/GW-yr end-user x eta_infra=0.45, no rental double-cut)
#   - P0-3: Split GPU dep ($5.0B scaled by 4.5/life) + fixed infra ($2.9B); unified US/CN power bill formula
#   - P0-4: Symmetric US/CN utilization rates (US 0.65 vs CN 0.368->0.68)
#   - P0-5: Strict Common Random Numbers (CRN) paired 4-switch ablation across identical 10,000 samples
#   - P1-1/2/3: Smooth sigmoid tau transition at 2026.25; terminal MIN(5.0) BTM cap; 2026 ~$135-165B alignment
# ==============================================================================

BASE_PARAMS = {
    "us_power_init_gw": 18.0,
    "us_btm_init_gw": 2.0,
    "us_grid_net_cap_gw": 33.0,
    "us_grid_delay_yr": 3.0,
    "us_btm_max_add_gw_yr": 4.0,
    "us_pue_init": 1.25,
    "us_elec_price_mwh": 115.0,
    "us_btm_elec_prem_mwh": 38.0,
    "us_rubin_1gw_mult": 2.0,
    "us_mfu": 0.24,
    "us_util_rate": 0.65,

    "cn_power_init_gw": 8.5,
    "cn_grid_delay_yr": 1.1,
    "cn_pue": 1.19,
    "cn_elec_price_rmb": 0.39,
    "fx_rmb_per_usd": 7.2,
    "cn_wafer_yield_2026": 0.30,
    "cn_wafer_yield_2031": 0.62,
    "cn_hbm_yield_2026": 0.30,
    "cn_hbm_yield_2031": 0.58,
    "cn_hbm_2027_cap_m": 0.80,
    "cn_hbm_2032_mult": 1.75,
    "cn_mfu": 0.28,
    "cn_fp8_eff_gap_2027": 4.2,
    "cn_util_rate_2025": 0.368,
    "cn_rho_2025": 0.25,
    "cn_rho_inf": 0.48,
    "cn_unit_rev_discount": 0.60,

    "algo_annual_gain": 1.45,
    "cn_algo_edge_cap": 1.45,
    "jevons_rebound": 0.206,

    "paid_fast_init_gw": 3.0,
    "paid_deep_init_gw": 0.3,
    "tau_fast_yr": 1.65,
    "tau_deep_yr": 6.0,
    "ceiling_fast_2026_b": 200.0,
    "ceiling_fast_2032_b": 450.0,
    "ceiling_deep_2026_b": 12.0,
    "ceiling_deep_2032_b": 70.0,

    "base_enduser_rev_per_gw_b": 18.0,
    "price_floor_enduser_gw_b": 2.0,
    "net_gw_deflation_rate": 0.11,
    "idle_price_elast": 0.45,
    "alpha_circ_2026": 0.15,

    "eta_infra": 0.45,
    "gpu_econ_life_yr": 4.5,
    "gpu_dep_base_per_gw_b": 5.0,
    "infra_fixed_opex_per_gw_b": 2.9,
    "power_load_factor": 0.65,

    "singularity_phi_thresh": 1.00,
    "bubble_phi_trigger": 0.62,
    "us_capex_sensitivity": 1.85,
    "cn_policy_cushion": 0.45,
    "credit_tightening": 0.0,

    "sw_deflation": 1.0,
    "sw_circ_strip": 1.0,
    "sw_dual_speed_cap": 1.0,
}


def simulate_vectorized(param_arrays, dt=0.0625, t0=2025.0, t1=2032.0, return_history=False):
    p = {k: np.asarray(v, dtype=np.float64) for k, v in param_arrays.items()}
    N = np.broadcast(*p.values()).shape
    N = 1 if N == () else N[0]
    def arr(k):
        return np.broadcast_to(p[k], (N,)).copy()

    n_steps = int(round((t1 - t0) / dt)) + 1
    times = np.linspace(t0, t1, n_steps)

    us_grid_gw = arr("us_power_init_gw") - arr("us_btm_init_gw")
    us_grid_added_cum = np.zeros(N, dtype=np.float64)
    us_btm_gw = arr("us_btm_init_gw")
    cn_power_gw = arr("cn_power_init_gw")
    cn_chips_m = np.full(N, 1.20, dtype=np.float64)
    paid_fast_gw = arr("paid_fast_init_gw")
    paid_deep_gw = arr("paid_deep_init_gw")
    us_capex_th = np.ones(N, dtype=np.float64)
    cn_capex_th = np.ones(N, dtype=np.float64)

    us_grid_net_cap = arr("us_grid_net_cap_gw")
    us_grid_delay = arr("us_grid_delay_yr")
    us_btm_max_add = np.minimum(5.0, arr("us_btm_max_add_gw_yr"))
    us_pue_init = arr("us_pue_init")
    us_elec_mwh = arr("us_elec_price_mwh")
    us_btm_prem = arr("us_btm_elec_prem_mwh")
    us_rubin_mult = arr("us_rubin_1gw_mult")
    us_mfu = arr("us_mfu")
    us_util = arr("us_util_rate")

    cn_grid_delay = arr("cn_grid_delay_yr")
    cn_pue = arr("cn_pue")
    cn_elec_rmb = arr("cn_elec_price_rmb")
    fx_rmb = arr("fx_rmb_per_usd")
    cn_wy26 = arr("cn_wafer_yield_2026")
    cn_wy31 = arr("cn_wafer_yield_2031")
    cn_hy26 = arr("cn_hbm_yield_2026")
    cn_hy31 = arr("cn_hbm_yield_2031")
    cn_hbm27 = arr("cn_hbm_2027_cap_m")
    cn_hbm32_mult = arr("cn_hbm_2032_mult")
    cn_mfu = arr("cn_mfu")
    cn_fp8_gap27 = arr("cn_fp8_eff_gap_2027")
    cn_util25 = arr("cn_util_rate_2025")
    cn_rho25 = arr("cn_rho_2025")
    cn_rho_inf = arr("cn_rho_inf")
    cn_disc = arr("cn_unit_rev_discount")

    algo_gain = arr("algo_annual_gain")
    cn_algo_cap = arr("cn_algo_edge_cap")
    jevons_reb = arr("jevons_rebound")

    tau_fast = arr("tau_fast_yr")
    tau_deep = arr("tau_deep_yr")
    ceil_fast26 = arr("ceiling_fast_2026_b")
    ceil_fast32 = arr("ceiling_fast_2032_b")
    ceil_deep26 = arr("ceiling_deep_2026_b")
    ceil_deep32 = arr("ceiling_deep_2032_b")

    base_rev_gw = arr("base_enduser_rev_per_gw_b")
    price_floor_gw = arr("price_floor_enduser_gw_b")
    net_defl = arr("net_gw_deflation_rate")
    idle_elast = arr("idle_price_elast")
    alpha_circ26 = arr("alpha_circ_2026")

    eta_infra = arr("eta_infra")
    gpu_life = arr("gpu_econ_life_yr")
    gpu_dep_base = arr("gpu_dep_base_per_gw_b")
    infra_fixed = arr("infra_fixed_opex_per_gw_b")
    load_fac = arr("power_load_factor")

    sing_thresh = arr("singularity_phi_thresh")
    bub_trig = arr("bubble_phi_trigger")
    us_sens = arr("us_capex_sensitivity")
    cn_cush = arr("cn_policy_cushion")
    ct = arr("credit_tightening")

    sw_defl = arr("sw_deflation")
    sw_circ = arr("sw_circ_strip")
    sw_dual = arr("sw_dual_speed_cap")

    t_cap_wall = np.full(N, np.nan, dtype=np.float64)
    t_grid_wall = np.full(N, np.nan, dtype=np.float64)
    sing_yr = np.full(N, np.nan, dtype=np.float64)
    sing_pts = np.zeros(N, dtype=np.int32)
    min_phi_27_29 = np.full(N, 99.0, dtype=np.float64)

    idx_2026 = int(np.argmin(np.abs(times - 2026.0)))
    idx_2027 = int(np.argmin(np.abs(times - 2027.0)))
    idx_20275 = int(np.argmin(np.abs(times - 2027.5)))
    idx_2028 = int(np.argmin(np.abs(times - 2028.0)))
    idx_2030 = int(np.argmin(np.abs(times - 2030.0)))

    snap = {}
    if return_history:
        hist_keys = [
            "t", "us_total_gw", "us_eff_it_gw", "cn_power_gw", "cn_eff_it_gw",
            "us_eff_compute", "cn_eff_compute", "ratio_us_cn", "psi_cost_ratio",
            "paid_fast_gw", "paid_deep_gw", "idle_frac", "price_idx", "r_ext_b",
            "total_bill_b", "phi", "us_capex_th", "cn_capex_th", "cn_hbm_supply_m"
        ]
        hist = {k: np.zeros((n_steps, N), dtype=np.float64) for k in hist_keys}

    for i, t in enumerate(times):
        dt_from_t0 = t - t0
        dt_post_26 = max(0.0, t - 2026.0)

        us_total_gw = us_grid_gw + us_btm_gw
        us_pue_t = np.maximum(1.14, us_pue_init - 0.015 * dt_from_t0)
        us_eff_it_gw = us_total_gw / us_pue_t

        fp8_shift = 1.0 / (1.0 + math.exp(-3.5 * (t - 2027.2)))
        rubin_cagr = np.log(np.maximum(1.2, us_rubin_mult)) / 2.0
        us_flops_w = np.exp(rubin_cagr * dt_from_t0) * (1.0 + 0.35 * fp8_shift)

        algo_shared = algo_gain ** dt_from_t0
        us_eff_compute = us_eff_it_gw * us_flops_w * us_mfu * us_util * algo_shared

        yield_prog = 1.0 / (1.0 + math.exp(-1.25 * (t - 2028.8)))
        cn_wy_t = cn_wy26 + (cn_wy31 - cn_wy26) * yield_prog
        cn_hy_t = cn_hy26 + (cn_hy31 - cn_hy26) * yield_prog

        hbm_ramp_2027 = 1.0 / (1.0 + math.exp(-1.1 * (2027.0 - 2028.5)))
        hbm_ramp_t = 1.0 / (1.0 + math.exp(-1.1 * (t - 2028.5)))
        hy_2027_prog = 1.0 / (1.0 + math.exp(-1.25 * (2027.0 - 2028.8)))
        cn_hy_2027 = cn_hy26 + (cn_hy31 - cn_hy26) * hy_2027_prog
        hbm_scale_t = 1.0 + (cn_hbm32_mult - 1.0) * np.maximum(0.0, (hbm_ramp_t - hbm_ramp_2027) / (1.0 - hbm_ramp_2027))
        if t < 2027.0:
            cn_hbm_supply_m = cn_hbm27 * (0.72 + 0.28 * (dt_from_t0 / 2.0))
        else:
            cn_hbm_supply_m = cn_hbm27 * hbm_scale_t * (cn_hy_t / np.maximum(0.15, cn_hy_2027))

        cn_wafer_supply_m = 0.95 * (1.0 + 0.22 * dt_from_t0) * (cn_wy_t / np.maximum(0.15, cn_wy26))
        cn_chip_inflow = np.minimum(cn_wafer_supply_m, cn_hbm_supply_m) * np.minimum(1.15, cn_capex_th)
        cn_chip_retire = cn_chips_m / (gpu_life + 0.5)

        cn_eff_it_gw = np.minimum(cn_power_gw / cn_pue, cn_chips_m * 1.35)
        cn_gap_t = 2.22 + (cn_fp8_gap27 - 2.22) * fp8_shift
        if t > 2029.0:
            cn_gap_t = np.maximum(1.8, cn_gap_t * (1.0 - 0.08 * (t - 2029.0) * (cn_hy_t / 0.60)))
        cn_flops_w = us_flops_w / cn_gap_t

        cn_util_t = np.minimum(0.68, cn_util25 + 0.045 * dt_from_t0)
        cn_algo_mult = 1.0 + (cn_algo_cap - 1.0) * math.exp(-0.35 * dt_post_26)
        cn_eff_compute = cn_eff_it_gw * cn_flops_w * cn_mfu * cn_util_t * algo_shared * cn_algo_mult
        ratio_us_cn = us_eff_compute / np.maximum(1e-6, cn_eff_compute)

        cn_elec_usd_mwh = (cn_elec_rmb / fx_rmb) * 1000.0
        btm_share = us_btm_gw / np.maximum(1.0, us_total_gw)
        us_elec_t = us_elec_mwh + us_btm_prem * btm_share
        psi = (cn_elec_usd_mwh / us_elec_t) * (cn_pue / us_pue_t) * (us_flops_w / cn_flops_w)

        cn_rho_t = cn_rho25 + (cn_rho_inf - cn_rho25) / (1.0 + math.exp(-0.8 * (t - 2029.0)))
        global_eff_supply_gw = us_eff_it_gw + cn_eff_it_gw * cn_rho_t * cn_disc

        total_paid_gw = paid_fast_gw + paid_deep_gw
        idle_frac = np.clip(1.0 - total_paid_gw / np.maximum(1.0, global_eff_supply_gw), 0.0, 0.90)

        floor_idx = price_floor_gw / np.maximum(1.0, base_rev_gw)
        excess_idle = np.maximum(0.0, idle_frac - 0.15)
        raw_price_idx = np.exp(-net_defl * dt_post_26) * np.exp(-idle_elast * excess_idle)
        price_idx = np.where(sw_defl > 0.5, np.maximum(floor_idx, raw_price_idx), 1.0)
        unit_rev_per_gw = base_rev_gw * price_idx

        fast_prog = 1.0 / (1.0 + math.exp(-1.15 * (t - 2027.2)))
        fast_prog_26 = 1.0 / (1.0 + math.exp(-1.15 * (2026.0 - 2027.2)))
        if t < 2026.0:
            ceil_fast_b_t = 65.0 + (ceil_fast26 - 65.0) * dt_from_t0
        else:
            ceil_fast_b_t = ceil_fast26 + (ceil_fast32 - ceil_fast26) * ((fast_prog - fast_prog_26) / (1.0 - fast_prog_26))

        deep_prog = 1.0 / (1.0 + math.exp(-0.95 * (t - 2029.8)))
        deep_prog_26 = 1.0 / (1.0 + math.exp(-0.95 * (2026.0 - 2029.8)))
        if t < 2026.0:
            ceil_deep_b_t = 5.0 + (ceil_deep26 - 5.0) * dt_from_t0
        else:
            ceil_deep_b_t = ceil_deep26 + (ceil_deep32 - ceil_deep26) * ((deep_prog - deep_prog_26) / (1.0 - deep_prog_26))

        fast_demand_gw = ceil_fast_b_t / np.maximum(price_floor_gw, unit_rev_per_gw)
        deep_demand_gw = ceil_deep_b_t / np.maximum(price_floor_gw, unit_rev_per_gw)

        target_fast_gw = np.where(
            sw_dual > 0.5,
            np.minimum(fast_demand_gw, 0.88 * global_eff_supply_gw),
            0.80 * global_eff_supply_gw
        )
        rem_supply_for_deep = np.maximum(0.0, global_eff_supply_gw - paid_fast_gw)
        target_deep_gw = np.where(
            sw_dual > 0.5,
            np.minimum(deep_demand_gw, rem_supply_for_deep),
            0.12 * global_eff_supply_gw
        )

        tau_ramp = 1.0 / (1.0 + math.exp(-12.0 * (t - 2026.25)))
        post_tau_fast = np.where(sw_dual > 0.5, tau_fast, 0.75)
        eff_tau_fast = 0.40 + (post_tau_fast - 0.40) * tau_ramp
        eff_tau_deep = np.where(sw_dual > 0.5, tau_deep, 1.50)

        d_paid_fast = (target_fast_gw - paid_fast_gw) / eff_tau_fast
        d_paid_deep = (target_deep_gw - paid_deep_gw) / eff_tau_deep

        alpha_t = np.where(
            sw_circ > 0.5,
            0.10 + (alpha_circ26 - 0.10) * min(1.0, dt_from_t0),
            0.0
        )
        r_ext_b = total_paid_gw * unit_rev_per_gw * (1.0 - alpha_t)

        global_billable_it_gw = us_eff_it_gw + cn_eff_it_gw
        annual_non_power_b = global_billable_it_gw * (gpu_dep_base * (4.5 / gpu_life) + infra_fixed)
        us_power_bill_b = us_total_gw * 0.00876 * us_elec_t * load_fac
        cn_power_bill_b = (cn_eff_it_gw * cn_pue) * 0.00876 * cn_elec_usd_mwh * load_fac
        total_bill_b = np.maximum(1.0, annual_non_power_b + us_power_bill_b + cn_power_bill_b)

        phi = (r_ext_b * eta_infra) / total_bill_b

        sing_pts = np.where(phi >= sing_thresh, sing_pts + 1, 0)
        newly_sing = np.isnan(sing_yr) & (sing_pts >= 9)
        sing_yr = np.where(newly_sing, t, sing_yr)

        commit_ramp = 1.0 / (1.0 + math.exp(-3.8 * (t - 2026.5)))
        phi_gap = (bub_trig + 0.12 * ct) - phi

        us_brake_val = np.maximum(0.20, 1.0 - us_sens * np.maximum(0.0, phi_gap) * (1.0 + 0.55 * ct))
        cn_brake_val = np.maximum(0.55, 1.0 - (1.0 - cn_cush) * np.maximum(0.0, phi_gap) * 1.1)

        us_sing_val = np.where(phi >= sing_thresh, 1.28, 1.0)
        cn_sing_val = np.where(phi >= sing_thresh, 1.15, 1.0)

        raw_target_us = np.where(phi_gap > 0.0, us_brake_val, us_sing_val)
        raw_target_cn = np.where(phi_gap > 0.0, cn_brake_val, cn_sing_val)

        target_us_th = 1.0 + commit_ramp * (raw_target_us - 1.0)
        target_cn_th = 1.0 + commit_ramp * (raw_target_cn - 1.0)

        d_us_th = (target_us_th - us_capex_th) / 0.60
        d_cn_th = (target_cn_th - cn_capex_th) / 0.90

        jevons_mult = 1.0 + jevons_reb * (1.0 - math.exp(-0.5 * dt_from_t0))
        us_desired_add = 0.38 * us_total_gw * us_capex_th * jevons_mult
        grid_rem = np.maximum(0.0, us_grid_net_cap - us_grid_added_cum)
        us_grid_inflow = np.minimum(0.70 * us_desired_add, grid_rem / us_grid_delay)

        us_btm_cap_t = us_btm_max_add * (0.45 + 0.55 * min(1.0, dt_from_t0 / 3.0))
        us_btm_inflow = np.minimum(5.0, np.minimum(np.maximum(0.0, us_desired_add - us_grid_inflow), us_btm_cap_t * us_capex_th))

        cn_power_inflow = (0.28 * cn_power_gw * cn_capex_th * jevons_mult) / np.maximum(0.5, cn_grid_delay)

        d_unbraked = 0.38 * us_total_gw * jevons_mult
        q_grid_unbraked = np.minimum(0.70 * d_unbraked, grid_rem / us_grid_delay)
        q_btm_unbraked = np.minimum(5.0, np.minimum(np.maximum(0.0, d_unbraked - q_grid_unbraked), us_btm_cap_t))
        q_phys_total = q_grid_unbraked + q_btm_unbraked

        hit_grid_now = (q_phys_total / np.maximum(1e-6, d_unbraked)) < 0.55
        hit_cap_now = us_capex_th < 0.72

        t_grid_wall = np.where(np.isnan(t_grid_wall) & hit_grid_now, t, t_grid_wall)
        t_cap_wall = np.where(np.isnan(t_cap_wall) & hit_cap_now, t, t_cap_wall)

        if 2026.5 <= t <= 2029.5:
            min_phi_27_29 = np.minimum(min_phi_27_29, phi)

        if return_history:
            hist["t"][i] = t
            hist["us_total_gw"][i] = us_total_gw
            hist["us_eff_it_gw"][i] = us_eff_it_gw
            hist["cn_power_gw"][i] = cn_power_gw
            hist["cn_eff_it_gw"][i] = cn_eff_it_gw
            hist["us_eff_compute"][i] = us_eff_compute
            hist["cn_eff_compute"][i] = cn_eff_compute
            hist["ratio_us_cn"][i] = ratio_us_cn
            hist["psi_cost_ratio"][i] = psi
            hist["paid_fast_gw"][i] = paid_fast_gw
            hist["paid_deep_gw"][i] = paid_deep_gw
            hist["idle_frac"][i] = idle_frac
            hist["price_idx"][i] = price_idx
            hist["r_ext_b"][i] = r_ext_b
            hist["total_bill_b"][i] = total_bill_b
            hist["phi"][i] = phi
            hist["us_capex_th"][i] = us_capex_th
            hist["cn_capex_th"][i] = cn_capex_th
            hist["cn_hbm_supply_m"][i] = cn_hbm_supply_m

        if i == idx_2026:
            snap["r_ext_2026"] = r_ext_b.copy()
            snap["phi_2026"] = phi.copy()
        if i == idx_2027:
            snap["cn_hbm_2027_m"] = cn_hbm_supply_m.copy()
        if i == idx_20275:
            snap["phi_20275"] = phi.copy()
            snap["r_ext_20275"] = r_ext_b.copy()
            snap["price_idx_20275"] = price_idx.copy()
        if i == idx_2028:
            snap["psi_2028"] = psi.copy()
            snap["ratio_2028"] = ratio_us_cn.copy()
            snap["r_ext_2028"] = r_ext_b.copy()
            snap["us_th_2028"] = us_capex_th.copy()
        if i == idx_2030:
            snap["phi_2030"] = phi.copy()
        if i == n_steps - 1:
            snap["phi_2032"] = phi.copy()
            snap["ratio_2032"] = ratio_us_cn.copy()
            snap["psi_2032"] = psi.copy()
            snap["us_gw_2032"] = us_total_gw.copy()
            snap["cn_power_gw_2032"] = cn_power_gw.copy()
            snap["cn_eff_it_gw_2032"] = cn_eff_it_gw.copy()
            snap["r_ext_2032"] = r_ext_b.copy()
            snap["bill_2032"] = total_bill_b.copy()
            snap["price_idx_2032"] = price_idx.copy()
            snap["idle_2032"] = idle_frac.copy()

        if i < n_steps - 1:
            us_grid_gw = us_grid_gw + us_grid_inflow * dt
            us_grid_added_cum = us_grid_added_cum + us_grid_inflow * dt
            us_btm_gw = us_btm_gw + us_btm_inflow * dt
            cn_power_gw = cn_power_gw + cn_power_inflow * dt
            cn_chips_m = np.maximum(0.2, cn_chips_m + (cn_chip_inflow - cn_chip_retire) * dt)
            paid_fast_gw = np.maximum(0.5, paid_fast_gw + d_paid_fast * dt)
            paid_deep_gw = np.maximum(0.1, paid_deep_gw + d_paid_deep * dt)
            us_capex_th = np.clip(us_capex_th + d_us_th * dt, 0.15, 1.40)
            cn_capex_th = np.clip(cn_capex_th + d_cn_th * dt, 0.45, 1.30)

    has_cap = ~np.isnan(t_cap_wall)
    has_grid = ~np.isnan(t_grid_wall)
    first_wall = np.zeros(N, dtype=np.int32)
    first_wall = np.where(has_cap & (~has_grid | (t_cap_wall < t_grid_wall)), 1, first_wall)
    first_wall = np.where(has_grid & (~has_cap | (t_grid_wall < t_cap_wall)), 2, first_wall)
    first_wall = np.where(has_cap & has_grid & (t_cap_wall == t_grid_wall), 3, first_wall)

    double_wave_hit = has_cap & (t_cap_wall <= 2029.5) & ((snap["phi_2032"] - min_phi_27_29) >= 0.10)

    metrics = {
        "first_wall": first_wall,
        "t_cap_wall": t_cap_wall,
        "t_grid_wall": t_grid_wall,
        "sing_yr": sing_yr,
        "double_wave_hit": double_wave_hit,
        **snap
    }
    return (hist, metrics) if return_history else metrics


def build_common_sample(N, rng):
    p = {k: np.full(N, v, dtype=np.float64) for k, v in BASE_PARAMS.items()}
    p["us_grid_net_cap_gw"]        = rng.uniform(33.0, 77.0, N)
    p["us_grid_delay_yr"]          = rng.uniform(2.5, 3.5, N)
    p["us_btm_max_add_gw_yr"]      = rng.uniform(2.5, 5.0, N)
    p["us_rubin_1gw_mult"]         = rng.uniform(1.9, 2.5, N)
    p["us_mfu"]                    = rng.uniform(0.18, 0.28, N)
    p["us_util_rate"]              = rng.uniform(0.55, 0.75, N)
    p["cn_elec_price_rmb"]         = rng.uniform(0.32, 0.55, N)
    p["cn_pue"]                    = rng.uniform(1.12, 1.24, N)
    p["cn_wafer_yield_2026"]       = rng.uniform(0.22, 0.38, N)
    p["cn_wafer_yield_2031"]       = rng.uniform(0.45, 0.75, N)
    p["cn_hbm_yield_2026"]         = rng.uniform(0.20, 0.40, N)
    p["cn_hbm_yield_2031"]         = rng.uniform(0.42, 0.72, N)
    p["cn_hbm_2027_cap_m"]         = rng.uniform(0.65, 0.90, N)
    p["cn_fp8_eff_gap_2027"]       = rng.uniform(3.0, 5.8, N)
    p["cn_util_rate_2025"]         = rng.uniform(0.30, 0.48, N)
    p["gpu_econ_life_yr"]          = rng.uniform(3.5, 5.5, N)

    p["base_enduser_rev_per_gw_b"] = rng.uniform(14.0, 24.0, N)
    p["price_floor_enduser_gw_b"]  = rng.uniform(1.6, 3.0, N)
    p["net_gw_deflation_rate"]     = rng.uniform(0.06, 0.18, N)
    p["alpha_circ_2026"]           = rng.uniform(0.10, 0.22, N)
    p["tau_fast_yr"]               = rng.uniform(1.4, 2.1, N)
    p["tau_deep_yr"]               = rng.uniform(5.0, 7.5, N)
    p["ceiling_fast_2032_b"]       = rng.uniform(280.0, 700.0, N)
    p["ceiling_deep_2032_b"]       = rng.uniform(30.0, 150.0, N)
    p["eta_infra"]                 = rng.uniform(0.35, 0.55, N)
    p["cn_rho_2025"]               = rng.uniform(0.15, 0.35, N)
    p["cn_rho_inf"]                = rng.uniform(0.34, 0.62, N)
    p["cn_unit_rev_discount"]      = rng.uniform(0.45, 0.80, N)
    return p


def make_paired_variant(common_p, sw_defl, sw_circ, sw_dual, ct):
    p = {k: v.copy() for k, v in common_p.items()}
    p["sw_deflation"][:] = sw_defl
    p["sw_circ_strip"][:] = sw_circ
    p["sw_dual_speed_cap"][:] = sw_dual
    p["credit_tightening"][:] = ct
    return p


def build_counterfactual_f(common_p, rng):
    p = {k: v.copy() for k, v in common_p.items()}
    N = len(p["us_grid_net_cap_gw"])
    p["sw_deflation"][:] = 1.0
    p["sw_circ_strip"][:] = 1.0
    p["sw_dual_speed_cap"][:] = 1.0
    p["credit_tightening"][:] = 0.0
    p["base_enduser_rev_per_gw_b"] = rng.uniform(18.0, 28.0, N)
    p["price_floor_enduser_gw_b"]  = rng.uniform(3.5, 6.0, N)
    p["net_gw_deflation_rate"]     = rng.uniform(0.02, 0.07, N)
    p["tau_deep_yr"]               = rng.uniform(2.2, 3.5, N)
    p["ceiling_fast_2032_b"]       = rng.uniform(650.0, 1100.0, N)
    p["ceiling_deep_2032_b"]       = rng.uniform(350.0, 800.0, N)
    p["eta_infra"]                 = rng.uniform(0.45, 0.58, N)
    return p


def summarize_mc(m):
    fw = m["first_wall"]
    N = len(fw)
    sing_valid = m["sing_yr"][~np.isnan(m["sing_yr"])]
    cap_valid = m["t_cap_wall"][~np.isnan(m["t_cap_wall"])]
    grid_valid = m["t_grid_wall"][~np.isnan(m["t_grid_wall"])]
    return {
        "n_runs": int(N),
        "pct_capital_first": round(float(np.mean(fw == 1) * 100), 2),
        "pct_grid_first": round(float(np.mean(fw == 2) * 100), 2),
        "pct_simultaneous_both": round(float(np.mean(fw == 3) * 100), 2),
        "pct_no_wall": round(float(np.mean(fw == 0) * 100), 2),
        "pct_ever_cap_wall": round(float(len(cap_valid) / N * 100), 2),
        "pct_ever_grid_wall": round(float(len(grid_valid) / N * 100), 2),
        "pct_double_wave_2000": round(float(np.mean(m["double_wave_hit"]) * 100), 2),
        "pct_ever_singularity": round(float(len(sing_valid) / N * 100), 2),
        "sing_yr_median": round(float(np.median(sing_valid)), 2) if len(sing_valid) > 0 else None,
        "phi_2026_p50": round(float(np.median(m["phi_2026"])), 3),
        "phi_20275_p10_p50_p90": [round(float(x), 3) for x in np.percentile(m["phi_20275"], [10, 50, 90])],
        "phi_2032_p10_p50_p90": [round(float(x), 3) for x in np.percentile(m["phi_2032"], [10, 50, 90])],
        "r_ext_2026_p50_b": round(float(np.median(m["r_ext_2026"])), 1),
        "r_ext_2028_p50_b": round(float(np.median(m["r_ext_2028"])), 1),
        "r_ext_2032_p50_b": round(float(np.median(m["r_ext_2032"])), 1),
        "bill_2032_p50_b": round(float(np.median(m["bill_2032"])), 1),
        "ratio_2028_p50": round(float(np.median(m["ratio_2028"])), 1),
        "ratio_2032_p10_p50_p90": [round(float(x), 1) for x in np.percentile(m["ratio_2032"], [10, 50, 90])],
        "psi_2028_p10_p50_p90": [round(float(x), 2) for x in np.percentile(m["psi_2028"], [10, 50, 90])],
        "us_gw_2032_p50": round(float(np.median(m["us_gw_2032"])), 1),
        "cn_eff_it_gw_2032_p50": round(float(np.median(m["cn_eff_it_gw_2032"])), 1),
        "cn_hbm_2027_p50": round(float(np.median(m["cn_hbm_2027_m"])), 3),
    }


if __name__ == "__main__":
    t_start = time.time()
    scenarios = {
        "Baseline_ct0": dict(BASE_PARAMS, credit_tightening=0.0),
        "CreditCrunch_ct1": dict(BASE_PARAMS, credit_tightening=1.0, gpu_econ_life_yr=3.8, alpha_circ_2026=0.20),
        "DeepBreakout": dict(
            BASE_PARAMS, credit_tightening=0.0, tau_deep_yr=2.8,
            ceiling_fast_2032_b=850.0, ceiling_deep_2032_b=550.0,
            base_enduser_rev_per_gw_b=22.0, price_floor_enduser_gw_b=4.5, net_gw_deflation_rate=0.04, eta_infra=0.52
        ),
    }
    wall_map = {0: "NO_WALL", 1: "CAPITAL_FIRST", 2: "GRID_FIRST", 3: "SIMULTANEOUS_BOTH"}
    det_out = {}
    for name, sp in scenarios.items():
        _, m = simulate_vectorized(sp, dt=0.0625, return_history=True)
        det_out[name] = {
            "first_wall": wall_map[int(m["first_wall"][0])],
            "t_cap_wall": round(float(m["t_cap_wall"][0]), 3) if not np.isnan(m["t_cap_wall"][0]) else None,
            "t_grid_wall": round(float(m["t_grid_wall"][0]), 3) if not np.isnan(m["t_grid_wall"][0]) else None,
            "r_ext_2026_b": round(float(m["r_ext_2026"][0]), 1),
            "phi_2026": round(float(m["phi_2026"][0]), 4),
            "phi_20275": round(float(m["phi_20275"][0]), 4),
            "phi_2032": round(float(m["phi_2032"][0]), 4),
            "r_ext_2028_b": round(float(m["r_ext_2028"][0]), 1),
            "r_ext_2032_b": round(float(m["r_ext_2032"][0]), 1),
            "bill_2032_b": round(float(m["bill_2032"][0]), 1),
            "us_gw_2032": round(float(m["us_gw_2032"][0]), 2),
            "cn_eff_it_gw_2032": round(float(m["cn_eff_it_gw_2032"][0]), 2),
            "cn_hbm_2027_m": round(float(m["cn_hbm_2027_m"][0]), 4),
            "ratio_2028": round(float(m["ratio_2028"][0]), 2),
            "ratio_2032": round(float(m["ratio_2032"][0]), 2),
            "psi_2028": round(float(m["psi_2028"][0]), 3),
            "sing_yr": round(float(m["sing_yr"][0]), 2) if not np.isnan(m["sing_yr"][0]) else None,
            "double_wave_2000": bool(m["double_wave_hit"][0]),
        }

    rng = np.random.default_rng(20261227)
    N_PER_EXP = 10000
    common_p = build_common_sample(N_PER_EXP, rng)

    experiments = {
        "A_CRN_PHYS_BASE_0000": make_paired_variant(common_p, sw_defl=0.0, sw_circ=0.0, sw_dual=0.0, ct=0.0),
        "B_CRN_DEFL_ONLY_1000": make_paired_variant(common_p, sw_defl=1.0, sw_circ=0.0, sw_dual=0.0, ct=0.0),
        "C_CRN_DUAL_ONLY_0010": make_paired_variant(common_p, sw_defl=0.0, sw_circ=0.0, sw_dual=1.0, ct=0.0),
        "D_CRN_FULL_CT0_1110":  make_paired_variant(common_p, sw_defl=1.0, sw_circ=1.0, sw_dual=1.0, ct=0.0),
        "E_CRN_FULL_CT1_1111":  make_paired_variant(common_p, sw_defl=1.0, sw_circ=1.0, sw_dual=1.0, ct=1.0),
        "F_COUNTERFACTUAL_DEEP": build_counterfactual_f(common_p, rng),
    }
    mc_out = {}
    for name, ep in experiments.items():
        mc_out[name] = summarize_mc(simulate_vectorized(ep, dt=0.0625, return_history=False))

    elapsed = round(time.time() - t_start, 2)
    print(json.dumps({"elapsed_sec": elapsed, "total_mc_runs": N_PER_EXP * len(experiments), "deterministic": det_out, "paired_crn_mc": mc_out}, indent=2, ensure_ascii=False))
