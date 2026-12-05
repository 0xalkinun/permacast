#!/usr/bin/env python3
"""Automated Truth & Style Auditor for Permacast Paper 1 (v3, Gate 5 Final).

Verifies that every key experimental number reported in paper/main.tex matches
paper/data/master_paper1_data.json to reported precision, and checks all
style, policy, code-to-text, citation, cross-reference, and verbatim-width invariants.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import re
import sys
from pathlib import Path

ROOT = Path("/home/alkin/Desktop/permacast")
JSON_PATH = ROOT / "paper/data/master_paper1_data.json"
TEX_PATH = ROOT / "paper/main.tex"
BIB_PATH = ROOT / "paper/refs.bib"
LOG_PATH = ROOT / "paper/main.log"


def rhu(val: float, digits: int, comma: bool = False) -> str:
    q = Decimal("1") if digits == 0 else Decimal("0." + "0" * (digits - 1) + "1")
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    if comma:
        return f"{d:,}"
    return f"{d}"


def normalize_tex_numbers(s: str) -> str:
    """Strip LaTeX formatting tokens so numbers can be matched reliably."""
    s = s.replace("{,}", ",")
    s = s.replace("\\,", " ")
    s = s.replace("~", " ")
    return s


def main() -> int:
    data = json.loads(JSON_PATH.read_text())
    tex_raw = TEX_PATH.read_text()
    bib_raw = BIB_PATH.read_text()
    tex_norm = normalize_tex_numbers(tex_raw)

    app_idx = tex_raw.find(r"\appendices")
    assert app_idx != -1, "Missing \\appendices marker in paper/main.tex"
    main_body = tex_raw[:app_idx]

    failures: list[str] = []
    checks_passed = 0

    def must_contain(token: str, label: str, haystack: str = tex_norm) -> None:
        nonlocal checks_passed
        if token in haystack:
            checks_passed += 1
        else:
            failures.append(f"[NUM] Missing '{token}' for {label}")

    def must_not_match(pattern: str, label: str, haystack: str = main_body, flags: int = 0) -> None:
        nonlocal checks_passed
        m = re.search(pattern, haystack, flags)
        if m:
            failures.append(f"[STYLE] Forbidden match for {label}: {m.group(0)!r}")
        else:
            checks_passed += 1

    # ------------------------------------------------------------------
    # 1. BSIM3 40-point sweep & R=1024 precharge closure
    # ------------------------------------------------------------------
    f5 = data["bsim3_sweep"]["fits"]["5p0"]
    f3 = data["bsim3_sweep"]["fits"]["3p3"]
    must_contain(f"{f5['C0_ff']:.2f}", "BSIM3 5V C0_ff")
    must_contain(f"{f5['Cw_ff_per_row']:.4f}", "BSIM3 5V Cw")
    must_contain(f"{f5['Cd_ff_per_nmos']:.4f}", "BSIM3 5V Cd")
    must_contain(f"{f5['rms_rel_err_pct']:.2f}\\%", "BSIM3 5V RMS err")
    must_contain(f"{f5['max_rel_err_pct']:.2f}\\%", "BSIM3 5V max err")
    must_contain(f"{f3['C0_ff']:.2f}", "BSIM3 3.3V C0_ff")
    must_contain(f"{f3['Cw_ff_per_row']:.4f}", "BSIM3 3.3V Cw")
    must_contain(f"{f3['Cd_ff_per_nmos']:.4f}", "BSIM3 3.3V Cd")
    must_contain(f"{f3['rms_rel_err_pct']:.2f}\\%", "BSIM3 3.3V RMS err")
    must_contain(f"{f3['max_rel_err_pct']:.2f}\\%", "BSIM3 3.3V max err")

    pts5 = f5["points"]
    r512_hi = [p for p in pts5 if p["rows"] == 512 and p["p0"] == 0.9375][0]
    r512_lo = [p for p in pts5 if p["rows"] == 512 and p["p0"] == 0.0625][0]
    must_contain(f"{r512_hi['e_expected_tt_fj']:,.1f}", "BSIM3 5V R=512 p0=0.9375 E_exp")
    must_contain(f"{r512_lo['e_expected_tt_fj']:.1f}", "BSIM3 5V R=512 p0=0.0625 E_exp")
    must_contain(f"{r512_hi['e_expected_tt_fj'] / r512_lo['e_expected_tt_fj']:.1f}\\times", "BSIM3 5V R=512 ratio")

    r1024_hi = [p for p in pts5 if p["rows"] == 1024 and p["p0"] == 0.9375][0]
    r1024_lo = [p for p in pts5 if p["rows"] == 1024 and p["p0"] == 0.0625][0]
    must_contain(f"{r1024_hi['ss_t_pre90_ns']:.2f}", "R=1024 ss t_pre90 dense")
    must_contain(f"{r1024_lo['ss_t_pre90_ns']:.2f}", "R=1024 ss t_pre90 sparse")

    # ------------------------------------------------------------------
    # 2. SPICE circuit safety (crosstalk, 6-corner fs_max keeper, leakage, crowbar, MC)
    # ------------------------------------------------------------------
    ss = data["spice_safety"]
    mc5 = ss["miller_crosstalk"]["domains"]["5p0"]
    mc3 = ss["miller_crosstalk"]["domains"]["3p3"]
    must_contain(f"{mc5['rcx_nom']['c_gnd_ff_um']:.4f}", "OpenRCX 5V c_gnd")
    must_contain(f"{mc5['rcx_nom']['c_c_1side_ff_um']:.4f}", "OpenRCX 5V c_c")
    must_contain(f"{mc5['case_a_crosstalk'][0]['two_agg_tt_nom']['peak_droop_pct_vdd']:.1f}\\%", "5V 2-agg sparse droop")
    must_contain(f"{mc3['case_a_crosstalk'][0]['two_agg_tt_nom']['peak_droop_pct_vdd']:.1f}\\%", "3.3V 2-agg sparse droop")

    kp5_50 = [k for k in mc5["keeper_corner_audit_p0_0p125"] if k["sizing_id"] == "W0p36_L0p50"][0]
    kp3_70 = [k for k in mc3["keeper_corner_audit_p0_0p125"] if k["sizing_id"] == "W0p36_L0p70"][0]
    vmin5_fs = 100.0 * kp5_50["two_agg_fs_minvdd_max"]["v_min_v"] / kp5_50["two_agg_fs_minvdd_max"]["vdd_v"]
    vmin3_fs = 100.0 * kp3_70["two_agg_fs_minvdd_max"]["v_min_v"] / kp3_70["two_agg_fs_minvdd_max"]["vdd_v"]
    must_contain(f"{rhu(vmin5_fs, 1)}\\%", "5V 0.50um keeper fs_max worst V_min % (52.1%)")
    must_contain(f"{rhu(kp5_50['ss_clamp1_t_acc_ns'], 2)}", "5V 0.50um keeper ss t_acc (5.78 ns)")
    must_contain(f"{rhu(kp5_50['tt_keeper_contention_expected_p0_0p125_fj'], 1)}", "5V 0.50um keeper exp contention (164.9 fJ)")
    must_contain(f"{rhu(vmin3_fs, 1)}\\%", "3.3V 0.70um keeper fs_max worst V_min % (56.5%)")
    must_contain(f"{rhu(kp3_70['ss_clamp1_t_acc_ns'], 2)}", "3.3V 0.70um keeper ss t_acc (2.33 ns)")
    must_contain(f"{rhu(kp3_70['tt_keeper_contention_expected_p0_0p125_fj'], 1)}", "3.3V 0.70um keeper exp contention (19.6 fJ)")

    lk5 = ss["leakage_droop"]["5p0"]["cases"][-1]
    lk3 = ss["leakage_droop"]["3p3"]["cases"][-1]
    must_contain(f"{lk5['droop_50ns_pct_vdd']:.2f}\\%", "5V leakage droop %")
    must_contain(f"{lk3['droop_50ns_pct_vdd']:.2f}\\%", "3.3V leakage droop %")

    ar = ss["active_receiver"]["slew_sweep"]
    sc_hi = [r for r in ar if r["p0"] == 0.9375 and r["driver_slew_ns"] == 0.5][0]
    sc_lo = [r for r in ar if r["p0"] == 0.125 and r["driver_slew_ns"] == 0.5][0]
    exp_hi = 0.9375 * sc_hi["tt_e_sc_total_fj"]
    exp_lo = 0.125 * sc_lo["tt_e_sc_total_fj"]
    must_contain(f"{exp_hi:,.1f}", "Expected inv_2 crowbar dense")
    must_contain(f"{exp_lo:.1f}", "Expected inv_2 crowbar sparse")
    must_contain(f"{exp_hi / exp_lo:.1f}\\times", "Expected inv_2 crowbar ratio")

    mc = ss["monte_carlo"]["domains"]
    must_contain(f"{mc['5p0']['cases'][0]['t_acc']['cv_pct']:.2f}", "5V MC CV low")
    must_contain(f"{mc['5p0']['cases'][1]['t_acc']['cv_pct']:.2f}", "5V MC CV mid")
    must_contain(f"{mc['3p3']['cases'][0]['t_acc']['cv_pct']:.2f}", "3.3V MC CV low")
    must_contain(f"{mc['3p3']['cases'][1]['t_acc']['cv_pct']:.2f}", "3.3V MC CV mid")

    # ------------------------------------------------------------------
    # 3. Zero-DRV bank closure
    # ------------------------------------------------------------------
    bdc = data["bank_drv_closure"]
    b_wc = bdc["baseline_audit"]["worst_corner_max_ss_125C_4v50"]
    c_wc = bdc["clean_v2_smoke_test"]["worst_corner_max_ss_125C_4v50"]
    must_contain(f"{b_wc['max_slew_violations']:,}", "Bank DRV baseline max_slew")
    must_contain(f"{b_wc['max_cap_violations']}", "Bank DRV baseline max_cap")
    must_contain(f"{b_wc['max_fanout_violations']}", "Bank DRV baseline max_fanout")
    must_contain(f"{b_wc['worst_pre_b_slew_ns']:.3f}", "Bank DRV baseline PRE_B slew")
    must_contain(f"{c_wc['worst_pre_b_slew_ns']:.3f}", "Bank DRV clean PRE_B slew")
    must_contain(rhu(b_wc['worst_wl_slew_ns'], 3), "Bank DRV baseline WL slew")
    must_contain(f"{c_wc['worst_wl_slew_ns']:.3f}", "Bank DRV clean WL slew")
    must_contain(f"{c_wc['worst_bl_slew_ns']:.3f}", "Bank DRV clean BL slew")
    must_contain(f"+{c_wc['hold_ws_ns']:.3f}", "Bank DRV clean hold slack")
    must_contain(f"+{bdc['clean_v2_smoke_test']['delta_vs_baseline']['power_total_delta_pct']:.3f}\\%", "Bank DRV power delta")
    must_contain(f"+{bdc['clean_v2_smoke_test']['delta_vs_baseline']['die_area_delta_pct']:.2f}\\%", "Bank DRV die area delta")

    # ------------------------------------------------------------------
    # 4. Coding baselines, L1 vs c_sym3, 3-seed W3A8, 2b/4b, Full-budget QAT
    # ------------------------------------------------------------------
    cb = data["coding_baselines"]["models"]
    for mkey in ("chess_gf180_full", "mingru6_gf180_full", "driving_gf180_qat",
                 "resnet20_3b_lam0.00", "resnet20_3b_lam1.00", "resnet20_3b_lam5.00",
                 "resnet20_2b_lam0.00", "resnet20_4b_lam0.00", "resnet20_4b_lam1.00"):
        e_raw = cb[mkey]["schemes"]["raw_2s"]["5p0"]["e_arr_fj"]
        e_sc = cb[mkey]["schemes"]["symk_col"]["5p0"]["e_arr_fj"]
        must_contain(f"{e_raw:,.1f}", f"coding {mkey} raw_2s")
        must_contain(f"{e_sc:,.1f}", f"coding {mkey} symk_col")

    r3 = data["qat_pareto_and_ablation"]["resnet20_3seed_w3a32_w3a8"]["modes"]["W3A8"]
    for lk in ("lam_0.0", "lam_1.0", "lam_5.0"):
        must_contain(f"{r3[lk]['top1_mean']:.2f}", f"ResNet20 W3A8 {lk} top1 mean")
        must_contain(f"{r3[lk]['top1_std']:.2f}", f"ResNet20 W3A8 {lk} top1 std")
        must_contain(f"{r3[lk]['e_5v_fj_mean']:,.1f}", f"ResNet20 W3A8 {lk} E5V mean")
    must_contain("9.04\\times", "ResNet20 W3A8 lam=5 3.3V ratio vs 3-seed raw mean")

    # Exact 2-bit & 4-bit ResNet-20 accuracies (FD-4)
    bg = data["qat_pareto_and_ablation"]["controlled_4domain_ablations"]["resnet20_3b_2b_4b"]["bitwidth_generalization"]
    r2_l5 = [r for r in bg["2bit"] if r["lam"] == 5.0][0]
    r4_l1 = [r for r in bg["4bit"] if r["lam"] == 1.0][0]
    must_contain(f"{r2_l5['exact_int_test_top1_pct']:.2f}\\%", "ResNet20 2-bit lam=5.0 exact top1 (90.54%)")
    must_contain(f"{r4_l1['exact_int_test_top1_pct']:.2f}\\%", "ResNet20 4-bit lam=1.0 exact top1 (91.75%)")

    l1_dr = data["qat_pareto_and_ablation"]["l1_and_magprune_vs_csym3"]["driving_5k"]
    cs25 = [r for r in l1_dr["csym3_reference"] if r["lam"] == 25.0][0]
    l1_3 = [r for r in l1_dr["l1_v_sweep"] if r["lam_l1"] == 3.0][0]
    must_contain(f"{cs25['mae_cm']:.2f}", "Driving c_sym3 lam=25 MAE")
    must_contain(f"{l1_3['mae_cm']:.2f}", "Driving L1 lam=3 MAE")
    must_contain(f"{l1_3['mae_cm'] - cs25['mae_cm']:.2f}", "Driving L1 vs c_sym3 delta 3.40 cm")

    fb = data["qat_pareto_and_ablation"]["full_budget_converged_qat"]
    must_contain(f"{fb['chess']['baseline']['top1_pct']:.2f}\\%", "Chess baseline top1")
    ch20 = [r for r in fb["chess"]["runs"] if r["lam"] == 5.0 and r["steps"] == 20000][0]
    must_contain(f"{ch20['top1_pct']:.2f}\\%", "Chess converged QAT top1")
    must_contain(f"{ch20['energy_ratio_5v_vs_base_raw']:.2f}\\times", "Chess converged QAT 5V cut")
    must_contain(f"{ch20['hardware']['modes']['sym3_col_inv']['3p3']['e_arr_fj']:.1f}", "Chess converged QAT 3.3V (319.7)")
    must_contain(f"{fb['stories']['baseline']['bpb']:.3f}", "Language baseline bpb")
    st03 = [r for r in fb["stories"]["runs"] if r["lam"] == 0.3][0]
    must_contain(f"{st03['hardware']['modes']['sym3_col_inv']['3p3']['e_arr_fj']:.1f}", "Language lam=0.3 3.3V (580.3)")
    st125 = [r for r in fb["stories"]["runs"] if r["lam"] == 1.25][0]
    must_contain(f"{st125['bpb']:.3f}", "Language converged QAT bpb")
    must_contain(f"{st125['energy_ratio_5v_vs_base_raw']:.2f}\\times", "Language converged QAT 5V cut")

    # ------------------------------------------------------------------
    # 5. ANT.1 & Area Crossover
    # ------------------------------------------------------------------
    ant = data["ant1_and_crossover"]
    total_rows = ant["total_wordlines_audited"] + ant["resnet20_ant1"]["all_banks"]["total_rows"]
    must_contain(f"{total_rows:,}", "Total audited wordlines (12,616)")
    dr_ant = ant["gf180_dies_ant1"]["dies"]["driving_qat"]
    must_contain(f"{dr_ant['cont_ant1_vio_rows']}", "Driving ANT.1 violating rows")
    must_contain(f"{dr_ant['peak_cont_ant1_ratio']:,.1f}", "Driving ANT.1 peak ratio")
    must_contain(f"{dr_ant['peak_seg_ant1_ratio']:.2f}", "Segmented ANT.1 bound")
    must_contain(f"{ant['resnet20_ant1']['all_banks']['peak_cont_ratio']:.1f}", "ResNet-20 ANT.1 peak")

    # ------------------------------------------------------------------
    # 6. Full-Chip Signoff, 3-Level LVS, Density, Updated SAIF Waterfalls, Desktop
    # ------------------------------------------------------------------
    fcs = data["full_chip_signoff"]
    for dk in ("chess_icg", "driving_qat_icg", "stories_icg"):
        dd = fcs["hardened_dies_12p92mm2"][dk]
        must_contain(f"{dd['fmax_mhz']['nom_tt']:.2f}", f"{dk} nom_tt Fmax")
        must_contain(f"{dd['fmax_mhz']['nom_ss']:.2f}", f"{dk} nom_ss Fmax")
        must_contain(f"{dd['gds_mb_dec']:.1f}", f"{dk} GDS MB")
        must_contain(f"+{dd['hold_r2r_ws_max_ff_ns']:.3f}", f"{dk} hold slack")

    lvs = fcs["hierarchical_lvs_3level"]["levels"]
    must_contain(f"{lvs['level1_bare_1t_rom_array']['layout_devices']:,}", "LVS L1 array devices")
    must_contain(f"{lvs['level1_bare_1t_rom_array']['raw_total_transistors']:,}", "LVS L1 raw MOSFETs")
    must_contain(f"{lvs['level2_hardened_rom_bank']['layout_devices']:,}", "LVS L2 bank devices")
    must_contain(f"{lvs['level3_full_chip_top']['layout_devices']:,}", "LVS L3 top devices")

    den = fcs["klayout_density_and_dummy_fill"]
    must_contain(f"{den['prefill_comparison']['driving_qat_clean']['drc']['global_density_pct']['COMP']:.2f}\\%", "Driving prefill COMP")
    must_contain(f"{den['prefill_comparison']['driving_qat_clean']['drc']['global_density_pct']['Poly2']:.2f}\\%", "Driving prefill Poly2")
    must_contain(f"{den['prefill_comparison']['chess_icg_dense_baseline']['drc']['global_density_pct']['COMP']:.2f}\\%", "Chess prefill COMP")
    must_contain(rhu(den['postfill_driving_qat_clean']['clean_grid_aligned_foundry_fill']['density_and_dummy_drc']['global_density_pct']['COMP'], 2) + "\\%", "Driving postfill COMP")

    wf = fcs["three_domain_saif_waterfalls"]["domains"]
    for dom in ("driving", "chess", "language"):
        s = wf[dom]["summary"]
        must_contain(rhu(s['raw_5v_uj'], 2), f"SAIF {dom} raw 5V")
        must_contain(rhu(s['lossless_5v_uj'], 2), f"SAIF {dom} lossless 5V")
        must_contain(rhu(s['qat_5v_uj'], 2), f"SAIF {dom} qat 5V")
        must_contain(rhu(s['qat_3v3_uj'], 2), f"SAIF {dom} qat 3.3V")
        must_contain(f"{abs(s['total_5v_raw_to_qat_pct']):.1f}\\%", f"SAIF {dom} total 5V pct")
        must_contain(f"{abs(s['mac_toggle_comparison']['qat_vs_lossless_comb_delta_pct']):.2f}\\%", f"SAIF {dom} comb drop %")
    # Gate 5 Driving bit-exact same-checkpoint checks
    must_contain("321.00", "Driving bit-exact lossless 5V (321.00)")
    must_contain("63.94", "Driving bit-exact lossless comb power (63.94 mW)")
    must_contain("-29.7\\%", "Driving comb drop (-29.7%)")

    u_dr = fcs["driving_qat_ungated_saif"]["energy_uj"]["saif_5v_30mhz"]
    must_contain(f"{u_dr['total']:.2f}", "Driving ungated 5V total")
    must_contain(f"{u_dr['bank_periph']:.2f}", "Driving ungated 5V bank_periph")

    desk = fcs["desktop_platform_baselines"]["models"]
    must_contain(rhu(desk['chess-gf180']['cpu_1core_uj_per_step'], 1), "Desktop CPU Chess")
    must_contain(f"{desk['driving-gf180-v4']['cpu_1core_uj_per_step']:.1f}", "Desktop CPU Driving")
    must_contain(f"{desk['mingru6-gf180']['cpu_1core_uj_per_step']:.1f}", "Desktop CPU Language")
    must_contain(rhu(desk['chess-gf180']['gpu_1024stream_uj_per_step'], 1), "Desktop GPU B=1024 Chess")
    must_contain(f"{desk['driving-gf180-qat']['gpu_1024stream_uj_per_step']:.1f}", "Desktop GPU B=1024 Driving")
    must_contain(f"{desk['mingru6-gf180']['gpu_1024stream_uj_per_step']:.1f}", "Desktop GPU B=1024 Language")

    # ------------------------------------------------------------------
    # 7. Code-to-Text, Style, Policy, Citation, Cross-Ref & Verbatim Hygiene
    # ------------------------------------------------------------------
    must_contain("\\frac{\\lambda}{k|\\mathcal{W}|}", "Eq. (3) 1/k normalization", tex_raw)
    must_contain("pre-mux and pre-capture", "Pre-mux/pre-capture col_inv", tex_raw)
    must_contain("\\{-2, -1, +1\\}", "Exact c_sym3 1-NMOS set", tex_raw)
    must_contain("{Tiny Tapeout}", "Capitalized Tiny Tapeout in refs.bib", bib_raw)

    prose_no_negthin = re.sub(r"\\!", "", main_body)
    must_not_match(r"---|\u2014", "em dash in main body")
    must_not_match(r"!", "exclamation mark in main body", prose_no_negthin)
    must_not_match(r"R\^2|R\^\{2\}|1\.000000", "R^2 boast")
    must_not_match(r"SG13G2|sg13g2|ihp_sg13g2", "IHP SG13G2 reference", tex_raw, re.IGNORECASE)
    must_not_match(r"SRAM[^\n.]{0,60}refresh", "6T SRAM refresh myth", tex_raw, re.IGNORECASE)
    must_not_match(r"clear(?:s|ed|ing)?\s+zero", "broken idiom 'clear zero'", tex_raw, re.IGNORECASE)
    must_not_match(r"piecewise-linearly", "stale piecewise-linear STE description", main_body, re.IGNORECASE)
    must_not_match(r"32\.4\\%|32\.35\\%", "stale 32.4% Driving comb drop", tex_raw)
    must_not_match(r"90\.16\\%|91\.85\\%", "stale 2b/4b ResNet-20 accuracy", tex_raw)

    for cliche in [
        r"\bCrucially\b", r"\bNotably\b", r"\bRemarkably\b", r"\bFurthermore\b",
        r"\bMoreover\b", r"It is worth noting", r"\bunderscores\b", r"paves the way",
        r"serves as a", r"\bholistic\b", r"\bsynergistic\b", r"\blandscape\b",
        r"\btransparently\b", r"honest limitation", r"zero zero-skipping",
        r"sweet spot", r"production models",
    ]:
        must_not_match(cliche, f"AI cliché / editorial ban {cliche}", main_body, re.IGNORECASE)

    for codename in [
        "driving-v4", "driving-gf180", "gf180_driving_qat_clean", "mingru6",
        "train_driving.py", "fill_tuned_clean.rb", "master_paper1_data.json",
        "gf180_rom_v2.py", "run_spice_safety.py",
    ]:
        must_not_match(re.escape(codename), f"internal codename '{codename}' in main body", main_body)

    # Check Appendix A verbatim line width <= 56 chars
    vm = re.search(r"\\begin\{Verbatim\}[^\n]*\n(.*?)\\end\{Verbatim\}", tex_raw, re.DOTALL)
    if not vm:
        failures.append("[VERB] Missing Appendix A Verbatim block")
    else:
        long_lines = [ln for ln in vm.group(1).splitlines() if len(ln) > 56]
        if long_lines:
            failures.append(f"[VERB] Verbatim lines > 56 chars: {long_lines}")
        else:
            checks_passed += 1

    # Check all \cite{} keys exist in refs.bib
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_raw))
    cited_keys: set[str] = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", tex_raw):
        for k in m.group(1).split(","):
            cited_keys.add(k.strip())
    missing_cites = cited_keys - bib_keys
    if missing_cites:
        failures.append(f"[CITE] Undefined citations: {sorted(missing_cites)}")
    else:
        checks_passed += 1

    # Check all \ref{} / \eqref{} targets exist as \label{}
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex_raw))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex_raw))
    missing_refs = refs - labels
    if missing_refs:
        failures.append(f"[REF] Undefined references: {sorted(missing_refs)}")
    else:
        checks_passed += 1

    # Check main.log for undefined refs/cites/overfull hboxes > 2pt
    if LOG_PATH.exists():
        log_txt = LOG_PATH.read_text(errors="replace")
        for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt):
            if float(m.group(1)) > 2.0:
                failures.append(f"[LOG] Overfull hbox > 2pt: {m.group(0)}")
        if not failures:
            checks_passed += 1
        if re.search(r"Undefined control sequence|Citation .* undefined|Reference .* undefined", log_txt):
            failures.append("[LOG] Undefined citation/reference/control sequence in main.log")
        else:
            checks_passed += 1

    print(f"=== PERMACAST PAPER 1 (v3 GATE-5) TRUTH & STYLE AUDIT ===")
    print(f"Checks passed : {checks_passed}")
    print(f"Failures      : {len(failures)}")
    if failures:
        for f in failures:
            print("  FAIL:", f)
        return 1
    print("STATUS        : 100% PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
