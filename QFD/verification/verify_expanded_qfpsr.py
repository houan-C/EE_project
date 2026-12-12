"""Verify the fully expanded, log-separable Q-F-G-PSR system conservation equation."""

import json
import os
import numpy as np
from scipy.optimize import curve_fit

VERIF_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(VERIF_DIR, "data")


def r2_score(y_true, y_pred):
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))


def Q_pow(k, c0, alpha):
    return 1.0 / (1.0 + c0 * (k ** (-alpha)))


def main():
    d = json.load(open(os.path.join(DATA_DIR, "qfpsr_verification_results.json"), encoding="utf-8"))
    rows = d["qfpsr_verification"]["rows_19"]
    rd = d["rd_verification"]

    # 1. Explicit GOP expansion: k_avg(G) = k_I * (1 + (G - 1) * eta_P) / G
    gops = np.array([1, 2, 3, 5, 10, 30], dtype=float)
    pkts_30fps = np.array([28.42, 15.33, 11.49, 8.44, 5.67, 4.28])
    pkts_5fps = np.array([141.0, 94.6, 74.6, 63.2, 54.5, 49.4]) / 5.0

    def gop_fn(G, k_I, eta_P):
        return k_I * (1.0 + (G - 1.0) * eta_P) / G

    p30, _ = curve_fit(gop_fn, gops, pkts_30fps, p0=[28.4, 0.12])
    p5, _ = curve_fit(gop_fn, gops, pkts_5fps, p0=[28.2, 0.33])
    pred30 = gop_fn(gops, *p30)
    pred5 = gop_fn(gops, *p5)

    # 2. FPS elasticity delta_G at fixed Y-SSIM=0.820 (5, 10, 30 fps)
    fps_arr = np.array([5.0, 10.0, 30.0])
    pps_g1 = np.array([109.14, 216.50, 647.86])
    pps_g3 = np.array([55.75, 96.09, 254.92])
    delta_1 = float(np.polyfit(np.log(fps_arr), np.log(pps_g1), 1)[0])
    delta_3 = float(np.polyfit(np.log(fps_arr), np.log(pps_g3), 1)[0])

    # 3. Active-band Q(k) at 5 fps GOP=3 (CRF 32..42) decomposed into (c0_I, alpha, eta_P)
    u50 = rd["uav50_5fps_gop3"]
    crfs_u = u50["crfs"]
    kf_u = np.array(u50["k_frame"])
    qv_u = np.array(u50["q"])
    idx_op = np.array([i for i, c in enumerate(crfs_u) if 32 <= c <= 42])
    popt_op, _ = curve_fit(Q_pow, kf_u[idx_op], qv_u[idx_op], p0=[1.1, 0.6], maxfev=20000)
    c0_op, alpha_op = float(popt_op[0]), float(popt_op[1])
    rmse_q_op = float(np.sqrt(np.mean((Q_pow(kf_u[idx_op], *popt_op) - qv_u[idx_op]) ** 2)))

    eta_P_5 = float(p5[1])
    g_fac_3 = (1.0 + 2.0 * eta_P_5) / 3.0
    c0_I = float(c0_op / (g_fac_3 ** alpha_op))

    # 4. Pure PSR channel survival: P_dec(PSR) = PSR^gamma_ch
    psrs = np.array([r["psr"] for r in rows])
    sq = np.array([r["qual_surv"] for r in rows])
    sb = np.array([r["bal_sat_surv"] for r in rows])
    sp = np.array([r["perf_surv"] for r in rows])
    s_mean = (sq + sb + sp) / 3.0

    gamma_all = float(np.sum(np.log(psrs) * np.log(s_mean)) / np.sum(np.log(psrs) ** 2))
    surv_pred_all = psrs ** gamma_all

    r1129 = [r for r in rows if r["site"] == "11/29"]
    r1206 = [r for r in rows if r["site"] == "12/06"]
    p_1129 = np.array([r["psr"] for r in r1129])
    s_1129 = np.array([(r["qual_surv"] + r["bal_sat_surv"] + r["perf_surv"]) / 3.0 for r in r1129])
    gamma_1129 = float(np.sum(np.log(p_1129) * np.log(s_1129)) / np.sum(np.log(p_1129) ** 2))

    # 5. Table 4-2 zero-refit prediction
    C_vid = 74.65
    F_ref = 5.0
    t42 = rd["uav50_table42_isobw"]["rows"]
    f42_obs = np.array([r["tx_fps"] for r in t42])
    q42_obs = np.array([r["ssim_y"] for r in t42])
    k42 = g_fac_3 * (c0_I * q42_obs / (1.0 - q42_obs)) ** (1.0 / alpha_op)
    f42_pred = F_ref * (C_vid / (F_ref * k42)) ** (1.0 / delta_3)
    rmse_t42 = float(np.sqrt(np.mean((f42_pred - f42_obs) ** 2)))

    # 1-fps normalized un-nested equivalence check:
    # c_{0,I}^{(1 fps)} = c_{0,I}^{(F_ref)} * F_ref^{(1 - delta_3) * alpha}
    c0_I_1fps = float(c0_I * (F_ref ** ((1.0 - delta_3) * alpha_op)))
    f42_pred_1fps = (C_vid / (g_fac_3 * (c0_I_1fps * q42_obs / (1.0 - q42_obs)) ** (1.0 / alpha_op))) ** (1.0 / delta_3)
    max_diff_1fps = float(np.max(np.abs(f42_pred_1fps - f42_pred)))

    # 6. All 57 operating points (3 modes x 19 traces)
    modes_info = [
        ("Quality(CRF=34)",  0.8666, "qual_obs", 2.45),
        ("Balanced(CRF=36)", 0.8194, "bal_sat_obs", 4.88),
        ("Perf(CRF=38)",     0.7617, "perf_obs", 9.80),
    ]
    all_o, all_p, o12, p12 = [], [], [], []
    act_o, act_p = [], []
    per_mode = {}
    for nm, qy, key, fcap in modes_info:
        k_q = g_fac_3 * (c0_I * qy / (1.0 - qy)) ** (1.0 / alpha_op)
        f_tx_exp = float(F_ref * (C_vid / (F_ref * k_q)) ** (1.0 / delta_3))
        obs = np.array([r[key] for r in rows])
        pred = f_tx_exp * (psrs ** gamma_all)
        pred_act = fcap * (psrs ** gamma_all)

        obs12 = np.array([r[key] for r in r1206])
        pred12 = f_tx_exp * (np.array([r["psr"] for r in r1206]) ** gamma_1129)

        all_o.extend(obs); all_p.extend(pred)
        o12.extend(obs12); p12.extend(pred12)
        act_o.extend(obs); act_p.extend(pred_act)

        per_mode[nm] = {
            "q_y": qy, "f_tx_expanded": f_tx_exp, "f_tx_actual": fcap,
            "rmse_expanded": float(np.sqrt(np.mean((pred - obs) ** 2))),
            "r2_expanded": r2_score(obs, pred),
            "rmse_1206_blind": float(np.sqrt(np.mean((pred12 - obs12) ** 2))),
            "r2_1206_blind": r2_score(obs12, pred12),
            "rmse_actual_ftx": float(np.sqrt(np.mean((pred_act - obs) ** 2))),
            "r2_actual_ftx": r2_score(obs, pred_act),
        }

    all_o, all_p, o12, p12, act_o, act_p = map(np.array, (all_o, all_p, o12, p12, act_o, act_p))

    out = {
        "gop_expansion": {
            "gops": gops.tolist(),
            "30fps": {"obs": pkts_30fps.tolist(), "pred": pred30.tolist(), "k_I": float(p30[0]), "eta_P": float(p30[1]),
                      "rmse": float(np.sqrt(np.mean((pred30 - pkts_30fps) ** 2))), "r2": r2_score(pkts_30fps, pred30)},
            "5fps": {"obs": pkts_5fps.tolist(), "pred": pred5.tolist(), "k_I": float(p5[0]), "eta_P": eta_P_5,
                     "rmse": float(np.sqrt(np.mean((pred5 - pkts_5fps) ** 2))), "r2": r2_score(pkts_5fps, pred5)},
        },
        "fps_elasticity": {
            "fps": fps_arr.tolist(), "pps_g1": pps_g1.tolist(), "pps_g3": pps_g3.tolist(),
            "delta_1": delta_1, "delta_3": delta_3,
        },
        "explicit_params": {
            "F_ref": F_ref, "C_vid": C_vid, "c0_op": c0_op, "c0_I": c0_I, "c0_I_1fps": c0_I_1fps,
            "alpha_op": alpha_op, "rmse_q_op": rmse_q_op, "eta_P_5": eta_P_5, "delta_3": delta_3,
            "t42_rmse_fps": rmse_t42, "t42_max_diff_1fps_unnested": max_diff_1fps,
            "t42_pred": f42_pred.tolist(),
        },
        "channel_psr_law": {
            "gamma_all19": gamma_all,
            "surv_rmse_all19": float(np.sqrt(np.mean((surv_pred_all - s_mean) ** 2))),
            "surv_r2_all19": r2_score(s_mean, surv_pred_all),
            "gamma_1129_only": gamma_1129,
        },
        "validation_57pts": {
            "per_mode": per_mode,
            "expanded_all57_rmse": float(np.sqrt(np.mean((all_p - all_o) ** 2))),
            "expanded_all57_r2": r2_score(all_o, all_p),
            "expanded_1206_48pts_blind_rmse": float(np.sqrt(np.mean((p12 - o12) ** 2))),
            "expanded_1206_48pts_blind_r2": r2_score(o12, p12),
            "actual_ftx_all57_rmse": float(np.sqrt(np.mean((act_p - act_o) ** 2))),
            "actual_ftx_all57_r2": r2_score(act_o, act_p),
        },
    }

    with open(os.path.join(DATA_DIR, "expanded_qfpsr_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("Saved data/expanded_qfpsr_results.json")
    print(f"Active RD (CRF 32..42): c0_op={c0_op:.4f}, c0_I(5fps)={c0_I:.4f}, c0_I(1fps)={c0_I_1fps:.4f}, alpha={alpha_op:.4f}, RMSE_Q={rmse_q_op:.5f}")
    print(f"Table 4-2 zero-refit RMSE_F={rmse_t42:.3f} fps (1-fps un-nested max diff={max_diff_1fps:.2e})")
    print(f"All 57 pts (expanded zero-refit): RMSE={out['validation_57pts']['expanded_all57_rmse']:.3f}, R2={out['validation_57pts']['expanded_all57_r2']:.4f}")
    print(f"12/06 blind 48 pts: RMSE={out['validation_57pts']['expanded_1206_48pts_blind_rmse']:.3f}, R2={out['validation_57pts']['expanded_1206_48pts_blind_r2']:.4f}")
    print(f"All 57 pts (with actual F_tx cap): RMSE={out['validation_57pts']['actual_ftx_all57_rmse']:.3f}, R2={out['validation_57pts']['actual_ftx_all57_r2']:.4f}")


if __name__ == "__main__":
    main()
