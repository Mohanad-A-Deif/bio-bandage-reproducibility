"""Supplementary analyses of release v2.2.0.

1. Thermal/reservoir decomposition of the selected design D2 and the
   vasoconstriction-robust design D_R (2 x 2 factorial), with one-day
   permeation, released fraction, residual bandage inventory and residual
   skin-barrier depot.
2. Consecutive-day check: day 2 started with the skin-barrier profile left at
   the end of day 1.
3. Clearance under vasoconstriction: k_clr held fixed versus k_clr scaled with
   the local perfusion factor.
4. Target sensitivity: (a) re-application of the lexicographic rule for
   alternative permeation targets M*; (b) full re-optimisation at eps* under
   alternative absorption-side windows.
5. Cooling-medium melting interval and contact-resistance sensitivity.

Run from src/:  python supplementary_analyses.py
"""
import json, copy
from dataclasses import replace, fields
import numpy as np, pandas as pd
from scipy.optimize import brentq
import bandage_fem as bf
import study
import optimize_designs as od

R = "../results/"
EPS = 0.5
names = {f.name for f in fields(bf.Params)}
D2 = bf.Params(**{k: v for k, v in json.load(open(R + "selected_design.json")).items() if k in names})
r = pd.read_csv(R + "robust_design.csv").iloc[1]
DR = replace(D2, L_cool=r.L_cool_mm * 1e-3, L_gel=r.L_gel_mm * 1e-3, L_res=r.L_res_mm * 1e-3,
             L_mem=r.L_mem_mm * 1e-3, C0=r.C0, p=r.p, tau_on=r.tau_on, tau_off=r.tau_on, t_wear=r.t_wear)
DRUG = ["L_res", "L_mem", "C0"]


def inventory(P):
    return P.C0 * P.L_res * 100.0       # mg/cm2


def depots(o):
    ic = o["DR"]["i_contact_link"]; C = o["C_end"]; v = o["DR"]["vol"]
    return np.sum(C[:ic + 1] * v[:ic + 1]) * 100.0, np.sum(C[ic + 1:] * v[ic + 1:]) * 100.0


# ---------------------------------------------------------------- 1. decomposition
rows = []
for tl, Pt in [("D2", D2), ("D_R", DR)]:
    for dl, Pd in [("D2", D2), ("D_R", DR)]:
        P = replace(Pt, **{k: getattr(Pd, k) for k in DRUG})
        m = study.evaluate(P); iso = study.evaluate(replace(P, thermal_coupling=False))
        band, sb = depots(bf.run(P))
        rows.append(dict(thermal=tl, reservoir=dl, inventory=inventory(P), M24=m["M_day"], M14=m["M14"],
                         M24_isothermal32=iso["M_day"], released_pct=100 * m["M_day"] / inventory(P),
                         Ts_min=m["Ts_min"], bandage_left=band, barrier_depot=sb,
                         mass_balance=(m["M_day"] + band + sb) / inventory(P)))
pd.DataFrame(rows).to_csv(R + "decomposition_thermal_reservoir.csv", index=False)

# ---------------------------------------------------------------- 2. consecutive day
cd = []
for lab, P in [("D2", D2), ("D_R", DR)]:
    o1 = bf.run(P); m1 = study.evaluate(P)
    m2 = study.evaluate(replace(P, C_barrier_init=o1["C_end"]))
    cd.append(dict(design=lab, M24_day1=m1["M_day"], M24_day2_carry=m2["M_day"],
                   barrier_depot_over_daily=depots(o1)[1] / m1["M_day"]))
pd.DataFrame(cd).to_csv(R + "consecutive_day.csv", index=False)

# share of daily permeation that occurs while the skin is below the 28 C lower end of the experimental range
cs = []
for lab, P in [("D2", D2), ("D_R", DR)]:
    o = bf.run(P); dt = np.diff(o["t"]); Jm = 0.5 * (o["J"][1:] + o["J"][:-1]); Tm = 0.5 * (o["Ts"][1:] + o["Ts"][:-1])
    worn = o["S"]["worn"].astype(bool)
    cs.append(dict(design=lab, permeation_share_below28=np.sum((Jm * dt)[Tm < 28]) / np.sum(Jm * dt),
                   weartime_share_below28=np.sum(dt[(Tm < 28) & worn]) / np.sum(dt[worn])))
pd.DataFrame(cs).to_csv(R + "cold_permeation_share.csv", index=False)

# ---------------------------------------------------------------- 3. clearance under vasoconstriction
kc = []
for lab, P in [("D2", D2), ("D_R", DR)]:
    for ab, sc in [(0.0, False), (0.02, False), (0.02, True)]:
        m = study.evaluate(replace(P, alpha_b=ab, clr_perfusion_scaling=sc))
        kc.append(dict(design=lab, alpha_b=ab, kclr_scaled=sc, Ts_min=m["Ts_min"], M24=m["M_day"],
                       M14=m["M14"], S_C=m["S_C"], Cabs_mean_ugmL=m["Cabs_mean_wear"] * 1e3))
pd.DataFrame(kc).to_csv(R + "clearance_vasoconstriction.csv", index=False)

# ---------------------------------------------------------------- 4a. permeation-target re-selection
cand = pd.read_csv(R + "candidate_designs.csv")
c = cand[cand.label.str.match(r"^D[1-8]$")]
near = c[c.J <= 1.02 * c.J.min()]
ms = []
for Ms in [0.25, 0.375, 0.50, 0.625, 0.75, 1.0]:
    for Msc, tag in [(Ms / 2, "M_s=M*/2"), (0.25, "M_s=0.25")]:
        S = (0.35 * near.R_B + 0.35 * near.S_T + 0.30 * near.S_C) / 100 \
            - 0.10 * (near.M14 - Ms).abs() / Msc - 0.10 * near.dT_peak / 5
        ms.append(dict(M_star=Ms, scale=tag, **{f"S_{l}": s for l, s in zip(near.label, S)},
                       selected=near.label.iloc[int(np.argmax(S.values))]))
pd.DataFrame(ms).to_csv(R + "target_reselection.csv", index=False)


# ---------------------------------------------------------------- 4b. window re-optimisation
def summ(P, Bref, label):
    m = study.evaluate(P); RB, S = study.rank_score(m, Bref)
    return dict(label=label, L_cool_mm=P.L_cool * 1e3, L_gel_mm=P.L_gel * 1e3, L_res_mm=P.L_res * 1e3,
                L_mem_mm=P.L_mem * 1e3, C0=P.C0, p=P.p, tau_on=P.tau_on, t_wear=P.t_wear, J=m["J"], R_B=RB,
                S_T=m["S_T"], S_C=m["S_C"], M14=m["M14"], Ts_min=m["Ts_min"], S_rank=S)


def set_window(lo, hi):
    for mod in (study, od):
        mod.C_LOW, mod.C_HIGH, mod.DC_REF = lo * 1e-3, hi * 1e-3, lo * 1e-3


if __name__ == "__main__":
    wr = []
    for lo, hi in [(0.5, 5.0), (2.0, 20.0)]:
        set_window(lo, hi)
        res = sorted([x for x in od.optimise(media=("Ice",), margin=EPS)], key=lambda x: x["J"])
        Bref = study.B_reference(bf.Params())
        cands, seen = [], []
        for x in res:
            P = od.to_params(np.array(x["z"]), "Ice")
            if study.evaluate(P)["Ts_min"] < study.T_MIN + EPS - 1e-6:
                continue
            key = (round(P.L_gel * 1e4), round(P.L_res * 1e4), round(P.L_mem * 1e5), round(P.C0), round(P.t_wear, 1))
            if key not in seen:
                seen.append(key); cands.append(P)
        rows_w = [summ(P, Bref, f"C{i+1}") for i, P in enumerate(cands)]
        Jb = min(x["J"] for x in rows_w)
        sel = max([x for x in rows_w if x["J"] <= 1.02 * Jb], key=lambda x: x["S_rank"])
        wr.append(dict(sel, window=f"{lo}-{hi}", role="re-optimised"))
        d2 = summ(D2, Bref, "D2"); d2["J_over_Jbest"] = d2["J"] / Jb
        wr.append(dict(d2, window=f"{lo}-{hi}", role="D2 evaluated"))
    set_window(1.0, 10.0)
    pd.DataFrame(wr).to_csv(R + "window_sensitivity.csv", index=False)

    # ------------------------------------------------------------ 5. media and contact sensitivity
    rows = []

    def ev(P, lab):
        m = study.evaluate(P)
        rows.append(dict(case=lab, Ts_min=m["Ts_min"], S_T=m["S_T"], M14=m["M14"], J=m["J"]))

    MED0 = copy.deepcopy(bf.MEDIA)
    ev(D2, "D2 nominal")
    for f in [0.5, 2.0]:
        bf.MEDIA["Ice"]["dTm"] = MED0["Ice"]["dTm"] * f; ev(D2, f"D2 ice dTm x{f}")
        bf.MEDIA.update(copy.deepcopy(MED0))
    for f in [0.5, 0.75, 1.25, 2.0]:
        ev(replace(D2, R_c0=f), f"D2 R_c x{f}")
    for v in [0.0, 0.05]:
        ev(replace(D2, beta_c=v), f"D2 beta_c={v}")
    for lab in ["PCM-A best", "PCM-B best"]:
        rr = cand[cand.label == lab].iloc[0]
        P = replace(bf.Params(), medium=rr.medium, L_cool=rr.L_cool_mm * 1e-3, L_gel=rr.L_gel_mm * 1e-3,
                    L_res=rr.L_res_mm * 1e-3, L_mem=rr.L_mem_mm * 1e-3, C0=rr.C0, p=rr.p, tau_on=rr.tau_on,
                    tau_off=rr.tau_on, t_wear=rr.t_wear)
        med = P.medium
        ev(P, lab)
        for f in [0.5, 1.5]:
            bf.MEDIA[med]["dTm"] = MED0[med]["dTm"] * f; ev(P, f"{lab} dTm x{f}")
            bf.MEDIA.update(copy.deepcopy(MED0))
        for dT in [-2.0, 2.0]:
            bf.MEDIA[med]["Tm"] = MED0[med]["Tm"] + dT; bf.MEDIA[med]["Tinit"] = MED0[med]["Tinit"] + dT
            ev(P, f"{lab} Tm,Tinit {dT:+}")
            bf.MEDIA.update(copy.deepcopy(MED0))
    pd.DataFrame(rows).to_csv(R + "media_contact_sensitivity.csv", index=False)
    f10 = brentq(lambda f: study.evaluate(replace(D2, R_c0=f))["Ts_min"] - 10.0, 0.3, 1.0, xtol=1e-4)
    json.dump(dict(Rc_factor_at_Tmin=f10), open(R + "contact_threshold.json", "w"), indent=1)
    print("done")
