"""Cross-seeding refinement of the epsilon-constraint frontier (ice medium).
Each margin level is re-optimised from the optima found at all other levels, so that the
frontier J*(eps) is obtained from a common set of start points. Extra runs are appended to
the per-level files and flagged with source='cross-seed'."""
import json, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from study import *
from bandage_fem import Params
from optimize_designs import run_start, to_params, ts_min_constraint

R = "../results/"
FILES = {0.0: "optimization_runs.csv", 0.25: "optimization_runs_m0.25.csv", 0.5: "optimization_runs_m0.50.csv",
         1.0: "optimization_runs_m1.00.csv"}

if __name__ == "__main__":
    t0 = time.time()
    opt = {e: pd.read_csv(R + f) for e, f in FILES.items()}
    best_z = {e: json.loads(df[df.medium == "Ice"].sort_values("J").iloc[0].z) for e, df in opt.items()}
    jobs = [("Ice", np.array(best_z[s]), None, True, e, False) for e in FILES for s in FILES if s != e]
    with Pool(2) as pool:
        res = pool.map(run_start, jobs, chunksize=1)
    Bref = B_reference(Params())
    for (m, z0, _, _, e, _), r in zip(jobs, res):
        P = to_params(np.array(r["z"]), "Ice")
        mm, g_ts = ts_min_constraint(P, False)
        RB, S = rank_score(mm, Bref)
        row = dict(medium="Ice", z0=json.dumps(list(z0)), L_cool_mm=P.L_cool * 1e3, L_gel_mm=P.L_gel * 1e3,
                   L_res_mm=P.L_res * 1e3, L_mem_mm=P.L_mem * 1e3, C0=P.C0, p=P.p, tau_on=P.tau_on, t_wear=P.t_wear,
                   nfev=r["nfev"], R_B=RB, S_rank=S, z=json.dumps(r["z"]), Ts_min_constraint=g_ts,
                   violation=max(0.0, T_MIN + e - g_ts), **mm, hard_constraint=True, margin=e, robust=False,
                   source="cross-seed")
        opt[e] = pd.concat([opt[e], pd.DataFrame([row])], ignore_index=True)
    for e, f in FILES.items():
        df = opt[e]
        if "source" not in df:
            df["source"] = "DOE-seed"
        df["source"] = df["source"].fillna("DOE-seed")
        df.sort_values("J").to_csv(R + f, index=False)
        d = df[df.medium == "Ice"].sort_values("J").iloc[0]
        print(f"eps={e}: J*={d.J:.5f} Ts_min={d.Ts_min:.3f} source={d.source}")
    print("time %.0f s" % (time.time() - t0))
