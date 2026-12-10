"""Large-scale wall-clock sanity check: early-stopped LAD vs dual LP vs conquer."""
import sys
import time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root
from experiments_lad import generate, loss, subgradient, exact_lad
from experiments_lad_extra import armijo_score_stop
from conquer import linear as CL  # pip install git+https://github.com/WenxinZhou/conquer

out = []
d = 50
for n in [100_000, 500_000]:
    for noise in ["laplace", "student"]:
        for rep in range(3):
            seed = 4242 + 10 * rep + n % 7 + len(noise)
            X, y, beta0 = generate(n, d, seed, noise)
            rec = dict(n=n, noise=noise, rep=rep)
            t = time.perf_counter(); bhat, _ = exact_lad(X, y); rec["lp_time"] = time.perf_counter() - t
            rec["lp_err"] = float(np.linalg.norm(bhat - beta0))
            # pilot on an independent sample of size m = 20 d
            Xp, yp, _ = generate(20 * d, d, seed + 999, noise, beta0=beta0)
            for kappa in [0.5, 1.0]:
                t = time.perf_counter()
                bp, _ = exact_lad(Xp, yp)
                scale = np.sqrt(np.mean(np.sum(X**2, axis=1)) / n)
                bS, iters, stopped = armijo_score_stop(X, y, bp, kappa * scale)
                el = time.perf_counter() - t
                rec[f"es{kappa}_time"] = el; rec[f"es{kappa}_iters"] = iters
                rec[f"es{kappa}_stopped"] = stopped
                rec[f"es{kappa}_err"] = float(np.linalg.norm(bS - beta0))
            t = time.perf_counter()
            m = CL.low_dim(X, y, intercept=False).fit(tau=0.5)
            rec["cq_time"] = time.perf_counter() - t
            rec["cq_err"] = float(np.linalg.norm(m["beta"] - beta0)); rec["cq_iter"] = int(m["niter"])
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
            out.append(rec)
Path("output/lad").mkdir(parents=True, exist_ok=True)
json.dump(out, open("output/lad/scale_check.json", "w"), indent=1)
