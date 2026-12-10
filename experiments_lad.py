"""Reproducible experiments for statistical-scale geometry of unsmoothed LAD."""
from pathlib import Path
import csv, json, time
import numpy as np
from scipy.optimize import linprog
import matplotlib.pyplot as plt

OUT = Path("output/lad/experiments")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260818


def generate(n, d, seed, noise="laplace", beta0=None):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    # Enforce the bounded-design assumption used in the theorem.
    norms = np.linalg.norm(X, axis=1)
    X *= np.minimum(1.0, (2.5 * np.sqrt(d)) / np.maximum(norms, 1e-12))[:, None]
    if beta0 is None:
        beta0 = rng.normal(size=d)
        beta0 /= np.linalg.norm(beta0)
    if noise == "laplace":
        eps = rng.laplace(scale=1.0, size=n)
    elif noise == "gaussian":
        eps = rng.normal(size=n)
    elif noise == "student":
        eps = rng.standard_t(df=3, size=n) / np.sqrt(3)
    elif noise == "cauchy":
        # Standard Cauchy: median zero, no finite mean.
        eps = rng.standard_cauchy(size=n)
    elif noise == "asymmetric":
        # Shifted exponential: continuous, asymmetric, and median zero.
        eps = rng.exponential(size=n) - np.log(2.0)
    else:
        raise ValueError(noise)
    return X, X @ beta0 + eps, beta0


def loss(X, y, beta):
    return np.mean(np.abs(y - X @ beta))


def subgradient(X, y, beta):
    r = y - X @ beta
    return -(X.T @ np.sign(r)) / len(y)


def logistic_convolution_loss(X, y, beta, h):
    """Logistic-kernel convolution of |r|, up to an additive constant."""
    z = (y - X @ beta) / (2.0 * h)
    return 2.0 * h * np.mean(np.logaddexp(z, -z) - np.log(2.0))


def logistic_convolution_gradient(X, y, beta, h):
    z = (y - X @ beta) / (2.0 * h)
    return -(X.T @ np.tanh(z)) / len(y)


def smoothed_armijo(X, y, beta, h, max_iter=100, alpha_bar=10.0,
                    tau=0.5, sigma=0.1, target=None):
    """Matched full-batch Armijo method for the convolution-smoothed loss."""
    history = []
    t0 = time.perf_counter()
    for k in range(max_iter):
        f = logistic_convolution_loss(X, y, beta, h)
        g = logistic_convolution_gradient(X, y, beta, h)
        gn = np.linalg.norm(g)
        history.append((k, f, gn, np.nan))
        if target is not None and target(beta, f):
            break
        alpha = alpha_bar
        while (logistic_convolution_loss(X, y, beta-alpha*g, h)
               > f-sigma*alpha*gn**2):
            alpha *= tau
            if alpha < 2.0**-40:
                break
        history[-1] = (k, f, gn, alpha)
        beta = beta-alpha*g
    return beta, np.asarray(history), time.perf_counter()-t0


def exact_lad(X, y):
    """Exact LAD fit by the dual linear program (HiGHS).

    The dual is max_a y'a subject to X'a = 0 and |a_i| <= 1/n. It has only d
    equality constraints, and the LAD coefficients are the negated equality
    multipliers. It returns the same minimizer as the primal epigraph LP.
    """
    n, d = X.shape
    t0 = time.perf_counter()
    result = linprog(-y, A_eq=X.T, b_eq=np.zeros(d),
                     bounds=[(-1.0 / n, 1.0 / n)] * n, method="highs")
    elapsed = time.perf_counter() - t0
    if not result.success:
        raise RuntimeError(result.message)
    return -result.eqlin.marginals, elapsed


def armijo(X, y, beta, max_iter=300, alpha_bar=1.0, tau=0.5, sigma=0.1,
           target=None):
    history = []
    t0 = time.perf_counter()
    for k in range(max_iter):
        f = loss(X, y, beta)
        g = subgradient(X, y, beta)
        gn = np.linalg.norm(g)
        history.append((k, f, gn, np.nan))
        if target is not None and target(beta, f):
            break
        alpha = alpha_bar
        while loss(X, y, beta - alpha * g) > f - sigma * alpha * gn**2:
            alpha *= tau
            if alpha < 2.0**-40:
                break
        history[-1] = (k, f, gn, alpha)
        beta = beta - alpha * g
    return beta, np.asarray(history), time.perf_counter() - t0


def experiment_scaling():
    rows = []
    n_values = [500, 1000, 2000, 4000, 8000]
    d = 10
    for n in n_values:
        for rep in range(30):
            X, y, beta0 = generate(n, d, SEED + 1000*n + rep)
            bhat, lp_time = exact_lad(X, y)
            rows.append(dict(n=n, d=d, rep=rep,
                             error=np.linalg.norm(bhat-beta0),
                             scale=np.sqrt(d/n), lp_time=lp_time))
    with (OUT / "statistical_scaling.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    ns = np.array(n_values)
    med = np.array([np.median([r["error"] for r in rows if r["n"] == n]) for n in ns])
    q1 = np.array([np.quantile([r["error"] for r in rows if r["n"] == n], .25) for n in ns])
    q3 = np.array([np.quantile([r["error"] for r in rows if r["n"] == n], .75) for n in ns])
    slope, intercept = np.polyfit(np.log(ns), np.log(med), 1)
    plt.figure(figsize=(5.2, 3.8))
    plt.loglog(ns, med, "o-", label="median LAD error")
    plt.fill_between(ns, q1, q3, alpha=.2, label="interquartile range")
    plt.loglog(ns, np.exp(intercept)*ns**(-0.5), "--", label=r"$n^{-1/2}$ reference")
    plt.xlabel("sample size n"); plt.ylabel(r"$\|\hat\beta-\beta_0\|_2$")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT / "statistical_scaling.pdf")
    plt.close()
    return {"scaling_slope": float(slope),
            "scaling_medians": dict(zip(map(str, ns), med.tolist())),
            "scaling_q1": dict(zip(map(str, ns), q1.tolist())),
            "scaling_q3": dict(zip(map(str, ns), q3.tolist()))}


def full_trajectory(X, y, beta0, bhat, beta_init, alpha_bar, iterations=100,
                    tau=.5, sigma=.1):
    beta = beta_init.copy()
    fhat = loss(X, y, bhat)
    rows = []
    for k in range(iterations + 1):
        f = loss(X, y, beta)
        residuals = y-X@beta
        rows.append([k, f-fhat, np.linalg.norm(beta-bhat),
                     np.linalg.norm(beta-beta0), np.nan,
                     np.sum(np.abs(residuals) <= 1e-8), np.min(np.abs(residuals))])
        if k == iterations:
            break
        g = subgradient(X, y, beta); gn = np.linalg.norm(g)
        alpha = alpha_bar
        while loss(X, y, beta-alpha*g) > f-sigma*alpha*gn**2:
            alpha *= tau
            if alpha < 2.0**-40:
                break
        rows[-1][4] = alpha
        beta -= alpha*g
    return np.asarray(rows)


def experiment_geometry_and_convergence():
    n, d = 8000, 10
    X, y, beta0 = generate(n, d, SEED + 7)
    bhat, lp_time = exact_lad(X, y)
    fhat = loss(X, y, bhat)
    rng = np.random.default_rng(SEED + 8)
    dirs = rng.normal(size=(40, d)); dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    scale = np.sqrt(d/n)
    radii = scale * np.logspace(-1, 1.7, 30)
    ratios = []
    for r in radii:
        gaps = np.array([loss(X, y, bhat + r*u) - fhat for u in dirs])
        ratios.append(gaps / r**2)
    ratios = np.asarray(ratios)
    plt.figure(figsize=(5.2, 3.8))
    plt.semilogx(radii/scale, np.median(ratios, axis=1), label="median direction")
    plt.fill_between(radii/scale, np.quantile(ratios, .1, axis=1),
                     np.quantile(ratios, .9, axis=1), alpha=.25, label="10--90%")
    plt.axvline(1, color="k", ls="--", lw=1, label=r"$\sqrt{d/n}$")
    plt.xlabel(r"radius / $\sqrt{d/n}$")
    plt.ylabel(r"$(L_n(\hat\beta+ru)-L_n(\hat\beta))/r^2$")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT / "quadratic_growth.pdf")
    plt.close()

    init_dir = rng.normal(size=d); init_dir /= np.linalg.norm(init_dir)
    beta_init = beta0 + 1.0 * init_dir
    threshold = 1.5 * scale
    target = lambda b, f: np.linalg.norm(b-bhat) <= threshold
    beta_end, hist, elapsed = armijo(X, y, beta_init, alpha_bar=0.25, target=target)

    # Continue well past the statistical stopping time to separate optimization
    # error from true parameter error.
    long_hist = full_trajectory(X, y, beta0, bhat, beta_init, .25, iterations=100)
    floor = np.linalg.norm(bhat-beta0)
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    ax[0].semilogy(long_hist[:,0], np.maximum(long_hist[:,1], 1e-14))
    ax[0].axvline(len(hist)-1, color="k", ls="--", label="statistical stop")
    ax[0].set(xlabel="iteration", ylabel="objective gap")
    ax[0].legend()
    ax[1].semilogy(long_hist[:,0], long_hist[:,2], label=r"$\|\beta_k-\hat\beta\|$")
    ax[1].semilogy(long_hist[:,0], long_hist[:,3], label=r"$\|\beta_k-\beta_0\|$")
    ax[1].axhline(floor, color="k", ls="--", label=r"$\|\hat\beta-\beta_0\|$")
    ax[1].axvline(len(hist)-1, color="grey", ls=":")
    ax[1].set(xlabel="iteration", ylabel="parameter error")
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "post_floor_trajectory.pdf"); plt.close(fig)

    # Deliberately aggressive trial steps force backtracking to engage.
    aggressive = {}
    plt.figure(figsize=(5.2, 3.8))
    for abar in [.25, 1., 2., 5., 10.]:
        tr = full_trajectory(X, y, beta0, bhat, beta_init, abar, iterations=30)
        steps = tr[:-1,4]
        hit = np.flatnonzero(tr[:,2] <= threshold)
        stop = int(hit[0]) if len(hit) else len(steps)
        pre = steps[:max(stop, 1)]
        aggressive[str(abar)] = {"minimum_above_floor": float(np.min(pre)),
                                 "median_above_floor": float(np.median(pre)),
                                 "first": float(steps[0]),
                                 "statistical_stop_iteration": stop,
                                 "last_after_30": float(steps[-1])}
        plt.step(np.arange(len(steps)), steps, where="post", label=fr"$\alpha_{{\rm tr}}={abar:g}$")
    plt.yscale("log", base=2); plt.xlabel("iteration"); plt.ylabel("accepted step")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT / "aggressive_armijo.pdf")
    plt.close()

    gaps = np.maximum(hist[:, 1] - fhat, 1e-14)
    valid = np.where(gaps > 2*scale**2)[0]
    fit_slope = np.polyfit(valid, np.log(gaps[valid]), 1)[0] if len(valid) >= 3 else np.nan
    accepted = hist[:, 3][np.isfinite(hist[:, 3])]
    plt.figure(figsize=(5.2, 3.8))
    plt.semilogy(hist[:, 0], gaps, "o-", ms=3, label="objective gap")
    plt.axhline(2*scale**2, color="k", ls="--", label="statistical-scale gap")
    plt.xlabel("iteration"); plt.ylabel(r"$L_n(\beta_k)-L_n(\hat\beta)$")
    plt.legend(); plt.tight_layout(); plt.savefig(OUT / "geometric_convergence.pdf")
    plt.close()
    return {"geometry_n": n, "geometry_d": d, "lp_time": lp_time,
            "iterations_to_floor": int(len(hist)-1), "log_gap_slope": float(fit_slope),
            "contraction_estimate": float(np.exp(fit_slope)),
            "minimum_accepted_step": float(np.min(accepted)),
            "median_accepted_step": float(np.median(accepted)),
            "final_distance_to_hat": float(np.linalg.norm(beta_end-bhat)),
            "statistical_threshold": float(threshold), "armijo_time": elapsed,
            "qg_ratio_large_radius_median": float(np.median(ratios[-5:])),
            "intrinsic_statistical_error": float(floor),
            "true_error_at_statistical_stop": float(long_hist[len(hist)-1,3]),
            "true_error_after_100_iterations": float(long_hist[-1,3]),
            "optimization_error_after_100_iterations": float(long_hist[-1,2]),
            "zero_residuals_at_statistical_stop": int(long_hist[len(hist)-1,5]),
            "zero_residuals_after_100_iterations": int(long_hist[-1,5]),
            "zero_residuals_at_exact_lp": int(np.sum(np.abs(y-X@bhat) <= 1e-8)),
            "aggressive_steps": aggressive}


def experiment_pilot_initialization():
    rows = []
    d, n_main = 10, 3000
    ratios = [3, 5, 10, 20, 40]
    for rep in range(10):
        X, y, beta0 = generate(n_main, d, SEED + 50000 + rep)
        bhat, _ = exact_lad(X, y)
        for ratio in ratios:
            m = ratio*d
            Xp, yp, _ = generate(m, d, SEED + 60000 + 100*rep + ratio,
                                 beta0=beta0)
            bpilot, _ = exact_lad(Xp, yp)
            rows.append(dict(rep=rep, ratio=ratio, m=m,
                             pilot_true_distance=np.linalg.norm(bpilot-beta0),
                             pilot_full_distance=np.linalg.norm(bpilot-bhat),
                             within_half=int(np.linalg.norm(bpilot-bhat) <= .5)))
    with (OUT / "pilot_initialization.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    med = [np.median([r["pilot_full_distance"] for r in rows if r["ratio"]==q]) for q in ratios]
    q1 = [np.quantile([r["pilot_full_distance"] for r in rows if r["ratio"]==q],.25) for q in ratios]
    q3 = [np.quantile([r["pilot_full_distance"] for r in rows if r["ratio"]==q],.75) for q in ratios]
    success = [np.mean([r["within_half"] for r in rows if r["ratio"]==q]) for q in ratios]
    fig,ax=plt.subplots(1,2,figsize=(9.0,3.5))
    ax[0].plot(ratios,med,"o-"); ax[0].fill_between(ratios,q1,q3,alpha=.2)
    ax[0].axhline(.5,color="k",ls="--",label="candidate fixed basin")
    ax[0].set(xlabel="pilot sample ratio m/d",ylabel=r"$\|\widetilde\beta_m-\widehat\beta_n\|$")
    ax[0].legend(fontsize=8)
    ax[1].plot(ratios,success,"o-"); ax[1].set_ylim(-.05,1.05)
    ax[1].set(xlabel="pilot sample ratio m/d",ylabel="fraction within radius 0.5")
    fig.tight_layout(); fig.savefig(OUT/"pilot_initialization.pdf"); plt.close(fig)
    return {str(q):{"median_distance":float(m),"success_radius_half":float(s)}
            for q,m,s in zip(ratios,med,success)}


def experiment_dimension_growth():
    rows=[]; n=3000
    for d in [5,10,20,40,80]:
        for rep in range(5):
            X,y,beta0=generate(n,d,SEED+70000+100*d+rep)
            bhat,_=exact_lad(X,y)
            rng=np.random.default_rng(SEED+80000+100*d+rep)
            u=rng.normal(size=d); u/=np.linalg.norm(u)
            beta_init=beta0+u
            threshold=1.5*np.sqrt(d/n)
            target=lambda b,f,bh=bhat,th=threshold: np.linalg.norm(b-bh)<=th
            bend,hist,elapsed=armijo(X,y,beta_init,alpha_bar=.25,target=target)
            steps=hist[:,3][np.isfinite(hist[:,3])]
            rows.append(dict(d=d,rep=rep,iterations=len(hist)-1,
                             min_step=np.min(steps),estimation_error=np.linalg.norm(bhat-beta0),
                             final_true_error=np.linalg.norm(bend-beta0),time=elapsed))
    with (OUT/"dimension_growth.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    ds=[5,10,20,40,80]
    it=[np.median([r["iterations"] for r in rows if r["d"]==d]) for d in ds]
    err=[np.median([r["final_true_error"] for r in rows if r["d"]==d]) for d in ds]
    fig,ax=plt.subplots(1,2,figsize=(9.0,3.5))
    ax[0].plot(ds,it,"o-"); ax[0].set(xlabel="dimension d",ylabel="median iterations")
    ax[1].plot(ds,err,"o-",label="measured")
    ax[1].plot(ds,[np.sqrt(d/n) for d in ds],"--",label=r"$\sqrt{d/n}$")
    ax[1].set(xlabel="dimension d",ylabel="median final true error"); ax[1].legend()
    fig.tight_layout(); fig.savefig(OUT/"dimension_growth.pdf"); plt.close(fig)
    return {str(d):{"median_iterations":float(i),"median_final_error":float(e)}
            for d,i,e in zip(ds,it,err)}


def experiment_smoothed_baseline():
    """Unsmoothed LAD versus logistic-kernel convolution smoothing.

    The default bandwidth follows He et al.: ((d + log n) / n)^(2/5).
    Both methods use the same full-batch Armijo implementation and trial step.
    """
    rows = []
    n, d, reps = 4000, 10, 10
    methods = [("unsmoothed", None), ("0.5h_default", 0.5),
               ("h_default", 1.0), ("2h_default", 2.0)]
    for noise in ["laplace", "asymmetric"]:
        for rep in range(reps):
            X, y, beta0 = generate(n, d, SEED + 70000 + 1000*rep + len(noise), noise)
            bhat, _ = exact_lad(X, y)
            rng = np.random.default_rng(SEED + 71000 + rep)
            u = rng.normal(size=d); u /= np.linalg.norm(u)
            beta_init = beta0 + u
            rho = np.sqrt(d/n)
            threshold = 1.5*rho
            target = lambda b, f, bh=bhat, th=threshold: np.linalg.norm(b-bh) <= th
            h_default = ((d + np.log(n))/n)**0.4
            for method, mult in methods:
                if mult is None:
                    bend, hist, elapsed = armijo(
                        X, y, beta_init.copy(), max_iter=100,
                        alpha_bar=0.25, target=target)
                    bandwidth = 0.0
                else:
                    bandwidth = mult*h_default
                    bend, hist, elapsed = smoothed_armijo(
                        X, y, beta_init.copy(), bandwidth, max_iter=100,
                        alpha_bar=0.25, target=target)
                reached = np.linalg.norm(bend-bhat) <= threshold
                steps = hist[:,3][np.isfinite(hist[:,3])]
                rows.append(dict(
                    noise=noise, rep=rep, method=method,
                    bandwidth=bandwidth, reached=int(reached),
                    iterations=len(hist)-1 if reached else len(hist),
                    min_step=float(np.min(steps)) if len(steps) else np.nan,
                    final_distance_to_lad=np.linalg.norm(bend-bhat),
                    final_true_error=np.linalg.norm(bend-beta0),
                    final_lad_gap=loss(X,y,bend)-loss(X,y,bhat),
                    time=elapsed))
    with (OUT/"smoothed_baseline.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    labels = [m[0] for m in methods]
    display = ["unsmoothed", r"$0.5h_{de}$", r"$h_{de}$", r"$2h_{de}$"]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.7))
    x = np.arange(len(labels)); width = 0.36
    summary = {}
    for j, noise in enumerate(["laplace", "asymmetric"]):
        subset = [r for r in rows if r["noise"] == noise]
        success = [np.mean([r["reached"] for r in subset if r["method"] == m])
                   for m in labels]
        error = [np.median([r["final_true_error"] for r in subset if r["method"] == m])
                 for m in labels]
        ax[0].bar(x+(j-.5)*width, success, width, label=noise)
        ax[1].plot(x, error, "o-", label=noise)
        for m, s, e in zip(labels, success, error):
            vals = [r for r in subset if r["method"] == m]
            reached_vals = [r for r in vals if r["reached"]]
            summary[f"{noise}:{m}"] = {
                "success_fraction": float(s),
                "median_iterations_if_reached": (float(np.median(
                    [r["iterations"] for r in reached_vals])) if reached_vals else None),
                "median_true_error": float(e),
                "median_time": float(np.median([r["time"] for r in vals]))}
    ax[0].set(xticks=x, xticklabels=display, ylim=(0,1.08),
              ylabel="fraction reaching LAD statistical ball")
    ax[1].set(xticks=x, xticklabels=display, ylabel="median final true error")
    for a in ax: a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/"smoothed_baseline.pdf"); plt.close(fig)
    return summary


def experiment_noise_robustness():
    rows = []
    n, d = 4000, 10
    for noise in ["gaussian", "laplace", "student", "asymmetric"]:
        for rep in range(5):
            X, y, beta0 = generate(n, d, SEED + 100*rep + len(noise), noise)
            bhat, _ = exact_lad(X, y)
            rng = np.random.default_rng(SEED + rep)
            u = rng.normal(size=d); u /= np.linalg.norm(u)
            beta_init = beta0 + 1.0*u
            threshold = 1.5*np.sqrt(d/n)
            target = lambda b, f, bh=bhat, th=threshold: np.linalg.norm(b-bh) <= th
            bend, hist, elapsed = armijo(X, y, beta_init, alpha_bar=0.25, target=target)
            steps = hist[:,3][np.isfinite(hist[:,3])]
            rows.append(dict(noise=noise, rep=rep, iterations=len(hist)-1,
                             min_step=np.min(steps), median_step=np.median(steps),
                             final_true_error=np.linalg.norm(bend-beta0), time=elapsed))
    with (OUT / "noise_robustness.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    return {noise: {"median_iterations": float(np.median([r["iterations"] for r in rows if r["noise"]==noise])),
                    "median_min_step": float(np.median([r["min_step"] for r in rows if r["noise"]==noise]))}
            for noise in ["gaussian", "laplace", "student", "asymmetric"]}


if __name__ == "__main__":
    summary = {}
    summary.update(experiment_scaling())
    summary.update(experiment_geometry_and_convergence())
    summary["noise"] = experiment_noise_robustness()
    summary["pilot_initialization"] = experiment_pilot_initialization()
    summary["dimension_growth"] = experiment_dimension_growth()
    summary["smoothed_baseline"] = experiment_smoothed_baseline()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
