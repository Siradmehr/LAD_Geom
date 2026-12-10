"""Additional experiments: computable score-norm stopping and an intercept design.

Run after (or alongside) experiments_lad.py; reuses its data generator and solvers.
"""
from pathlib import Path
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt

from experiments_lad import (generate, loss, subgradient, exact_lad,
                             logistic_convolution_gradient, smoothed_armijo)

OUT = Path("output/lad/experiments")
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261209
NOISES = ["gaussian", "laplace", "student", "asymmetric", "cauchy"]


def armijo_score_stop(X, y, beta, threshold, max_iter=500, alpha_bar=0.25,
                      tau=0.5, sigma=0.1):
    """Signed-subgradient Armijo descent stopped by ||g_n(beta)|| <= threshold."""
    for k in range(max_iter):
        f = loss(X, y, beta)
        g = subgradient(X, y, beta)
        gn = np.linalg.norm(g)
        if gn <= threshold:
            return beta, k, True
        alpha = alpha_bar
        while loss(X, y, beta - alpha * g) > f - sigma * alpha * gn**2:
            alpha *= tau
            if alpha < 2.0**-40:
                break
        beta = beta - alpha * g
    return beta, max_iter, False


def experiment_score_stopping():
    """Stop when ||g_n|| <= kappa * sqrt(tr(Sigma_hat)/n).

    Heuristic calibration: g_n(beta_0) = -n^{-1} sum X_i sign(eps_i) has covariance
    Sigma/n, so sqrt(tr(Sigma_hat)/n) is the typical size of the score at the truth.
    Near beta_hat, beta - beta_hat ~ (2 f(0) Sigma)^{-1} g_n(beta), while
    beta_hat - beta_0 ~ -(2 f(0) Sigma)^{-1} g_n(beta_0), so kappa measures the
    optimization error in units of the statistical error, independently of f(0).
    """
    rows = []
    d = 10
    kappas = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    for n in [1000, 4000, 16000]:
        for noise in NOISES:
            for rep in range(10):
                seed = SEED + 1000 * n + 100 * rep + len(noise)
                X, y, beta0 = generate(n, d, seed, noise)
                bhat, _ = exact_lad(X, y)
                stat_err = np.linalg.norm(bhat - beta0)
                scale = np.sqrt(np.mean(np.sum(X**2, axis=1)) / n)
                rng = np.random.default_rng(seed + 7)
                u = rng.normal(size=d); u /= np.linalg.norm(u)
                for kappa in kappas:
                    bS, iters, stopped = armijo_score_stop(
                        X, y, beta0 + u, kappa * scale)
                    rows.append(dict(
                        n=n, noise=noise, rep=rep, kappa=kappa,
                        iterations=iters, stopped=int(stopped),
                        opt_error=np.linalg.norm(bS - bhat),
                        stat_error=stat_err,
                        true_error=np.linalg.norm(bS - beta0),
                        sqrt_d_over_n=np.sqrt(d / n)))
    with (OUT / "score_stopping.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

    summary = {}
    for n in [1000, 4000, 16000]:
        for kappa in kappas:
            sel = [r for r in rows if r["n"] == n and r["kappa"] == kappa]
            summary[f"n={n},kappa={kappa}"] = dict(
                stopped_fraction=float(np.mean([r["stopped"] for r in sel])),
                median_iterations=float(np.median([r["iterations"] for r in sel])),
                max_iterations=int(np.max([r["iterations"] for r in sel])),
                median_opt_over_stat=float(np.median(
                    [r["opt_error"] / r["stat_error"] for r in sel])),
                q90_opt_over_stat=float(np.quantile(
                    [r["opt_error"] / r["stat_error"] for r in sel], 0.9)),
                median_true_over_stat=float(np.median(
                    [r["true_error"] / r["stat_error"] for r in sel])))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for kappa, marker in zip(kappas, ["o", "s", "^", "v", "D", "x"]):
        med_it = [summary[f"n={n},kappa={kappa}"]["median_iterations"] for n in [1000, 4000, 16000]]
        med_r = [summary[f"n={n},kappa={kappa}"]["median_opt_over_stat"] for n in [1000, 4000, 16000]]
        ax[0].semilogx([1000, 4000, 16000], med_it, marker=marker, label=fr"$\kappa={kappa}$")
        ax[1].semilogx([1000, 4000, 16000], med_r, marker=marker, label=fr"$\kappa={kappa}$")
    ax[0].set_xlabel("sample size $n$"); ax[0].set_ylabel("median iterations")
    ax[1].set_xlabel("sample size $n$")
    ax[1].set_ylabel(r"median $\|\beta_S-\widehat\beta\|/\|\widehat\beta-\beta_0\|$")
    for a in ax: a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "score_stopping.pdf"); plt.close(fig)
    return summary


def generate_intercept(n, d, seed, shift):
    """Intercept plus clipped-Gaussian design; noise Exp(1) - shift."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, d - 1))
    norms = np.linalg.norm(Z, axis=1)
    Z *= np.minimum(1.0, (2.5 * np.sqrt(d - 1)) / np.maximum(norms, 1e-12))[:, None]
    X = np.c_[np.ones(n), Z]
    beta0 = rng.normal(size=d); beta0 /= np.linalg.norm(beta0)
    eps = rng.exponential(size=n) - shift
    return X, X @ beta0 + eps, beta0


def experiment_intercept():
    """Asymmetric noise with an intercept, where the median restriction matters.

    With a symmetric design and no intercept, a location shift of the noise does
    not move the population LAD minimizer, so the median-zero condition is not
    tested. With an intercept it is: Exp(1)-log 2 has median zero, while
    Exp(1)-1 has mean zero and median log 2 - 1.
    """
    rows = []
    n, d = 4000, 10
    for label, shift in [("median_zero", np.log(2.0)), ("mean_zero", 1.0)]:
        for rep in range(10):
            seed = SEED + 50000 + 100 * rep + (0 if label == "median_zero" else 1)
            X, y, beta0 = generate_intercept(n, d, seed, shift)
            bhat, _ = exact_lad(X, y)
            scale = np.sqrt(np.mean(np.sum(X**2, axis=1)) / n)
            rng = np.random.default_rng(seed + 7)
            u = rng.normal(size=d); u /= np.linalg.norm(u)
            bS, iters, stopped = armijo_score_stop(X, y, beta0 + u, 1.0 * scale)
            rows.append(dict(noise=label, rep=rep, iterations=iters, stopped=int(stopped),
                             intercept_error=bS[0] - beta0[0],
                             slope_error=np.linalg.norm(bS[1:] - beta0[1:]),
                             true_error=np.linalg.norm(bS - beta0),
                             stat_error=np.linalg.norm(bhat - beta0)))
    with (OUT / "intercept_design.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    out = {}
    for label in ["median_zero", "mean_zero"]:
        sel = [r for r in rows if r["noise"] == label]
        out[label] = dict(
            stopped_fraction=float(np.mean([r["stopped"] for r in sel])),
            median_iterations=float(np.median([r["iterations"] for r in sel])),
            median_intercept_error=float(np.median([r["intercept_error"] for r in sel])),
            median_slope_error=float(np.median([r["slope_error"] for r in sel])),
            median_true_error=float(np.median([r["true_error"] for r in sel])))
    out["predicted_intercept_shift_mean_zero"] = float(np.log(2.0) - 1.0)
    return out


def experiment_score_trajectories():
    """Score ratio and distance ratio along unstopped trajectories."""
    n, d = 4000, 10
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.6))
    out = {}
    for noise in NOISES:
        seed = SEED + 90000 + len(noise)
        X, y, beta0 = generate(n, d, seed, noise)
        bhat, _ = exact_lad(X, y)
        stat = np.linalg.norm(bhat - beta0)
        scale = np.sqrt(np.mean(np.sum(X**2, axis=1)) / n)
        rng = np.random.default_rng(seed + 7)
        u = rng.normal(size=d); u /= np.linalg.norm(u)
        beta = beta0 + u
        score_ratio, dist_ratio = [], []
        for k in range(41):
            g = subgradient(X, y, beta); gn = np.linalg.norm(g)
            score_ratio.append(gn / scale)
            dist_ratio.append(np.linalg.norm(beta - bhat) / stat)
            f = loss(X, y, beta); alpha = 0.25
            while loss(X, y, beta - alpha * g) > f - 0.1 * alpha * gn**2:
                alpha *= 0.5
                if alpha < 2.0**-40:
                    break
            beta = beta - alpha * g
        ax[0].semilogy(score_ratio, label=noise)
        ax[1].loglog(dist_ratio, score_ratio, ".", ms=4, label=noise)
        out[noise] = dict(score_ratio=[float(v) for v in score_ratio],
                          dist_ratio=[float(v) for v in dist_ratio])
    ax[0].axhline(1, color="k", ls="--", lw=1)
    ax[0].set(xlabel="iteration",
              ylabel=r"$\|g_n(\beta_k)\|/\sqrt{\mathrm{tr}(\widehat\Sigma)/n}$")
    lim = [1e-2, 1e2]
    ax[1].plot(lim, lim, "k--", lw=1)
    ax[1].set(xlabel=r"$\|\beta_k-\widehat\beta\|/\|\widehat\beta-\beta_0\|$",
              ylabel="score ratio")
    for a in ax: a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "score_trajectories.pdf"); plt.close(fig)
    with (OUT / "score_trajectories.json").open("w") as f:
        json.dump(out, f)
    return {k: dict(final_score_ratio=v["score_ratio"][-1],
                    min_score_ratio=float(np.min(v["score_ratio"])))
            for k, v in out.items()}


def experiment_score_dimension():
    """Score stopping with kappa = 1 as the dimension grows at n = 8000."""
    rows = []
    n = 8000
    for d in [5, 10, 20, 40, 80]:
        for noise in NOISES:
            for rep in range(5):
                seed = SEED + 120000 + 1000 * d + 100 * rep + len(noise)
                X, y, beta0 = generate(n, d, seed, noise)
                bhat, _ = exact_lad(X, y)
                scale = np.sqrt(np.mean(np.sum(X**2, axis=1)) / n)
                rng = np.random.default_rng(seed + 7)
                u = rng.normal(size=d); u /= np.linalg.norm(u)
                bS, iters, stopped = armijo_score_stop(X, y, beta0 + u, scale)
                rows.append(dict(d=d, noise=noise, rep=rep, iterations=iters,
                                 stopped=int(stopped),
                                 opt_over_stat=np.linalg.norm(bS - bhat) / np.linalg.norm(bhat - beta0)))
    with (OUT / "score_dimension.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    return {str(d): dict(
        stopped_fraction=float(np.mean([r["stopped"] for r in rows if r["d"] == d])),
        median_iterations=float(np.median([r["iterations"] for r in rows if r["d"] == d])),
        median_opt_over_stat=float(np.median([r["opt_over_stat"] for r in rows if r["d"] == d])),
        q90_opt_over_stat=float(np.quantile([r["opt_over_stat"] for r in rows if r["d"] == d], .9)))
        for d in [5, 10, 20, 40, 80]}


def experiment_certify_any_algorithm():
    """Corollary: check the outputs of several unrelated algorithms a posteriori.

    Score-only certificate (kappa = 1): ||g_n(beta)|| <= sqrt(tr(Sigma_hat)/n),
    and the whitened variant ||Sigma_hat^{-1/2} g_n(beta)|| <= sqrt(d/n). The pilot
    only initializes the iterative methods; the LP solution is used only to judge
    the verdict.
    """
    try:
        from conquer.linear import low_dim
    except ImportError:          # conquer (github.com/WenxinZhou/conquer) is optional
        low_dim = None
    n, d = 4000, 10
    rows = []
    for noise in NOISES:
        for rep in range(10):
            seed = SEED + 200000 + 100 * rep + len(noise)
            X, y, beta0 = generate(n, d, seed, noise)
            bhat, _ = exact_lad(X, y)
            stat = np.linalg.norm(bhat - beta0)
            scale = np.sqrt(np.mean(np.sum(X**2, axis=1)) / n)
            Xp, yp, _ = generate(20 * d, d, seed + 1, noise, beta0=beta0)
            pilot, _ = exact_lad(Xp, yp)
            rng = np.random.default_rng(seed + 2)
            outputs = {}
            # (a) our Armijo method, 30 iterations, no stopping rule
            outputs["Armijo (30 it.)"] = armijo_score_stop(X, y, pilot.copy(), -1.0, max_iter=30)[0]
            # (b) normalized subgradient with diminishing steps, last iterate
            b = pilot.copy()
            for k in range(200):
                g = subgradient(X, y, b); b = b - 0.2 / np.sqrt(k + 1) * g / max(np.linalg.norm(g), 1e-12)
            outputs["diminishing-step subgradient (200 it.)"] = b
            # (c) minibatch SGD, two epochs, batch 64
            b = pilot.copy(); t = 0
            for epoch in range(2):
                perm = rng.permutation(n)
                for start in range(0, n, 64):
                    idx = perm[start:start + 64]; t += 1
                    g = subgradient(X[idx], y[idx], b); b = b - 0.5 / np.sqrt(t) * g
            outputs["minibatch SGD (2 epochs)"] = b
            # (d) logistic-convolution smoothing with Armijo, default bandwidth
            h = ((d + np.log(n)) / n) ** 0.4
            outputs["smoothed Armijo, $h_{\\rm de}$ (50 it.)"] = smoothed_armijo(X, y, pilot.copy(), h, max_iter=50, alpha_bar=0.25)[0]
            # (e) conquer with Barzilai-Borwein steps, if installed
            if low_dim is not None:
                outputs["conquer (BB)"] = low_dim(X, y, intercept=False).fit(tau=0.5)["beta"]
            # (f) a deliberately poor output: SGD after 10 minibatches
            b = pilot.copy()
            for t in range(1, 11):
                idx = rng.choice(n, 64, replace=False)
                g = subgradient(X[idx], y[idx], b); b = b - 0.5 / np.sqrt(t) * g
            outputs["SGD, 10 minibatches"] = b
            W = np.linalg.inv(np.linalg.cholesky(X.T @ X / n))   # W W' = Sigma_hat^{-1}
            for name, b in outputs.items():
                g = subgradient(X, y, b)
                passed = np.linalg.norm(g) <= scale
                passed_w = np.linalg.norm(W @ g) <= np.sqrt(d / n)
                rows.append(dict(method=name, noise=noise, rep=rep, certified=int(passed),
                                 certified_whitened=int(passed_w),
                                 opt_over_stat=np.linalg.norm(b - bhat) / stat,
                                 true_over_stat=np.linalg.norm(b - beta0) / stat,
                                 score_ratio=np.linalg.norm(subgradient(X, y, b)) / scale))
    with (OUT / "certify_any.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    out = {}
    for name in dict.fromkeys(r["method"] for r in rows):
        sel = [r for r in rows if r["method"] == name]
        cert = [r for r in sel if r["certified"]]
        out[name] = dict(certified_fraction=float(np.mean([r["certified"] for r in sel])),
                         certified_whitened_fraction=float(np.mean([r["certified_whitened"] for r in sel])),
                         median_score_ratio=float(np.median([r["score_ratio"] for r in sel])),
                         median_opt_over_stat=float(np.median([r["opt_over_stat"] for r in sel])),
                         max_opt_over_stat_if_certified=(float(np.max([r["opt_over_stat"] for r in cert])) if cert else None),
                         median_true_over_stat=float(np.median([r["true_over_stat"] for r in sel])))
    return out


def generate_anisotropic(n, d, seed, noise, eigs):
    """Clipped Gaussian in whitened coordinates, then scaled by sqrt(eigs)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, d))
    norms = np.linalg.norm(Z, axis=1)
    Z *= np.minimum(1.0, (2.5 * np.sqrt(d)) / np.maximum(norms, 1e-12))[:, None]
    X = Z * np.sqrt(eigs)[None, :]
    beta0 = rng.normal(size=d); beta0 /= np.linalg.norm(beta0)
    eps = {"laplace": lambda: rng.laplace(size=n), "gaussian": lambda: rng.normal(size=n),
           "student": lambda: rng.standard_t(3, size=n) / np.sqrt(3),
           "asymmetric": lambda: rng.exponential(size=n) - np.log(2.0),
           "cauchy": lambda: rng.standard_cauchy(size=n)}[noise]()
    return X, X @ beta0 + eps, beta0


def experiment_anisotropic():
    """Score calibration when Sigma is ill conditioned (eigenvalues 0.1 to 10).

    Part 1: perturb beta_hat by c times the statistical error along the smallest-
    and largest-eigenvalue directions and record both score ratios.
    Part 2: run Armijo with the plain and whitened stopping rules (kappa = 1).
    """
    n, d = 4000, 10
    eigs = np.logspace(-1, 1, d)
    probe, runs = [], []
    for noise in NOISES:
        for rep in range(10):
            seed = SEED + 300000 + 100 * rep + len(noise)
            X, y, beta0 = generate_anisotropic(n, d, seed, noise, eigs)
            bhat, _ = exact_lad(X, y)
            stat = np.linalg.norm(bhat - beta0)
            S = X.T @ X / n
            W = np.linalg.inv(np.linalg.cholesky(S))
            scale = np.sqrt(np.trace(S) / n)
            for direction, j in [("smallest", 0), ("largest", d - 1)]:
                e = np.zeros(d); e[j] = 1.0
                for c in [0.5, 1.0, 2.0, 4.0]:
                    b = bhat + c * stat * e
                    g = subgradient(X, y, b)
                    probe.append(dict(noise=noise, rep=rep, direction=direction, c=c,
                                      plain_ratio=np.linalg.norm(g) / scale,
                                      whitened_ratio=np.linalg.norm(W @ g) / np.sqrt(d / n)))
            rng = np.random.default_rng(seed + 7)
            u = rng.normal(size=d); u /= np.linalg.norm(u)
            for rule in ["plain", "whitened"]:
                b = beta0 + u
                for k in range(2000):
                    g = subgradient(X, y, b); gn = np.linalg.norm(g)
                    stat_now = gn / scale if rule == "plain" else np.linalg.norm(W @ g) / np.sqrt(d / n)
                    if stat_now <= 1.0:
                        break
                    f = loss(X, y, b); alpha = 0.25
                    while loss(X, y, b - alpha * g) > f - 0.1 * alpha * gn**2:
                        alpha *= 0.5
                        if alpha < 2.0**-40:
                            break
                    b = b - alpha * g
                Ls = np.linalg.cholesky(S)
                runs.append(dict(noise=noise, rep=rep, rule=rule, iterations=k, stopped=int(k < 1999),
                                 opt_over_stat=np.linalg.norm(b - bhat) / stat,
                                 opt_over_stat_sigma=np.linalg.norm(Ls.T @ (b - bhat)) / np.linalg.norm(Ls.T @ (bhat - beta0))))
    for name, rows in [("anisotropic_probe", probe), ("anisotropic_runs", runs)]:
        with (OUT / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    out = {"probe": {}, "runs": {}}
    for direction in ["smallest", "largest"]:
        for c in [0.5, 1.0, 2.0, 4.0]:
            sel = [r for r in probe if r["direction"] == direction and r["c"] == c]
            out["probe"][f"{direction},c={c}"] = dict(
                median_plain_ratio=float(np.median([r["plain_ratio"] for r in sel])),
                median_whitened_ratio=float(np.median([r["whitened_ratio"] for r in sel])))
    for rule in ["plain", "whitened"]:
        sel = [r for r in runs if r["rule"] == rule]
        out["runs"][rule] = dict(
            stopped_fraction=float(np.mean([r["stopped"] for r in sel])),
            median_iterations=float(np.median([r["iterations"] for r in sel])),
            median_opt_over_stat=float(np.median([r["opt_over_stat"] for r in sel])),
            q90_opt_over_stat=float(np.quantile([r["opt_over_stat"] for r in sel], .9)),
            median_opt_over_stat_sigma=float(np.median([r["opt_over_stat_sigma"] for r in sel])),
            q90_opt_over_stat_sigma=float(np.quantile([r["opt_over_stat_sigma"] for r in sel], .9)))
    return out


def experiment_smoothing_intercept():
    """Smoothed vs unsmoothed LAD with an intercept, where smoothing bias can act.

    With a symmetric design and no intercept, E[X] = 0 and eps independent of X
    make beta_0 the exact population minimizer of the smoothed loss, so the
    no-intercept comparison cannot show smoothing bias. Here X contains an
    intercept and the noise is Exp(1) - log 2 (median zero, asymmetric), so the
    smoothed population minimizer differs from beta_0 in the intercept.
    Each method runs 300 Armijo iterations from beta_0 + u, so that it is close
    to the minimizer of its own objective.
    """
    n, d = 4000, 10
    rows = []
    for rep in range(10):
        seed = SEED + 400000 + rep
        X, y, beta0 = generate_intercept(n, d, seed, np.log(2.0))
        bhat, _ = exact_lad(X, y)
        stat = np.linalg.norm(bhat - beta0)
        rng = np.random.default_rng(seed + 7)
        u = rng.normal(size=d); u /= np.linalg.norm(u)
        h_de = ((d + np.log(n)) / n) ** 0.4
        fits = {"unsmoothed": armijo_score_stop(X, y, beta0 + u, -1.0, max_iter=300)[0]}
        for mult in [0.5, 1.0, 2.0, 4.0]:
            fits[f"{mult}h"] = smoothed_armijo(X, y, beta0 + u, mult * h_de, max_iter=300, alpha_bar=0.25)[0]
        for name, b in fits.items():
            rows.append(dict(rep=rep, method=name, intercept_error=b[0] - beta0[0],
                             slope_error=np.linalg.norm(b[1:] - beta0[1:]),
                             dist_to_lad_over_stat=np.linalg.norm(b - bhat) / stat,
                             true_error=np.linalg.norm(b - beta0)))
    with (OUT / "smoothing_intercept.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    out = {"h_de": float(((d + np.log(n)) / n) ** 0.4)}
    for name in dict.fromkeys(r["method"] for r in rows):
        sel = [r for r in rows if r["method"] == name]
        out[name] = dict(mean_intercept_error=float(np.mean([r["intercept_error"] for r in sel])),
                         se_intercept_error=float(np.std([r["intercept_error"] for r in sel], ddof=1) / np.sqrt(len(sel))),
                         median_slope_error=float(np.median([r["slope_error"] for r in sel])),
                         median_dist_to_lad_over_stat=float(np.median([r["dist_to_lad_over_stat"] for r in sel])),
                         median_true_error=float(np.median([r["true_error"] for r in sel])))
    return out


if __name__ == "__main__":
    summary = {"score_stopping": experiment_score_stopping(),
               "score_trajectories": experiment_score_trajectories(),
               "score_dimension": experiment_score_dimension(),
               "intercept_design": experiment_intercept(),
               "certify_any_algorithm": experiment_certify_any_algorithm(),
               "anisotropic": experiment_anisotropic(),
               "smoothing_intercept": experiment_smoothing_intercept()}
    (OUT / "summary_extra.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
