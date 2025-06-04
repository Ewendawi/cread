import pandas as pd
import numpy as np
import os
import bambi as bmb
import arviz as az
import matplotlib.pyplot as plt
import json
import platform
import scipy.stats as stats

def load_and_preprocess(file_path):
    """Load data and prepare columns for mediation analysis.

    Notes:
    - We only create mediators if the source columns exist. Missing required columns raises.
    - `critical_coverage` is a bounded [0,1] variable; we use a logit transform with epsilon.
    - Controls are z-scored (missing filled with mean) to keep rows while stabilizing estimation.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} not found")

    df = pd.read_csv(file_path)

    # ---- Required columns sanity checks ----
    required = ["difficulty", "is_correct", "participant_id", "paragraph_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # 1) Treatment mapping
    if not set(df["difficulty"].dropna().unique()).issuperset({"Ele", "Adv"}):
        # Be permissive but explicit if values differ
        pass
    df["difficulty_bin"] = df["difficulty"].map({"Ele": 1, "Adv": 0})

    if df["difficulty_bin"].isna().any():
        bad = df.loc[df["difficulty_bin"].isna(), "difficulty"].unique().tolist()
        raise ValueError(f"Unmapped difficulty values found: {bad}")

    # 2) Regime mapping
    if "regime" not in df.columns:
        if "is_hunting" in df.columns:
            df["regime"] = df["is_hunting"].map({True: "Hunting", False: "Gathering", 1: "Hunting", 0: "Gathering"})
        else:
            raise ValueError("Missing `regime` column and no `is_hunting` fallback found.")

    # Normalize regime labels
    df["regime"] = df["regime"].astype(str)
    df.loc[df["regime"].str.lower().str.contains("hunt"), "regime"] = "Hunting"
    df.loc[df["regime"].str.lower().str.contains("gather"), "regime"] = "Gathering"

    # 3) Mediators
    # Load: total_reading_time (preferred) or total_time (fallback)
    if "total_reading_time" in df.columns:
        df["log_total_time"] = np.log1p(df["total_reading_time"].astype(float))
    elif "total_time" in df.columns:
        df["log_total_time"] = np.log1p(df["total_time"].astype(float))
    else:
        raise ValueError("Missing required time column: expected `total_reading_time` or `total_time`.")

    # Evidence: critical_coverage in [0,1] -> logit transform with epsilon
    if "critical_coverage" in df.columns:
        eps = 1e-4
        x = df["critical_coverage"].astype(float).clip(eps, 1 - eps)
        df["logit_critical_coverage"] = np.log(x / (1 - x))
    else:
        raise ValueError("Missing required mediator column: `critical_coverage`.")

    # 4) Controls (z-score for stability)
    controls = ["LexTALE_score", "mean_surprisal"]
    for col in controls:
        if col in df.columns:
            mean_val = df[col].mean()
            std_val = df[col].std()
            if std_val == 0 or np.isnan(std_val):
                # Degenerate control: keep as 0
                df[f"{col}_z"] = 0.0
            else:
                df[col] = df[col].fillna(mean_val)
                df[f"{col}_z"] = (df[col] - mean_val) / std_val
        else:
            df[f"{col}_z"] = 0.0

    return df

def fit_mediation_models(df, mediator_col, outcome_col="is_correct", regime="Hunting"):
    """Fit both M-model and Y-model for a specific regime and mediator."""
    print(f"\n>>> Analyzing {mediator_col} in {regime} regime...")
    sub_df = df[df['regime'] == regime].copy()
    
    if len(sub_df) == 0:
        print(f"Warning: No data for regime {regime}")
        return None, None
    
    # Mediator Model (M ~ T + X + random)
    m_formula = f"{mediator_col} ~ difficulty_bin + LexTALE_score_z + mean_surprisal_z + (1|participant_id) + (1|paragraph_id)"
    m_model = bmb.Model(m_formula, sub_df)
    
    # Outcome Model (Y ~ T + M + X + random)
    y_formula = f"{outcome_col} ~ difficulty_bin + {mediator_col} + LexTALE_score_z + mean_surprisal_z + (1|participant_id) + (1|paragraph_id)"
    y_model = bmb.Model(y_formula, sub_df, family="bernoulli")
    
    # Selection of multiprocess context for Mac
    mp_ctx = "spawn" if platform.system() == "Darwin" else "fork"
    
    print(f"Fitting Mediator model ({mediator_col})...")
    m_idata = m_model.fit(draws=1000, tune=1000, chains=2, cores=2, mp_ctx=mp_ctx)
    
    print(f"Fitting Outcome model ({outcome_col})...")
    y_idata = y_model.fit(draws=1000, tune=1000, chains=2, cores=2, mp_ctx=mp_ctx)
    
    return (m_model, m_idata), (y_model, y_idata)

def estimate_mediation_effects(m_bundle, y_bundle, mediator_col, outcome_col="is_correct", regime="Hunting", n_draws=500, n_mc=200, hdi_prob=0.94, seed=0):
    """Estimate mediation effects via posterior + Monte Carlo simulation.

    We compute effects on the *probability scale* using a standard counterfactual simulation recipe:
      - Draw parameters from the posterior for M-model and Y-model
      - Simulate M(1) and M(0)
      - Compute p(t, m) = sigmoid(eta_y(t, m))
      - Indirect  = E[p(1, M(1)) - p(1, M(0))]
      - Direct    = E[p(1, M(0)) - p(0, M(0))]
      - Total     = E[p(1, M(1)) - p(0, M(0))]

    This is a population-level estimate (fixed effects; controls at z=0).
    """
    rng = np.random.default_rng(seed)

    m_model, m_idata = m_bundle
    y_model, y_idata = y_bundle

    # Extract posterior draws in a predictable shape
    m_post = az.extract(m_idata, combined=True)
    y_post = az.extract(y_idata, combined=True)

    # Helper: fetch a parameter vector safely
    def get_param(post, name, n):
        if name not in post:
            raise KeyError(f"Posterior is missing parameter `{name}`. Available keys: {list(post.data_vars)}")
        vals = np.asarray(post[name].values)
        # Ensure 1D over samples
        vals = vals.reshape(-1)
        if len(vals) < n:
            n = len(vals)
        return vals[:n]

    # Number of posterior samples we will use
    max_draws = min(n_draws, int(np.asarray(m_post["Intercept"].values).reshape(-1).shape[0]), int(np.asarray(y_post["Intercept"].values).reshape(-1).shape[0]))

    # Mediator model parameters
    m_intercept = get_param(m_post, "Intercept", max_draws)
    m_a = get_param(m_post, "difficulty_bin", max_draws)

    # Bambi typically stores sigma as `sigma` for Gaussian; be defensive
    if "sigma" in m_post:
        m_sigma = get_param(m_post, "sigma", max_draws)
    else:
        # Some versions store as `<response>_sigma`
        alt = f"{mediator_col}_sigma"
        if alt in m_post:
            m_sigma = get_param(m_post, alt, max_draws)
        else:
            raise KeyError(f"Could not find mediator residual sd. Looked for `sigma` or `{alt}`. Keys: {list(m_post.data_vars)}")

    # Outcome model parameters (Bernoulli-logit)
    y_intercept = get_param(y_post, "Intercept", max_draws)
    y_c = get_param(y_post, "difficulty_bin", max_draws)
    y_b = get_param(y_post, mediator_col, max_draws)

    # Controls are z-scored so population mean is 0; we ignore them here intentionally.
    # If you want conditional effects, extend eta with control coefficients and plug in values.

    # Monte Carlo integration over mediator noise, per posterior draw
    # Vectorize over draws: we create (draws, n_mc)
    draws = max_draws

    # Simulate mediator under T=1 and T=0
    mu_m1 = (m_intercept + m_a * 1.0)[:, None]
    mu_m0 = (m_intercept + m_a * 0.0)[:, None]
    sig = np.clip(m_sigma, 1e-6, np.inf)[:, None]

    m1 = rng.normal(loc=mu_m1, scale=sig, size=(draws, n_mc))
    m0 = rng.normal(loc=mu_m0, scale=sig, size=(draws, n_mc))

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    # Outcome probabilities
    # p(1, M(1))
    eta_11 = (y_intercept + y_c * 1.0)[:, None] + (y_b[:, None] * m1)
    p11 = sigmoid(eta_11).mean(axis=1)

    # p(1, M(0))
    eta_10 = (y_intercept + y_c * 1.0)[:, None] + (y_b[:, None] * m0)
    p10 = sigmoid(eta_10).mean(axis=1)

    # p(0, M(0))
    eta_00 = (y_intercept + y_c * 0.0)[:, None] + (y_b[:, None] * m0)
    p00 = sigmoid(eta_00).mean(axis=1)

    indirect = p11 - p10
    direct = p10 - p00
    total = p11 - p00

    results = {
        "indirect_mean": float(indirect.mean()),
        "indirect_hdi": az.hdi(indirect, hdi_prob=hdi_prob).tolist(),
        "direct_mean": float(direct.mean()),
        "direct_hdi": az.hdi(direct, hdi_prob=hdi_prob).tolist(),
        "total_mean": float(total.mean()),
        "total_hdi": az.hdi(total, hdi_prob=hdi_prob).tolist(),
    }

    # A safer mediated proportion (still can be unstable if total ~ 0)
    denom = np.where(np.abs(total) < 1e-8, np.nan, total)
    prop = indirect / denom
    results["prop_mediated_mean"] = float(np.nanmean(prop))
    results["prop_mediated_hdi"] = az.hdi(prop[~np.isnan(prop)], hdi_prob=hdi_prob).tolist() if np.any(~np.isnan(prop)) else [np.nan, np.nan]

    # Return posterior samples too (useful for plotting)
    samples = {
        "indirect": indirect,
        "direct": direct,
        "total": total,
        "prop_mediated": prop,
    }

    return results, samples

def estimate_mediation_effects_rho_sensitivity(
    m_bundle,
    y_bundle,
    mediator_col,
    rho_values=None,
    n_draws=500,
    n_mc=200,
    hdi_prob=0.94,
    seed=0,
    sigma_y=None,
):
    """Sensitivity analysis via rho-correlated error injection.

    We model a latent unobserved confounder U as inducing correlation between:
      - mediator noise (epsilon_M)
      - outcome latent noise (epsilon_Y) on the *logit* scale

    Implementation (per posterior draw):
      M(t) = mu_M(t) + sigma_M * eta_M
      logit(p(t, m)) = mu_Y(t, m) + sigma_Y * eta_Y
      Corr(eta_M, eta_Y) = rho

    For Bernoulli-logit, sigma_Y is not identified; we use the common latent-logistic
    variance approximation: Var(epsilon) = pi^2 / 3, so sigma_Y = pi / sqrt(3),
    unless overridden.

    Outputs effects on the probability scale for each rho.
    """
    if rho_values is None:
        rho_values = np.linspace(-0.5, 0.5, 11)

    if sigma_y is None:
        sigma_y = float(np.pi / np.sqrt(3.0))

    rng = np.random.default_rng(seed)

    m_model, m_idata = m_bundle
    y_model, y_idata = y_bundle

    m_post = az.extract(m_idata, combined=True)
    y_post = az.extract(y_idata, combined=True)

    def get_param(post, name, n):
        if name not in post:
            raise KeyError(f"Posterior is missing parameter `{name}`. Available keys: {list(post.data_vars)}")
        vals = np.asarray(post[name].values).reshape(-1)
        return vals[: min(n, len(vals))]

    max_draws = min(
        n_draws,
        int(np.asarray(m_post["Intercept"].values).reshape(-1).shape[0]),
        int(np.asarray(y_post["Intercept"].values).reshape(-1).shape[0]),
    )

    # Mediator model params
    m_intercept = get_param(m_post, "Intercept", max_draws)
    m_a = get_param(m_post, "difficulty_bin", max_draws)

    if "sigma" in m_post:
        m_sigma = get_param(m_post, "sigma", max_draws)
    else:
        alt = f"{mediator_col}_sigma"
        if alt in m_post:
            m_sigma = get_param(m_post, alt, max_draws)
        else:
            raise KeyError(
                f"Could not find mediator residual sd. Looked for `sigma` or `{alt}`. Keys: {list(m_post.data_vars)}"
            )

    # Outcome model params
    y_intercept = get_param(y_post, "Intercept", max_draws)
    y_c = get_param(y_post, "difficulty_bin", max_draws)
    y_b = get_param(y_post, mediator_col, max_draws)

    draws = max_draws

    mu_m1 = (m_intercept + m_a * 1.0)[:, None]
    mu_m0 = (m_intercept + m_a * 0.0)[:, None]
    sig_m = np.clip(m_sigma, 1e-6, np.inf)[:, None]

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x))

    sensitivity = []

    for rho in rho_values:
        rho = float(rho)
        if abs(rho) >= 1.0:
            raise ValueError("rho must be in (-1, 1)")

        # Correlated standard normals:
        # eta_M = z1
        # eta_Y = rho*z1 + sqrt(1-rho^2)*z2
        z1 = rng.normal(size=(draws, n_mc))
        z2 = rng.normal(size=(draws, n_mc))
        eta_m = z1
        eta_y = rho * z1 + np.sqrt(1.0 - rho * rho) * z2

        m1 = mu_m1 + sig_m * eta_m
        m0 = mu_m0 + sig_m * eta_m  # reuse same eta_m structure for both to isolate treatment shift in mu

        # Outcome latent noise on logit scale
        noise_y = sigma_y * eta_y

        # p(1, M(1))
        eta_11 = (y_intercept + y_c * 1.0)[:, None] + (y_b[:, None] * m1) + noise_y
        p11 = sigmoid(eta_11).mean(axis=1)

        # p(1, M(0))
        eta_10 = (y_intercept + y_c * 1.0)[:, None] + (y_b[:, None] * m0) + noise_y
        p10 = sigmoid(eta_10).mean(axis=1)

        # p(0, M(0))
        eta_00 = (y_intercept + y_c * 0.0)[:, None] + (y_b[:, None] * m0) + noise_y
        p00 = sigmoid(eta_00).mean(axis=1)

        indirect = p11 - p10
        direct = p10 - p00
        total = p11 - p00

        sensitivity.append(
            {
                "rho": rho,
                "indirect_mean": float(indirect.mean()),
                "indirect_hdi": az.hdi(indirect, hdi_prob=hdi_prob).tolist(),
                "direct_mean": float(direct.mean()),
                "direct_hdi": az.hdi(direct, hdi_prob=hdi_prob).tolist(),
                "total_mean": float(total.mean()),
                "total_hdi": az.hdi(total, hdi_prob=hdi_prob).tolist(),
            }
        )

    return sensitivity

def main():
    data_path = "data/processed/onestop_trial_level.csv"
    output_dir = "results/A3"
    os.makedirs(f"{output_dir}/figures", exist_ok=True)

    df = load_and_preprocess(data_path)

    regimes = ["Hunting", "Gathering"]
    # Use transformed mediator for bounded variable
    mediators = ["log_total_time", "logit_critical_coverage"]

    all_results = {}

    for regime in regimes:
        regime_res = {}

        # Guard: skip if no rows
        sub_df = df[df["regime"] == regime]
        if len(sub_df) == 0:
            print(f"Warning: No data for regime {regime}; skipping.")
            all_results[regime] = {}
            continue

        for med in mediators:
            m_bundle, y_bundle = fit_mediation_models(df, med, regime=regime)
            if m_bundle is None or y_bundle is None:
                print(f"Warning: Model fitting skipped for {med} in {regime}.")
                continue

            estimates, samples = estimate_mediation_effects(m_bundle, y_bundle, med, n_draws=500, n_mc=200, seed=42)

            regime_res[med] = {
                "estimates": estimates,
                "n_obs": int(len(sub_df)),
            }

            # Rho sensitivity (correlated error injection)
            rho_sens = estimate_mediation_effects_rho_sensitivity(
                m_bundle,
                y_bundle,
                med,
                rho_values=np.linspace(-0.5, 0.5, 11),
                n_draws=400,
                n_mc=200,
                seed=123,
            )
            regime_res[med]["rho_sensitivity"] = rho_sens

            # Plot sensitivity curve for indirect effect
            rhos = np.array([d["rho"] for d in rho_sens], dtype=float)
            means = np.array([d["indirect_mean"] for d in rho_sens], dtype=float)
            lows = np.array([d["indirect_hdi"][0] for d in rho_sens], dtype=float)
            highs = np.array([d["indirect_hdi"][1] for d in rho_sens], dtype=float)

            plt.figure(figsize=(8, 5))
            plt.plot(rhos, means, marker="o", label="Indirect (prob)")
            plt.fill_between(rhos, lows, highs, alpha=0.2)
            plt.axhline(0, linestyle="--")
            plt.xlabel("rho = Corr(epsilon_M, epsilon_Y)")
            plt.ylabel("Indirect effect on Pr(is_correct=1)")
            plt.title(f"Rho sensitivity (error injection): {med} in {regime}")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{output_dir}/figures/rho_sensitivity_{regime}_{med}.png")
            plt.close()

            # Plot posterior histograms for indirect/direct/total
            plt.figure(figsize=(9, 5))
            plt.hist(samples["indirect"], bins=40, alpha=0.5, label="Indirect (prob)")
            plt.hist(samples["direct"], bins=40, alpha=0.5, label="Direct (prob)")
            plt.hist(samples["total"], bins=40, alpha=0.5, label="Total (prob)")
            plt.axvline(0, linestyle="--")
            plt.xlabel("Effect on Pr(is_correct=1)")
            plt.ylabel("Posterior frequency")
            plt.title(f"Mediation (simulation): {med} in {regime}")
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"{output_dir}/figures/mediation_{regime}_{med}.png")
            plt.close()

        all_results[regime] = regime_res

    with open(f"{output_dir}/mediation_results.json", "w") as f:
        json.dump(all_results, f, indent=4)

    print(f"\nExperiment A3 complete. Results in {output_dir}")

if __name__ == "__main__":
    main()
