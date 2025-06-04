import os
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt

# Config
DATA_PATH = "data/processed/onestop_trial_level.csv"
OUTPUT_DIR = "results/B1"
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Analysis options
DISCOVERY_MODE = "gathering"  # "gathering" or "all"
TIME_BINS = 3  # early/mid/late within participant
ALPHA = 0.05

def load_data():
    df = pd.read_csv(DATA_PATH)
    # Define environment: difficulty x question_id
    df['env_id'] = df['difficulty'].astype(str) + "_Q" + df['question_id'].astype(str)
    
    # Ensure is_correct is integer for the model
    df['is_correct'] = df['is_correct'].astype(int)
    
    return df

def add_time_env(df: pd.DataFrame, time_col: str = 'TRIAL_INDEX', n_bins: int = 3) -> pd.DataFrame:
    """Create within-participant time bins (early/mid/late) using quantile cuts."""
    if time_col not in df.columns:
        raise ValueError(f"Missing required column for time environment: {time_col}")

    def _bin_one(g: pd.DataFrame) -> pd.Series:
        # Use rank to avoid issues with ties
        r = g[time_col].rank(method='first')
        # qcut may fail if too few unique values; fall back to cut
        try:
            return pd.qcut(r, q=n_bins, labels=[f"T{i+1}" for i in range(n_bins)])
        except Exception:
            return pd.cut(r, bins=n_bins, labels=[f"T{i+1}" for i in range(n_bins)])

    df = df.copy()
    df['env_time'] = df.groupby('participant_id', group_keys=False).apply(_bin_one)
    return df

def zscore_inplace(df: pd.DataFrame, cols: list[str]) -> None:
    """Z-score specified columns in-place using the provided df subset."""
    for c in cols:
        if c in df.columns:
            m = df[c].mean()
            s = df[c].std()
            if s and s > 0:
                df[c] = (df[c] - m) / s
            else:
                print(f"[WARN] Feature {c} has 0 variance in subset; leaving unscaled.")

def run_stability_test(df, feature, env_col='env_id', mode: str = 'gathering', alpha: float = 0.05):
    """
    Compares Invariant Model (Intercept shift only) vs Variant Model (Slope change).
    Uses participant-mean centering to approximate fixed effects for speed and stability.
    """
    print(f"\n--- Testing Stability for: {feature} ---")
    
    # Mode selection
    if mode == 'gathering':
        df_sub = df[df['is_hunting'] == False].copy()
        if df_sub.empty:
            raise ValueError("No Gathering mode data found for analysis.")
    elif mode == 'all':
        df_sub = df.copy()
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'gathering' or 'all'.")

    # Drop rows with missing env or feature
    df_sub = df_sub.dropna(subset=[env_col, feature, 'participant_id', 'is_correct']).copy()

    # Z-score current feature within the analysis subset
    zscore_inplace(df_sub, [feature])

    # Participant mean centering for fixed effects approximation
    df_sub[f'{feature}_centered'] = df_sub[feature] - df_sub.groupby('participant_id')[feature].transform('mean')
    feat_mod = f'{feature}_centered'

    import statsmodels.formula.api as smf
    import statsmodels.api as sm
    
    # Formulae
    # Invariant: fixed slope for feature, intercepts vary by env
    formula_inv = f"is_correct ~ {feat_mod} + C({env_col})"
    # Variant: slope varies by env
    formula_var = f"is_correct ~ {feat_mod} * C({env_col})"
    
    print(f"Fitting Invariant Model: {formula_inv}")
    model_inv = smf.logit(formula_inv, df_sub)
    result_inv = model_inv.fit(disp=0)
    
    print(f"Fitting Variant Model: {formula_var}")
    model_var = smf.logit(formula_var, df_sub)
    result_var = model_var.fit(disp=0)
    
    # Degrees of freedom difference: prefer fitted model df to handle dropped categories
    df_diff = int(result_var.df_model - result_inv.df_model)
    if df_diff <= 0:
        raise ValueError(f"Non-positive df_diff computed (df_diff={df_diff}). Models may be identical or ill-posed.")

    # Likelihood Ratio Test
    ll_inv = result_inv.llf
    ll_var = result_var.llf
    
    from scipy.stats import chi2
    lrt_stat = 2 * (ll_var - ll_inv)
    p_val = chi2.sf(lrt_stat, df_diff)
    
    stability_score = p_val  # Higher p => more stable (less evidence for slope variation)
    
    print(f"LRT Stat: {lrt_stat:.4f}, p-value: {p_val:.4e}")
    
    return {
        'feature': str(feature),
        'lrt_stat': float(lrt_stat),
        'p_value': float(p_val),
        'is_stable': bool(p_val > alpha),
        'stability_score': float(stability_score),
        'env_col': str(env_col),
        'mode': str(mode),
    }

def main():
    df = load_data()
    
    # Add negative-control time environment (early/mid/late within participant)
    df = add_time_env(df, time_col='TRIAL_INDEX', n_bins=TIME_BINS)

    candidate_features = [
        'critical_coverage',
        'time_to_first_critical',
        'distractor_coverage',
        'total_reading_time',
        'regression_rate',
        'mean_surprisal'
    ]
    
    primary_results = []
    time_nc_results = []

    for feat in candidate_features:
        try:
            # Primary: difficulty × question_id environments
            res_primary = run_stability_test(df, feat, env_col='env_id', mode=DISCOVERY_MODE, alpha=ALPHA)
            primary_results.append(res_primary)

            # Negative control: within-participant time bins
            res_time = run_stability_test(df, feat, env_col='env_time', mode=DISCOVERY_MODE, alpha=ALPHA)
            time_nc_results.append(res_time)
        except Exception as e:
            print(f"[ERROR] Failed to test stability for {feat}: {e}")
            import traceback
            traceback.print_exc()
            
    if not primary_results:
        print("\n[CRITICAL] No primary stability tests succeeded. Check error logs.")
        return

    # Save results
    primary_df = pd.DataFrame(primary_results)
    time_df = pd.DataFrame(time_nc_results)

    primary_df.to_csv(os.path.join(OUTPUT_DIR, "stability_primary_env.csv"), index=False)
    time_df.to_csv(os.path.join(OUTPUT_DIR, "stability_time_negative_control.csv"), index=False)

    # Final Ranking (Primary)
    print("\n--- Final Stability Ranking (Primary: difficulty×question_id) ---")
    primary_df = primary_df.sort_values('stability_score', ascending=False)
    print(primary_df)

    print("\n--- Time Negative Control Results (env_time) ---")
    time_df_sorted = time_df.sort_values('stability_score', ascending=False)
    print(time_df_sorted)

    # Plotting with Matplotlib
    plt.figure(figsize=(10, 6))
    plt.barh(primary_df['feature'], primary_df['stability_score'])
    plt.xlabel("Stability (p-value; higher = more stable)")
    plt.ylabel("Feature")
    plt.title("Feature Stability Ranking (Primary Env)")
    plt.xlim(0, 1.0)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "stability_ranking_primary.png"))
    
    summary = {
        "primary": primary_results,
        "time_negative_control": time_nc_results,
        "config": {
            "DISCOVERY_MODE": DISCOVERY_MODE,
            "TIME_BINS": TIME_BINS,
            "ALPHA": ALPHA
        }
    }
    with open(os.path.join(OUTPUT_DIR, "stability_summary.json"), 'w') as f:
        json.dump(summary, f, indent=4)

if __name__ == "__main__":
    main()
