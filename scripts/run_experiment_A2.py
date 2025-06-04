import pandas as pd
import numpy as np
import os
import bambi as bmb
import arviz as az
import matplotlib.pyplot as plt
import json
import platform

def load_and_clean_data(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Map difficulty to binary
    df['difficulty_bin'] = df['difficulty'].map({'Ele': 1, 'Adv': 0})
    
    # Standardize moderators for better interaction interpretation
    mod_cols = ['LexTALE_score', 'mean_surprisal', 'mean_dependency_distance', 'mean_word_freq']
    if 'age' in df.columns: mod_cols.append('age')
    if 'education_level' in df.columns: mod_cols.append('education_level')
    
    for col in mod_cols:
        if col in df.columns:
            df[f'{col}_z'] = (df[col] - df[col].mean()) / df[col].std()
            
    return df

def run_interaction_model(df, moderator_z_col):
    print(f"\nFitting interaction model for: {moderator_z_col}...")
    formula = f"is_correct ~ difficulty_bin * {moderator_z_col} + is_hunting + (1|participant_id) + (1|paragraph_id)"
    model = bmb.Model(formula, df, family="bernoulli")

    # Use spawn for Mac
    if platform.system() == "Darwin":
        mp_ctx = "spawn"
    else:
        mp_ctx = "fork"

    results = model.fit(draws=1000, chains=2, tune=1000, target_accept=0.95, cores=2, mp_ctx=mp_ctx)
    return model, results

def plot_interaction(model, idata, df, mod_col_z, mod_col_orig, output_dir,
                     n_marginal=2000, hunting_mode="marginal"):
    """
    hunting_mode:
      - "marginal": average over empirical distribution of is_hunting (default)
      - "fix0": condition on ordinary reading (is_hunting=0)
      - "fix1": condition on information seeking (is_hunting=1)
      - "mode": condition on modal is_hunting (not recommended for main results)
    """
    print(f"Generating population-average interaction plot for {mod_col_orig}...")

    mod_values_z = np.linspace(df[mod_col_z].min(), df[mod_col_z].max(), 20)

    base_cols = ["participant_id", "paragraph_id", "is_hunting"]
    base = df[base_cols].dropna().copy()
    if len(base) > n_marginal:
        base = base.sample(n=n_marginal, replace=False, random_state=0)

    plot_rows = []

    for diff in [0, 1]:
        for m_z in mod_values_z:
            temp_df = base.copy()
            temp_df[mod_col_z] = m_z
            temp_df["difficulty_bin"] = diff

            if hunting_mode == "fix0":
                temp_df["is_hunting"] = 0
            elif hunting_mode == "fix1":
                temp_df["is_hunting"] = 1
            elif hunting_mode == "mode":
                temp_df["is_hunting"] = df["is_hunting"].mode()[0]
            elif hunting_mode == "marginal":
                pass
            else:
                raise ValueError("Unknown hunting_mode")

            model.predict(idata, data=temp_df, kind="response_params", inplace=True)
            preds = idata.posterior["p"]  # dims: chain, draw, obs

            # Marginalize random effects by averaging over observations
            preds_avg = preds.mean(dim="__obs__")  # dims: chain, draw

            mu = preds_avg.mean(dim=["chain", "draw"]).values.item()
            hdi = az.hdi(preds_avg, hdi_prob=0.94).to_array().values
            low, high = float(hdi[0, 0]), float(hdi[0, 1])

            del idata.posterior["p"]

            m_orig = m_z * df[mod_col_orig].std() + df[mod_col_orig].mean()

            plot_rows.append({
                "moderator": m_orig,
                "prob": mu,
                "low": low,
                "high": high,
                "difficulty": "Elementary" if diff == 1 else "Advanced"
            })

    plot_df = pd.DataFrame(plot_rows)

    plt.figure(figsize=(10, 6))
    for diff_label in ["Elementary", "Advanced"]:
        sub = plot_df[plot_df["difficulty"] == diff_label].sort_values("moderator")
        color = "#e74c3c" if diff_label == "Elementary" else "#3498db"
        plt.plot(sub["moderator"], sub["prob"], label=diff_label, color=color, linewidth=2)
        plt.fill_between(sub["moderator"], sub["low"], sub["high"], alpha=0.2, color=color)

    plt.legend()
    plt.title(f"Population-average: Simplification Effect by {mod_col_orig}")
    plt.xlabel(mod_col_orig)
    plt.ylabel("Probability of Correct Answer")
    plt.grid(True, alpha=0.3)

    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f"interaction_{mod_col_orig}_PA.png"))
    plt.close()

def main():
    data_path = "data/processed/onestop_trial_level.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    df = load_and_clean_data(data_path)
    
    moderators = [
        ('LexTALE_score_z', 'LexTALE_score'),
        ('mean_surprisal_z', 'mean_surprisal'),
        ('mean_dependency_distance_z', 'mean_dependency_distance'),
        ('mean_word_freq_z', 'mean_word_freq'),
        ('age_z', 'age'),
        ('education_level_z', 'education_level')
    ]
    
    results_summary = {}
    output_dir = "results/A2/figures"
    os.makedirs("results/A2", exist_ok=True)
    
    for mod_z, mod_orig in moderators:
        # Filter NAs for THIS moderator only
        sub_df = df.dropna(subset=[mod_orig]).copy()
        
        # Re-standardize moderator within sub-sample
        if mod_orig in sub_df.columns:
            sub_df[mod_z] = (sub_df[mod_orig] - sub_df[mod_orig].mean()) / sub_df[mod_orig].std()
        
        print(f"\n--- Analyzing {mod_orig} ---")
        print(f"Sample size: {len(sub_df)} trials")
        
        model, idata = run_interaction_model(sub_df, mod_z)
        
        # Extract interaction term
        summary = az.summary(idata)
        interaction_term = f"difficulty_bin:{mod_z}"
        if interaction_term not in summary.index:
            # Bambi might name it differently (e.g. if factor)
            # Find the index that contains both
            matches = [idx for idx in summary.index if 'difficulty_bin' in idx and mod_z in idx]
            if matches: interaction_term = matches[0]
            
        if interaction_term in summary.index:
            results_summary[mod_orig] = {
                'interaction_mean': float(summary.loc[interaction_term, 'mean']),
                'interaction_hdi_3%': float(summary.loc[interaction_term, 'hdi_3%']),
                'interaction_hdi_97%': float(summary.loc[interaction_term, 'hdi_97%']),
                'r_hat': float(summary.loc[interaction_term, 'r_hat']),
                'n_trials': len(sub_df)
            }
        
        # Plot
        plot_interaction(model, idata, sub_df, mod_z, mod_orig, output_dir,
                         n_marginal=2000, hunting_mode="marginal")
        
    # Save summary
    with open("results/A2/heterogeneity_summary.json", "w") as f:
        json.dump(results_summary, f, indent=4)
        
    print("\nExperiment A2 complete. Results in results/A2/")

if __name__ == "__main__":
    main()
