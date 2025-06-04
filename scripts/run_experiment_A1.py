import pandas as pd
import numpy as np
import os
import bambi as bmb
import arviz as az
import matplotlib.pyplot as plt
import json

def load_and_clean_data(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Filter practice trials
    initial_count = len(df)
    df = df[df['practice_trial'] == False].copy()
    print(f"Removed {initial_count - len(df)} practice trials. Remaining: {len(df)}")
    
    # Map difficulty to binary
    df['difficulty_bin'] = df['difficulty'].map({'Ele': 1, 'Adv': 0})
    
    # Outlier Cleaning (Step 1.5)
    print("Performing log-normal outlier cleaning on total_reading_time...")
    # Ensure total_reading_time > 0
    df = df[df['total_reading_time'] > 0].copy()
    
    df['log_time'] = np.log(df['total_reading_time'])
    mu = df['log_time'].mean()
    sigma = df['log_time'].std()
    
    lower = mu - 3 * sigma
    upper = mu + 3 * sigma
    
    # Statistical filter
    mask = (df['log_time'] >= lower) & (df['log_time'] <= upper)
    # Absolute floor: 1000ms
    mask = mask & (df['total_reading_time'] > 1000)
    
    cleaned_df = df[mask].copy()
    print(f"Removed {len(df) - len(cleaned_df)} outliers. Final set: {len(cleaned_df)}")
    
    return cleaned_df

def run_accuracy_model(df):
    print("\nFitting Bayesian Logistic Mixed Model for Accuracy (is_correct)...")
    model = bmb.Model(
        "is_correct ~ difficulty_bin + is_hunting + (1|participant_id) + (1|paragraph_id)",
        df,
        family="bernoulli"
    )
    # Using cores=1 to avoid EOFError multiprocessing issues on Mac
    results = model.fit(draws=1000, chains=2, tune=500, target_accept=0.9, cores=1)
    return model, results

def run_time_model(df):
    print("\nFitting Bayesian Linear Mixed Model for log(total_reading_time)...")
    model = bmb.Model(
        "log_time ~ difficulty_bin + is_hunting + (1|participant_id) + (1|paragraph_id)",
        df,
        family="gaussian"
    )
    results = model.fit(draws=1000, chains=2, tune=500, cores=1)
    return model, results

def run_regression_model(df):
    print("\nFitting Bayesian Linear Mixed Model for regression_rate...")
    model = bmb.Model(
        "regression_rate ~ difficulty_bin + is_hunting + (1|participant_id) + (1|paragraph_id)",
        df,
        family="gaussian"
    )
    results = model.fit(draws=1000, chains=2, tune=500, cores=1)
    return model, results

# TODO: New G-formula implementation
def estimate_ate_g_formula(model, idata, df):
    print("\nEstimating Marginal ATE (g-formula)...")
    # Create counterfactual datasets
    df_0 = df.copy()
    df_0['difficulty_bin'] = 0 # Advanced
    
    df_1 = df.copy()
    df_1['difficulty_bin'] = 1 # Elementary
    
    # Predict for each counterfactual
    # predict() in bambi can take a while for large datasets and many posterior samples
    # For speed in this prototype, we might want to sample from the posterior or use a subset
    # but let's try the full version first as per plan.
    
    print("Predicting for Advanced (Counterfactual 0)...")
    # Using kind="response" to get probabilities (mu)
    model.predict(idata, data=df_0, kind="response")
    p_0_samples = idata.posterior_predictive['is_correct'].values.copy() # (chains, draws, obs)
    
    print("Predicting for Elementary (Counterfactual 1)...")
    model.predict(idata, data=df_1, kind="response")
    p_1_samples = idata.posterior_predictive['is_correct'].values.copy()
    
    # Calculate ATE for each posterior sample
    # Flatten chains and draws: (8000, obs)
    p_0_flat = p_0_samples.reshape(-1, p_0_samples.shape[-1])
    p_1_flat = p_1_samples.reshape(-1, p_1_samples.shape[-1])
    
    ate_samples = p_1_flat.mean(axis=1) - p_0_flat.mean(axis=1)
    
    ate_mean = np.mean(ate_samples)
    ate_hdi = az.hdi(ate_samples, hdi_prob=0.94)
    
    print(f"Marginal ATE: {ate_mean:.4f} [94% HDI: {ate_hdi[0]:.4f}, {ate_hdi[1]:.4f}]")
    
    return {
        'mean': float(ate_mean),
        'hdi_94_low': float(ate_hdi[0]),
        'hdi_94_high': float(ate_hdi[1]),
        'samples': ate_samples.tolist()
    }

def run_robustness_checks(df):
    print("\nRunning Robustness Checks...")
    results = {}
    
    # 1. Regime Split
    for regime in [True, False]:
        regime_label = "Hunting" if regime else "Gathering"
        print(f"Checking consistency in {regime_label}...")
        sub_df = df[df['is_hunting'] == regime].copy()
        try:
            model = bmb.Model("is_correct ~ difficulty_bin + (1|participant_id) + (1|paragraph_id)", sub_df, family="bernoulli")
            idata = model.fit(draws=1000, chains=2, tune=500)
            diff_eff = az.summary(idata, var_names=["difficulty_bin"])
            results[f'regime_{regime_label}'] = {
                'mean': float(diff_eff.loc['difficulty_bin', 'mean']),
                'hdi_3%': float(diff_eff.loc['difficulty_bin', 'hdi_3%']),
                'hdi_97%': float(diff_eff.loc['difficulty_bin', 'hdi_97%'])
            }
        except Exception as e:
            print(f"Failed robustness check for {regime_label}: {e}")
            
    # 2. LexTALE Adjustment
    if 'LexTALE_score' in df.columns:
        print("Checking LexTALE adjustment...")
        try:
            # Drop rows with missing LexTALE if any
            sub_df = df.dropna(subset=['LexTALE_score']).copy()
            model = bmb.Model("is_correct ~ difficulty_bin + is_hunting + LexTALE_score + (1|participant_id) + (1|paragraph_id)", sub_df, family="bernoulli")
            idata = model.fit(draws=1000, chains=2, tune=500)
            diff_eff = az.summary(idata, var_names=["difficulty_bin"])
            results['lextale_adjusted'] = {
                'mean': float(diff_eff.loc['difficulty_bin', 'mean']),
                'hdi_3%': float(diff_eff.loc['difficulty_bin', 'hdi_3%']),
                'hdi_97%': float(diff_eff.loc['difficulty_bin', 'hdi_97%'])
            }
        except Exception as e:
            print(f"Failed robustness check for LexTALE: {e}")
            
    return results

def plot_ate(ate_results, output_path):
    print(f"Plotting ATE results to {output_path}...")
    samples = np.array(ate_results['samples'])
    
    plt.figure(figsize=(10, 6))
    az.plot_posterior(samples, hdi_prob=0.94, color='#3498db')
    plt.title("ATE of Simplification on Accuracy (Elementary - Advanced)")
    plt.xlabel("Probability Difference (%)")
    plt.axvline(0, color='red', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def main():
    data_path = "data/processed/onestop_trial_level.csv"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found.")
        return

    df = load_and_clean_data(data_path)
    
    # Create results directory
    os.makedirs("results/A1/figures", exist_ok=True)
    
    # 1. Accuracy Model
    acc_model, acc_idata = run_accuracy_model(df)
    acc_ate = estimate_ate_g_formula(acc_model, acc_idata, df)
    
    # Plot ATE
    plot_ate(acc_ate, "results/A1/figures/ate_plot.png")
    
    # 2. Cognitive Load Models
    time_model, time_idata = run_time_model(df)
    time_eff = az.summary(time_idata, var_names=["difficulty_bin"])
    
    reg_model, reg_idata = run_regression_model(df)
    reg_eff = az.summary(reg_idata, var_names=["difficulty_bin"])
    
    # 3. Robustness Checks
    robustness = run_robustness_checks(df)
    
    # Save results
    summary = {
        'accuracy_ate': acc_ate,
        'cognitive_load': {
            'log_time_effect': {
                'mean': float(time_eff.loc['difficulty_bin', 'mean']),
                'hdi_3%': float(time_eff.loc['difficulty_bin', 'hdi_3%']),
                'hdi_97%': float(time_eff.loc['difficulty_bin', 'hdi_97%'])
            },
            'regression_rate_effect': {
                'mean': float(reg_eff.loc['difficulty_bin', 'mean']),
                'hdi_3%': float(reg_eff.loc['difficulty_bin', 'hdi_3%']),
                'hdi_97%': float(reg_eff.loc['difficulty_bin', 'hdi_97%'])
            }
        },
        'robustness': robustness,
        'acc_convergence': float(az.summary(acc_idata)['r_hat'].max()),
        'time_convergence': float(az.summary(time_idata).loc['difficulty_bin', 'r_hat']),
        'regression_convergence': float(az.summary(reg_idata).loc['difficulty_bin', 'r_hat'])
    }
    
    # Convert samples to list is too big for JSON summary
    summary['accuracy_ate'].pop('samples')
    
    with open("results/A1/ate_summary.json", "w") as f:
        json.dump(summary, f, indent=4)
        
    print("\nResults saved to results/A1/ate_summary.json")

if __name__ == "__main__":
    main()
