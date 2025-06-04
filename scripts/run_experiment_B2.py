import pandas as pd
import numpy as np
import os
import json
import platform
import matplotlib.pyplot as plt
import networkx as nx
import bambi as bmb
import arviz as az
from typing import Dict, List, Tuple, Any

# ============================================================================
# CONFIG
# ============================================================================
DATA_PATH = "data/processed/onestop_trial_level.csv"
OUTPUT_DIR = "results/B2"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

# Analysis configuration (based on approved decisions)
REGIME = "gathering"  # Start with Gathering only
N_BOOTSTRAP = 1  # Bootstrap iterations for stability
STABILITY_THRESHOLD = 0.7  # Edge support frequency cutoff
RANDOM_SEED = 42

# Sampling configuration
MCMC_DRAWS = 100
MCMC_TUNE = 50
MCMC_CHAINS = 2
MCMC_CORES = 2

# ============================================================================
# CANDIDATE DAG DEFINITIONS
# ============================================================================
# DAG edges as (source, target) tuples
# Nodes: T_d=difficulty, M_evid=critical_coverage, M_load=regression_rate, Y=is_correct

CANDIDATE_DAGS = {
    "G1_evidence_only": [
        ("T_d", "M_evid"), ("M_evid", "Y"), ("T_d", "Y")
    ],
    "G2_load_only": [
        ("T_d", "M_load"), ("M_load", "Y"), ("T_d", "Y")
    ],
    "G3_dual_parallel": [
        ("T_d", "M_evid"), ("T_d", "M_load"),
        ("M_evid", "Y"), ("M_load", "Y"), ("T_d", "Y")
    ],
    "G4_serial_load_then_evid": [
        ("T_d", "M_load"), ("M_load", "M_evid"), ("M_evid", "Y"), ("T_d", "Y")
    ],
    "G5_serial_evid_then_load": [
        ("T_d", "M_evid"), ("M_evid", "M_load"), ("M_load", "Y"), ("T_d", "Y")
    ],
}

# Hard constraints (forbidden edges)
FORBIDDEN_EDGES = [
    ("M_evid", "T_d"), ("M_load", "T_d"), ("Y", "T_d"),
    ("Y", "M_evid"), ("Y", "M_load"),
]

# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================
def load_and_prepare_data(regime: str = "gathering") -> pd.DataFrame:
    """Load data and prepare for DAG fitting."""
    print(f"\n>>> Loading data for {regime} regime...")
    
    df = pd.read_csv(DATA_PATH)
    
    # Regime stratification (MANDATORY per B2.1)
    if regime.lower() == "gathering":
        df = df[df['is_hunting'] == False].copy()
    elif regime.lower() == "hunting":
        df = df[df['is_hunting'] == True].copy()
    else:
        raise ValueError(f"Unknown regime: {regime}")
    
    print(f"Regime subset: {len(df)} trials")
    
    # Verify required columns
    required = ["is_correct", "difficulty", "critical_coverage", "regression_rate",
                "participant_id", "paragraph_id", "question_id",
                "word_count", "mean_surprisal"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    # Create binary treatment (difficulty)
    df["T_d"] = df["difficulty"].map({"Ele": 1, "Adv": 0})
    if df["T_d"].isna().any():
        raise ValueError("Unmapped difficulty values found")
    
    # Rename mediators for clarity
    df["M_evid"] = df["critical_coverage"]
    df["M_load"] = df["regression_rate"]
    df["Y"] = df["is_correct"].astype(int)
    
    # Z-score controls
    for ctrl in ["word_count", "mean_surprisal"]:
        m, s = df[ctrl].mean(), df[ctrl].std()
        if s > 0:
            df[f"{ctrl}_z"] = (df[ctrl] - m) / s
        else:
            df[f"{ctrl}_z"] = 0.0
    
    # Drop rows with missing mediators or outcome
    df = df.dropna(subset=["M_evid", "M_load", "Y", "T_d"]).copy()
    
    print(f"After cleaning: {len(df)} trials")
    print(f"Y distribution: {df['Y'].value_counts().to_dict()}")
    
    return df

# ============================================================================
# MODEL FITTING
# ============================================================================
def fit_dag_equations(df: pd.DataFrame, dag_edges: List[Tuple[str, str]], 
                      controls: List[str] = None) -> Dict[str, Tuple[Any, Any]]:
    """
    Fit structural equation system implied by a DAG.
    Returns: {node_name: (model, idata)}
    """
    if controls is None:
        controls = ["word_count_z", "mean_surprisal_z"]
    
    # Extract parents for each node
    parents = {}
    for (src, tgt) in dag_edges:
        parents.setdefault(tgt, []).append(src)
    
    results = {}
    mp_ctx = "spawn" if platform.system() == "Darwin" else "fork"
    
    # Fit M_evid model (if has parents)
    if "M_evid" in parents:
        evid_parents = parents["M_evid"]
        formula = f"M_evid ~ {' + '.join(evid_parents)} + {' + '.join(controls)}"
        formula += " + (1|participant_id) + (1|paragraph_id)"
        
        print(f"  Fitting M_evid: {formula}")
        model = bmb.Model(formula, df, family="gaussian")
        idata = model.fit(draws=MCMC_DRAWS, tune=MCMC_TUNE, chains=MCMC_CHAINS, 
                         cores=MCMC_CORES, mp_ctx=mp_ctx, progressbar=False)
        results["M_evid"] = (model, idata)
    
    # Fit M_load model (if has parents)
    if "M_load" in parents:
        load_parents = parents["M_load"]
        formula = f"M_load ~ {' + '.join(load_parents)} + {' + '.join(controls)}"
        formula += " + (1|participant_id) + (1|paragraph_id)"
        
        print(f"  Fitting M_load: {formula}")
        model = bmb.Model(formula, df, family="gaussian")
        idata = model.fit(draws=MCMC_DRAWS, tune=MCMC_TUNE, chains=MCMC_CHAINS,
                         cores=MCMC_CORES, mp_ctx=mp_ctx, progressbar=False)
        results["M_load"] = (model, idata)
    
    # Fit Y model (always has parents)
    y_parents = parents.get("Y", ["T_d"])
    formula = f"Y ~ {' + '.join(y_parents)} + {' + '.join(controls)}"
    formula += " + (1|participant_id) + (1|paragraph_id) + (1|question_id)"
    
    print(f"  Fitting Y: {formula}")
    model = bmb.Model(formula, df, family="bernoulli")
    idata = model.fit(draws=MCMC_DRAWS, tune=MCMC_TUNE, chains=MCMC_CHAINS,
                     cores=MCMC_CORES, mp_ctx=mp_ctx, progressbar=False)
    results["Y"] = (model, idata)
    
    return results

# ============================================================================
# OOD SCORING
# ============================================================================
def get_posterior_mean(idata, param: str) -> float:
    """Extract posterior mean for a parameter."""
    if param in idata.posterior:
        return float(idata.posterior[param].mean())
    return 0.0

def ood_score_dag(df_train: pd.DataFrame, df_test: pd.DataFrame,
                  dag_edges: List[Tuple[str, str]],
                  controls: List[str] = None) -> float:
    """
    Train DAG on df_train, score on df_test.
    Returns OOD log-likelihood.
    
    Note: When splitting by difficulty, T_d becomes constant in each split.
    We filter out constant predictors during fitting and focus on testing
    whether mediator->outcome relationships transfer across environments.
    """
    if controls is None:
        controls = ["word_count_z", "mean_surprisal_z"]
    
    # Identify constant columns in training data
    constant_cols = []
    for col in df_train.columns:
        if col in ["T_d", "M_evid", "M_load"]:  # Only check predictors
            if df_train[col].nunique() <= 1:
                constant_cols.append(col)
                print(f"  Warning: {col} is constant in training data; excluding from OOD models")
    
    # Filter out edges involving constant predictors
    filtered_edges = [(src, tgt) for (src, tgt) in dag_edges if src not in constant_cols]
    
    if not filtered_edges:
        raise ValueError(f"All edges filtered out due to constant predictors: {constant_cols}")
    
    # Fit on training data with filtered edges
    fitted = fit_dag_equations(df_train, filtered_edges, controls)
    
    # Extract Y model
    if "Y" not in fitted:
        raise ValueError("Y model not fitted (no parents after filtering)")
    
    y_model, y_idata = fitted["Y"]
    
    # Get parents of Y (after filtering)
    y_parents = [src for (src, tgt) in filtered_edges if tgt == "Y"]
    
    # Manual prediction (population level: random effects = 0)
    y_link = np.zeros(len(df_test))
    y_link += get_posterior_mean(y_idata, "Intercept")
    
    for parent in y_parents:
        if parent in df_test.columns:
            beta = get_posterior_mean(y_idata, parent)
            y_link += beta * df_test[parent].values
    
    # Add controls
    for ctrl in controls:
        if ctrl in df_test.columns:
            beta = get_posterior_mean(y_idata, ctrl)
            y_link += beta * df_test[ctrl].values
    
    # Inverse logit
    p_pred = 1 / (1 + np.exp(-y_link))
    p_pred = np.clip(p_pred, 1e-6, 1 - 1e-6)
    
    # Log-likelihood
    y_true = df_test["Y"].values
    ll = np.sum(y_true * np.log(p_pred) + (1 - y_true) * np.log(1 - p_pred))
    
    return ll

# ============================================================================
# BOOTSTRAP STABILITY
# ============================================================================
def bootstrap_dag_stability(df: pd.DataFrame, dag_edges: List[Tuple[str, str]],
                            n_bootstrap: int = 100, hdi_prob: float = 0.89,
                            seed: int = 42) -> Dict[Tuple[str, str], float]:
    """
    Participant-stratified bootstrap to assess edge stability.
    Returns: {edge: support_frequency}
    """
    rng = np.random.default_rng(seed)
    participants = df["participant_id"].unique()
    n_participants = len(participants)
    
    edge_counts = {edge: 0 for edge in dag_edges}
    
    for b in range(n_bootstrap):
        print(f"  Bootstrap iteration {b+1}/{n_bootstrap}")
        
        # Resample participants
        sampled_pids = rng.choice(participants, size=n_participants, replace=True)
        df_boot = df[df["participant_id"].isin(sampled_pids)].copy()
        
        try:
            fitted = fit_dag_equations(df_boot, dag_edges)
            
            # Check each edge for significance
            for (src, tgt) in dag_edges:
                if tgt in fitted:
                    model, idata = fitted[tgt]
                    
                    # Check if src parameter's HDI excludes zero
                    if src in idata.posterior:
                        hdi = az.hdi(idata.posterior[src], hdi_prob=hdi_prob)
                        
                        # Extract HDI bounds
                        if hasattr(hdi, 'sel'):
                            low = float(hdi[src].sel(hdi='lower'))
                            high = float(hdi[src].sel(hdi='higher'))
                        else:
                            low, high = float(hdi[src][0]), float(hdi[src][1])
                        
                        # Edge is "supported" if HDI excludes 0
                        if low > 0 or high < 0:
                            edge_counts[(src, tgt)] += 1
        
        except Exception as e:
            print(f"    Bootstrap {b} failed: {e}")
            continue
    
    # Convert to frequencies
    stability = {edge: count / n_bootstrap for edge, count in edge_counts.items()}
    return stability

# ============================================================================
# VISUALIZATION
# ============================================================================
def visualize_dag(edges: List[Tuple[str, str]], edge_stability: Dict[Tuple[str, str], float],
                  regime: str, dag_name: str, output_path: str):
    """Draw DAG with solid/dashed edges based on stability."""
    G = nx.DiGraph()
    for (src, tgt) in edges:
        G.add_edge(src, tgt)
    
    # Node positions (manual layout)
    pos = {
        "T_d": (0, 1),
        "M_evid": (1, 1.5),
        "M_load": (1, 0.5),
        "Y": (2, 1)
    }
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Draw edges with style based on stability
    for (src, tgt) in edges:
        stability = edge_stability.get((src, tgt), 0)
        style = "solid" if stability >= STABILITY_THRESHOLD else "dashed"
        color = "black" if stability >= STABILITY_THRESHOLD else "gray"
        width = 2 if stability >= STABILITY_THRESHOLD else 1
        
        nx.draw_networkx_edges(
            G, pos, edgelist=[(src, tgt)],
            style=style, edge_color=color, width=width,
            ax=ax, connectionstyle="arc3,rad=0.1",
            arrowsize=20, arrows=True
        )
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="lightblue", 
                          node_size=2000, edgecolors="black", linewidths=2)
    
    # Draw labels
    labels = {
        "T_d": "Difficulty\n(T)",
        "M_evid": "Evidence\n(M_evid)",
        "M_load": "Load\n(M_load)",
        "Y": "Correct\n(Y)"
    }
    nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=10, font_weight="bold")
    
    ax.set_title(f"Mechanism DAG: {dag_name} ({regime})", fontsize=14)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"Saved DAG visualization to {output_path}")

def generate_comparison_table(dag_scores: Dict[str, float],
                              dag_stability: Dict[str, Dict[Tuple[str, str], float]]) -> pd.DataFrame:
    """Create comparison table across DAGs."""
    rows = []
    for dag_name in dag_scores:
        stability_vals = list(dag_stability[dag_name].values())
        rows.append({
            "DAG": dag_name,
            "OOD_LogLik": dag_scores[dag_name],
            "Mean_Edge_Stability": np.mean(stability_vals),
            "Stable_Edges": sum(1 for v in stability_vals if v >= STABILITY_THRESHOLD),
            "Total_Edges": len(stability_vals)
        })
    
    df = pd.DataFrame(rows)
    df = df.sort_values("OOD_LogLik", ascending=False)
    return df

# ============================================================================
# MAIN PIPELINE
# ============================================================================
def main():
    np.random.seed(RANDOM_SEED)
    
    print("="*80)
    print("EXPERIMENT B2: LOCAL EDGE ORIENTATION")
    print("="*80)
    
    # Load data
    df = load_and_prepare_data(regime=REGIME)
    
    # Create environment variable: difficulty × repeated_reading_trial
    # repeated_reading_trial is True/False
    df["env_id"] = df["difficulty"].astype(str) + "_Rep" + df["repeated_reading_trial"].astype(int).astype(str)
    unique_envs = sorted(df["env_id"].unique())
    
    print(f"\nEnvironments (difficulty × prior_exposure): {len(unique_envs)}")
    print(f"  {unique_envs}")
    
    # OOD split: 4 environments
    # Adv_Rep0, Adv_Rep1, Ele_Rep0, Ele_Rep1
    # Strategy: Train on different combinations to ensure variation in both factors
    # Train on Adv_Rep0 and Ele_Rep1
    # Test on Adv_Rep1 and Ele_Rep0
    train_envs = ["Adv_Rep0", "Ele_Rep1"]
    test_envs = ["Adv_Rep1", "Ele_Rep0"]
    
    # Handle case where Rep1 might be missing in some regimes/subsets
    existing_train_envs = [e for e in train_envs if e in unique_envs]
    existing_test_envs = [e for e in test_envs if e in unique_envs]
    
    if len(existing_train_envs) == 0 or len(existing_test_envs) == 0:
        raise ValueError("Preferred OOD split not possible. Falling back to difficulty-only split.")
        train_envs = [e for e in unique_envs if "Adv" in e]
        test_envs = [e for e in unique_envs if "Ele" in e]
        existing_train_envs = [e for e in train_envs if e in unique_envs]
        existing_test_envs = [e for e in test_envs if e in unique_envs]

    df_train = df[df["env_id"].isin(existing_train_envs)].copy()
    df_test = df[df["env_id"].isin(existing_test_envs)].copy()
    
    print("\nOOD split (difficulty × prior_exposure cross-validation):")
    print(f"  Train: {existing_train_envs} ({len(df_train)} trials)")
    print(f"  Test: {existing_test_envs} ({len(df_test)} trials)")
    print(f"  Train factors: T_d={df_train['T_d'].nunique()}, Repeated={df_train['repeated_reading_trial'].nunique()}")
    print(f"  Test factors: T_d={df_test['T_d'].nunique()}, Repeated={df_test['repeated_reading_trial'].nunique()}")
    
    # For each candidate DAG: compute OOD score and bootstrap stability
    dag_scores = {}
    dag_stability = {}
    
    for dag_name, dag_edges in CANDIDATE_DAGS.items():
        print(f"\n{'='*80}")
        print(f"Processing DAG: {dag_name}")
        print(f"{'='*80}")
        
        # Validate DAG (no forbidden edges)
        for edge in dag_edges:
            if edge in FORBIDDEN_EDGES:
                raise ValueError(f"DAG {dag_name} contains forbidden edge: {edge}")
        
        # OOD scoring
        print("\n>>> OOD Scoring...")
        try:
            ood_ll = ood_score_dag(df_train, df_test, dag_edges)
            dag_scores[dag_name] = ood_ll
            print(f"  OOD Log-Likelihood: {ood_ll:.2f}")
        except Exception as e:
            print(f"  OOD scoring failed: {e}")
            dag_scores[dag_name] = -np.inf
        
        # Bootstrap stability
        print("\n>>> Bootstrap Stability Analysis...")
        try:
            stability = bootstrap_dag_stability(df, dag_edges, n_bootstrap=N_BOOTSTRAP, seed=RANDOM_SEED)
            dag_stability[dag_name] = stability
            
            print(f"  Edge stability:")
            for edge, freq in stability.items():
                status = "STABLE" if freq >= STABILITY_THRESHOLD else "UNSTABLE"
                print(f"    {edge[0]} -> {edge[1]}: {freq:.2f} [{status}]")
        except Exception as e:
            print(f"  Bootstrap stability failed: {e}")
            dag_stability[dag_name] = {edge: 0.0 for edge in dag_edges}
    
    # Generate outputs
    print(f"\n{'='*80}")
    print("GENERATING OUTPUTS")
    print(f"{'='*80}")
    
    # Comparison table
    comparison_df = generate_comparison_table(dag_scores, dag_stability)
    comparison_path = f"{OUTPUT_DIR}/comparison_table.csv"
    comparison_df.to_csv(comparison_path, index=False)
    print(f"\nComparison table saved to {comparison_path}")
    print(comparison_df)
    
    # Visualize best DAG
    best_dag = comparison_df.iloc[0]["DAG"]
    print(f"\nBest DAG (highest OOD score): {best_dag}")
    
    visualize_dag(
        CANDIDATE_DAGS[best_dag],
        dag_stability[best_dag],
        REGIME,
        best_dag,
        f"{OUTPUT_DIR}/figures/dag_{REGIME}_{best_dag}.png"
    )
    
    # Save JSON summary
    summary = {
        "config": {
            "regime": REGIME,
            "n_bootstrap": N_BOOTSTRAP,
            "stability_threshold": STABILITY_THRESHOLD,
            "ood_split": "difficulty × question_id stratified (train: Q0+Q2, test: Q1)",
            "n_train": len(df_train),
            "n_test": len(df_test),
            "train_envs": train_envs,
            "test_envs": test_envs
        },
        "dag_scores": dag_scores,
        "dag_stability": {k: {str(edge): v for edge, v in edges.items()} 
                         for k, edges in dag_stability.items()},
        "best_dag": best_dag
    }
    
    summary_path = f"{OUTPUT_DIR}/b2_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)
    
    print(f"\nJSON summary saved to {summary_path}")
    print(f"\nExperiment B2 complete. Results in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
