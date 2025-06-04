#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np

# Config - Paths
DATA_DIR = "data/OneStop/onestop-full"
PROCESSED_DIR = "data/processed"

IA_FILE_PATH = os.path.join(DATA_DIR, "ia_Paragraph.csv")

# Metadata is separate, assuming user might place it in data/OneStop/metadata or similar
# If not found, we skip the demographic merge.
METADATA_PATH_GUESSES = [
    "data/OneStop/onestop-full/metadata/questionnaire.json",
    "data/OneStop/onestop-full/metadata/questionnaire.csv",
    "data/OneStop/metadata/questionnaire.json"
]

def load_data():
    print(f"Loading Eye Movement Data from: {IA_FILE_PATH}")
    if not os.path.exists(IA_FILE_PATH):
        raise FileNotFoundError(f"Missing {IA_FILE_PATH}. Please ensure the OneStop dataset (ia_Paragraph.csv) is downloaded.")
        
    df_ia = pd.read_csv(IA_FILE_PATH)
    print(f"IA Data Loaded. Shape: {df_ia.shape}")
    
    df_meta = None
    
    # 1. Load Questionnaire
    q_path = "data/OneStop/onestop-full/metadata/questionnaire.json"
    if os.path.exists(q_path):
        print(f"Loading Questionnaire from: {q_path}")
        df_meta = pd.read_json(q_path)
        if 'Participant ID' in df_meta.columns:
            df_meta.rename(columns={
                'Participant ID': 'participant_id',
                'Age': 'age',
                'Education Level': 'education'
            }, inplace=True)
            
            # Map Education to numeric/ordinal
            edu_map = {
                'high school': 1,
                'some college': 2,
                'college': 3,
                'postgrad': 4
            }
            df_meta['education_level'] = df_meta['education'].str.lower().map(edu_map)
            
    # 2. Load Session Summary (for LexTALE)
    s_path = "data/OneStop/onestop-full/metadata/session_summary.csv"
    if os.path.exists(s_path):
        print(f"Loading Session Summary from: {s_path}")
        df_s = pd.read_csv(s_path)
        if 'lextale_score' in df_s.columns:
            df_s.rename(columns={'lextale_score': 'LexTALE_score'}, inplace=True)
            
        if df_meta is None:
            df_meta = df_s
        else:
            # Merge both metadata sources
            df_meta = df_meta.merge(df_s[['participant_id', 'LexTALE_score']], on='participant_id', how='outer')
            
        # Ensure we keep the demographic columns
        df_meta = df_meta[['participant_id', 'LexTALE_score', 'age', 'education_level']].copy()
            
    if df_meta is None:
        print("[WARNING] Metadata not found. LexTALE and demographics will be missing.")
        
    return df_ia, df_meta

def preprocess_trial_level(df_ia, df_meta):
    print("Preprocessing to Trial Level...")
    
    # 1. Merge Metadata (if available)
    if df_meta is not None:
        # Check merge key
        if 'participant_id' in df_ia.columns and 'participant_id' in df_meta.columns:
            df = df_ia.merge(df_meta, on='participant_id', how='left')
        else:
            print("[WARN] participant_id missing from one of the dataframes. Skipping merge.")
            df = df_ia
    else:
        df = df_ia
        
    # Create normalized columns
    df['total_reading_time'] = pd.to_numeric(df['IA_DWELL_TIME'], errors='coerce').fillna(0)
    df['gpt2_surprisal'] = pd.to_numeric(df['gpt2_surprisal'], errors='coerce').fillna(0)
    df['wordfreq_frequency'] = pd.to_numeric(df['wordfreq_frequency'], errors='coerce').fillna(0)
    df['distance_to_head'] = pd.to_numeric(df['distance_to_head'], errors='coerce').fillna(0)
    
    # Regression logic
    if 'IA_REGRESSION_OUT_COUNT' in df.columns:
        reg_count = pd.to_numeric(df['IA_REGRESSION_OUT_COUNT'], errors='coerce').fillna(0)
        df['had_regression'] = (reg_count > 0).astype(int)
    else:
        df['had_regression'] = 0
    
    # Critical Spans Logic
    # auxiliary_span_type: 'critical', 'distractor', 'outside'
    if 'auxiliary_span_type' in df.columns:
        df['is_critical_word'] = (df['auxiliary_span_type'] == 'critical').astype(int)
        df['is_distractor_word'] = (df['auxiliary_span_type'] == 'distractor').astype(int)
        
        # Word is "fixated" if dwell time > 0
        df['fixated_rec'] = (df['total_reading_time'] > 0).astype(int)
        
        df['fixated_critical_word'] = df['is_critical_word'] * df['fixated_rec']
        df['fixated_distractor_word'] = df['is_distractor_word'] * df['fixated_rec']
        
        # Time to first critical: Use the start time of the first fixation on a critical word
        # We'll use IA_FIRST_RUN_START_TIME.
        # Set to NaN if not fixated, so we can aggregate using 'min' and then impute.
        df['time_to_critical_word'] = np.where(df['fixated_critical_word'] == 1, 
                                              pd.to_numeric(df['IA_FIRST_RUN_START_TIME'], errors='coerce'), 
                                              np.nan)
    else:
        print("[WARN] auxiliary_span_type not found. Critical coverage cannot be calculated.")
        df['is_critical_word'] = 0
        df['fixated_critical_word'] = 0
        df['is_distractor_word'] = 0
        df['fixated_distractor_word'] = 0
        df['time_to_critical_word'] = np.nan
    
    # Add dummy col for word count
    df['word_count_proxy'] = 1
    
    # 3. Aggregation to Trial Level
    agg_dict = {
        'total_reading_time': 'sum',
        'is_correct': 'first',
        'difficulty_level': 'first',     # Adv vs Ele
        'question_preview': 'first',     # Regime
        'paragraph_id': 'first',
        'onestopqa_question_id': 'first', # Question ID
        'list_number': 'first',
        'practice_trial': 'first',
        'had_regression': 'mean',        # This will be the regression rate (percent of words with regression)
        'is_critical_word': 'sum',
        'fixated_critical_word': 'sum',
        'is_distractor_word': 'sum',
        'fixated_distractor_word': 'sum',
        'time_to_critical_word': 'min',  # Early arrival at any critical span
        'IP_END_TIME': 'max',            # Using this to calculate relative time if needed
        'IP_START_TIME': 'min',
        'TRIAL_START_TIME': 'min',
        'word_count_proxy': 'sum',
        'repeated_reading_trial': 'first'
    }
    
    if df_meta is not None:
        if 'LexTALE_score' in df.columns: agg_dict['LexTALE_score'] = 'first'
        if 'age' in df.columns: agg_dict['age'] = 'first'
        if 'education_level' in df.columns: agg_dict['education_level'] = 'first'
        
    # Add text features to aggregation
    agg_dict['gpt2_surprisal'] = 'mean'
    agg_dict['wordfreq_frequency'] = 'mean'
    agg_dict['distance_to_head'] = 'mean'
        
    group_cols = ['participant_id', 'TRIAL_INDEX']
    
    print("Aggregating...")
    df_trial = df.groupby(group_cols).agg(agg_dict).reset_index()
    
    # Rename had_regression to regression_rate
    df_trial.rename(columns={'had_regression': 'regression_rate'}, inplace=True)
    
    # 4. Computed Metrics
    # Critical Coverage = Fixated Critical Words / Total Critical Words
    df_trial['critical_coverage'] = df_trial['fixated_critical_word'] / df_trial['is_critical_word'].replace(0, np.nan)
    df_trial['critical_coverage'] = df_trial['critical_coverage'].fillna(0)
    
    # Distractor Coverage
    df_trial['distractor_coverage'] = df_trial['fixated_distractor_word'] / df_trial['is_distractor_word'].replace(0, np.nan)
    df_trial['distractor_coverage'] = df_trial['distractor_coverage'].fillna(0)

    # Time to First Critical: Relative to paragraph start
    # IA_FIRST_RUN_START_TIME is relative to TRIAL_START_TIME.
    # Relative to paragraph start = IA_FIRST_RUN_START_TIME - (IP_START_TIME - TRIAL_START_TIME)
    paragraph_start_relative_to_trial = df_trial['IP_START_TIME'] - df_trial['TRIAL_START_TIME']
    df_trial['time_to_first_critical'] = df_trial['time_to_critical_word'] - paragraph_start_relative_to_trial
    
    # Handle cases where min returned Inf or were invalid (should be handled by NaN above but let's be safe)
    df_trial['time_to_first_critical'] = pd.to_numeric(df_trial['time_to_first_critical'], errors='coerce')
    
    # Handle missing time_to_first_critical (Evidence never found)
    df_trial['evidence_never_found'] = df_trial['time_to_first_critical'].isna().astype(int)
    
    # Imputation: Use paragraph duration (IP_END_TIME - IP_START_TIME) as the "shelf" value
    paragraph_duration = df_trial['IP_END_TIME'] - df_trial['IP_START_TIME']
    df_trial['time_to_first_critical'] = df_trial['time_to_first_critical'].fillna(paragraph_duration)
    
    # 5. Temporal Indexing (B1 Negative Control)
    print("Adding temporal indexing...")
    df_trial['trial_order_rank'] = df_trial.groupby('participant_id')['TRIAL_INDEX'].rank(pct=True)
    
    def bucket_temporal_index(rank):
        if rank <= 0.33: return 'early'
        if rank <= 0.66: return 'mid'
        return 'late'
    
    df_trial['trial_temporal_bucket'] = df_trial['trial_order_rank'].apply(bucket_temporal_index)

    # Rename for clarity
    df_trial.rename(columns={
        'difficulty_level': 'difficulty', 
        'question_preview': 'is_hunting',
        'gpt2_surprisal': 'mean_surprisal',
        'wordfreq_frequency': 'mean_word_freq',
        'distance_to_head': 'mean_dependency_distance',
        'onestopqa_question_id': 'question_id',
        'word_count_proxy': 'word_count'
    }, inplace=True)
    # is_hunting: True usually means Information Seeking (Question Preview)
    
    # Remove practice trials if column exists
    if 'practice_trial' in df_trial.columns:
        df_trial = df_trial[df_trial['practice_trial'] == False]
    
    print(f"Trial-level dataframe shape: {df_trial.shape}")
    return df_trial

def common_support_removal(df):
    print("\nApplying Common Support / Logic Checks...")
    
    # 1. Propensity Check (if LexTALE exists)
    if 'LexTALE_score' in df.columns:
        print("Checking LexTALE overlap between Difficulties...")
        # Simple descriptive
        print(df.groupby('difficulty')['LexTALE_score'].describe())
    else:
        print("LexTALE score not available. Skipping propensity trim.")
        
    return df

def main():
    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)
        
    try:
        df_ia, df_meta = load_data()
        df_trial = preprocess_trial_level(df_ia, df_meta)
        df_final = common_support_removal(df_trial)
        
        out_path = os.path.join(PROCESSED_DIR, "onestop_trial_level.csv")
        df_final.to_csv(out_path, index=False)
        print(f"\n[SUCCESS] Processed data saved to: {out_path}")
        
    except Exception as e:
        print(f"\n[ERROR] {e}")

if __name__ == "__main__":
    main()
