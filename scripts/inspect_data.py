#!/usr/bin/env python3
import os
import pandas as pd
import glob

# Updated path based on user download location
DATA_DIR = "data/OneStop/onestop-full"
METADATA_DIR = "data/OneStop/onestop-full/metadata" 

def inspect_file(filepath):
    print(f"\n{'='*60}")
    print(f"Inspecting: {filepath}")
    print(f"{'='*60}")
    
    try:
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print(f"File Size: {size_mb:.2f} MB")
        
        if filepath.lower().endswith('.csv') or filepath.lower().endswith('.txt'):
            # Read header
            df_iter = pd.read_csv(filepath, nrows=5)
            print(f"Detected Columns ({len(df_iter.columns)}):")
            print(list(df_iter.columns))
            
            # Load sample
            print("\nLoading first 10,000 rows for stats...")
            df = pd.read_csv(filepath, nrows=10000)
            
            print(f"Shape of sample: {df.shape}")
            
            # Sub-specific checks
            if 'participant_id' in df.columns:
                print(f"\nUnique Participants (in sample): {df['participant_id'].nunique()}")
            
            if 'IA_DWELL_TIME' in df.columns:
                 print(f"\nDwell Time Stats:\n{df['IA_DWELL_TIME'].describe()}")

            # Check for auxiliary spans (Critical/Distractor)
            if 'auxiliary_span_type' in df.columns:
                print(f"\nAuxiliary Span Types:\n{df['auxiliary_span_type'].value_counts()}")

            if 'is_correct' in df.columns:
                 print(f"\nAccuracy (is_correct) in sample:\n{df['is_correct'].value_counts(normalize=True)}")
                 
        elif filepath.lower().endswith('.json'):
            print("Reading JSON file...")
            df = pd.read_json(filepath) # Load full for json usually
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            
            if 'participant_id' in df.columns:
                 print(f"Unique participants: {df['participant_id'].nunique()}")
            elif 'Participant ID' in df.columns:
                 print(f"Unique participants: {df['Participant ID'].nunique()}")
                 
            if 'LexTALE_score' in df.columns:
                 print(f"LexTALE Score Stats:\n{df['LexTALE_score'].describe()}")
                 
        else:
            print("Not a CSV/JSON, skipping details.")

    except Exception as e:
        print(f"Error reading file: {e}")

def main():
    print("OneStop Data Inspection Tool")
    print(f"Target Directory: {DATA_DIR}")
    
    # Prioritize specific files
    target_files = [
        os.path.join(DATA_DIR, "ia_Paragraph.csv"),
        os.path.join(DATA_DIR, "ia_Questions.csv"),
        os.path.join(METADATA_DIR, "questionnaire.json"),
        os.path.join(METADATA_DIR, "questionnaire.csv")
    ]
    
    found_any = False
    for f in target_files:
        if os.path.exists(f):
            inspect_file(f)
            found_any = True
        else:
             # Just look for any csv in the dir if targets missed
             pass
             
    if not found_any:
        print(f"Standard files not found. Scanning {DATA_DIR}...")
        files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
        for f in files:
            inspect_file(f)

if __name__ == "__main__":
    main()
