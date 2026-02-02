import pandas as pd
import os

# --- Configuration ---
# This list should contain the names of your two combined CSV files.
CSV_FILES = [
    '2020-07_combined.csv',
    '2020-08_combined.csv'
]
# This is the subfolder where your CSV files are located.
DATA_FOLDER = 'kickstarter_data'
# This will be the name of the final, fully cleaned output file.
OUTPUT_FILENAME = 'master_kickstarter_data_cleaned.csv'
# ---

def final_data_preparation(file_list, folder_path, output_file):
    """
    Loads combined CSVs, performs final deduplication, selects pre-launch
    features, and saves a master dataset.
    """
    all_data = []
    
    # --- 1. Load the two combined CSV files ---
    print(f"--- Loading {len(file_list)} combined files from '{folder_path}' ---")
    for filename in file_list:
        file_path = os.path.join(folder_path, filename)
        if not os.path.exists(file_path):
            print(f"❌ Error: File not found at {file_path}. Exiting.")
            return
        
        df = pd.read_csv(file_path, low_memory=False)
        all_data.append(df)
        print(f"✅ Loaded {filename} with {len(df)} rows.")
        
    # --- 2. Combine and Deduplicate ---
    master_df = pd.concat(all_data, ignore_index=True)
    print(f"\nTotal rows before final deduplication: {len(master_df)}")
    
    # Deduplicate based on the paper's criteria
    dedup_cols = ['name', 'blurb', 'launched_at', 'deadline']
    initial_rows = len(master_df)
    master_df.drop_duplicates(subset=dedup_cols, inplace=True)
    print(f"Final rows after deduplication: {len(master_df)}")
    
    # --- 3. Create Target Variable and Select Pre-Launch Features ---
    print("\n--- Cleaning and selecting final features ---")
    
    # Create the 'outcome' column (1 for success, 0 for fail)
    master_df['outcome'] = (master_df['state'] == 'successful').astype(int)
    
    # Select only columns available at the time of a project's launch
    pre_launch_cols = [
        'id', 'name', 'blurb', 'goal', 'country', 'currency', 
        'launched_at', 'deadline', 'category', 'location', 
        'outcome' # Our target variable
    ]
    
    # Filter the DataFrame to keep only the specified columns
    final_df = master_df.reindex(columns=pre_launch_cols, fill_value=np.nan)
    print("✅ Kept only pre-launch columns.")
    
    # --- 4. Save the Final Master File ---
    final_df.to_csv(output_file, index=False)
    print(f"\n🎉 Success! Master dataset created at: {output_file}")
    print("This file is now ready for feature engineering.")

# This block runs the main function when you execute the script
if __name__ == '__main__':
    # We need to import numpy for the fill_value
    import numpy as np
    final_data_preparation(CSV_FILES, DATA_FOLDER, OUTPUT_FILENAME)
