# ============================================================
#                  STEP 1: DATA INGESTION                                     
# ============================================================


import pandas as pd
import os

# ============================================================

# ============================================================
def load_data(file_path):

    
    try:

        
        if not os.path.exists(file_path):
            print(f"[ERROR] File not found: {file_path}")
            print("Make sure your CSV file is inside the data/ folder.")
            return None  

        
        df = pd.read_csv(file_path)

        print("=" * 50)
        print("STEP 1: DATA INGESTION — SUCCESS")
        print("=" * 50)
        print(f"File loaded     : {file_path}")
        print(f"Total rows      : {df.shape[0]}")   
        print(f"Total columns   : {df.shape[1]}")  
        print(f"Column names    : {list(df.columns)}")
        print()

        
        print("--- First 5 rows of your dataset ---")
        print(df.head())
        print()

        return df  

    except Exception as e:
        print(f"[ERROR] Could not load file. Reason: {e}")
        return None


# ============================================================

#         
# ============================================================
def apply_time_filter(df, target_month=3, target_year=2018, time_col="Timestamp"):

    try:

        
        if time_col not in df.columns:
            print(f"[ERROR] Time column '{time_col}' not found in dataset.")
            print(f"Available columns: {list(df.columns)}")
            print("Update TIME_COL at the bottom of this file to match yours.")
            return df  

        df[time_col] = pd.to_datetime(df[time_col], dayfirst=True, errors='coerce')
            
       
        print(f"Date range in dataset : {df[time_col].min()} → {df[time_col].max()}")

        
        filtered_df = df[
            (df[time_col].dt.month == target_month) &  
            (df[time_col].dt.year  == target_year)     
        ]

        
        if filtered_df.empty:
            print(f"\n[WARNING] No data found for Month={target_month}, Year={target_year}")
            print("Try a different month or year from the range shown above.")
            return df  

       
        month_name = pd.Timestamp(year=target_year, month=target_month, day=1).strftime('%B')
        print(f"\nTime filter applied   : {month_name} {target_year}")
        print(f"Rows before filter    : {len(df)}")
        print(f"Rows after filter     : {len(filtered_df)}")
        print(f"Rows removed          : {len(df) - len(filtered_df)}")
        print()

        return filtered_df  

    except Exception as e:
        print(f"[ERROR] apply_time_filter failed. Reason: {e}")
        return df  


# ============================================================
# 
#
#
# ============================================================
if __name__ == "__main__":

    # -------------------------------------------------------
    
    # -------------------------------------------------------
    FILE_PATH    = "data/dataset_original.csv"  
    TARGET_MONTH = 3                            
    TARGET_YEAR  = 2018                         
    TIME_COL     = "Timestamp"                   
    # -------------------------------------------------------

   
    raw_data = load_data(FILE_PATH)

   
    if raw_data is not None:

       
        filtered_data = apply_time_filter(raw_data, TARGET_MONTH, TARGET_YEAR, TIME_COL)

       
        filtered_data.to_csv("data/step1_filtered.csv", index=False)
        print("Filtered data saved to : data/step1_filtered.csv")
        print("Ready for STEP 2: Data Cleaning!")
