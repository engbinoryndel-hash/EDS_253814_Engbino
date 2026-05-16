# ============================================================
# STEP 2: DATA CLEANING
# What this does: Fixes your dataset by removing bad rows,
# filling in missing values, removing duplicates, and making
# sure every column has the right data type.
# ============================================================

import pandas as pd
import numpy as np   # NumPy is required by the project rubric

# ============================================================
# FUNCTION: load_filtered_data()
# Purpose : Loads the filtered file we saved in Step 1.
# ============================================================
def load_filtered_data(file_path="data/step1_filtered.csv"):
    try:
        df = pd.read_csv(file_path)

        # Standardize column names so later steps can use consistent names.
        df = df.rename(columns={
            "Wind_ Speed": "Wind_Speed",
            "Wind Direction": "Wind_Direction"
        })

        print("Loaded filtered data from Step 1.")
        print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns\n")
        return df
    except Exception as e:
        print(f"[ERROR] Could not load file: {e}")
        return None


# ============================================================
# FUNCTION: report_missing_values()
# Purpose : Shows you HOW MANY missing values are in each
#           column BEFORE we fix them. Good for documentation.
# ============================================================
def report_missing_values(df):
    print("=" * 50)
    print("MISSING VALUES REPORT (Before Cleaning)")
    print("=" * 50)

    # Count how many nulls are in each column
    missing = df.isnull().sum()

    # Calculate what percentage of the column is missing
    missing_pct = (missing / len(df)) * 100

    # Combine into a small summary table
    report = pd.DataFrame({
        "Missing Count"  : missing,
        "Missing %"      : missing_pct.round(2)
    })

    # Only show columns that actually have missing data
    report = report[report["Missing Count"] > 0]

    if report.empty:
        print("No missing values found. Dataset is complete!")
    else:
        print(report)
    print()


# ============================================================
# FUNCTION: handle_missing_values()
# Purpose : Fills or removes missing values.
#   - Numeric columns  → fill with the MEDIAN of that column
#     (median is better than mean when there are outliers)
#   - Text columns     → fill with the word "Unknown"
# ============================================================
def handle_missing_values(df):
    try:
        df_clean = df.copy()  # Always work on a COPY, never the original

        for col in df_clean.columns:

            if df_clean[col].isnull().sum() == 0:
                continue  # Skip columns that have no missing values

            # --- Numeric columns ---
            if df_clean[col].dtype in ['float64', 'int64']:
                median_val = np.median(df_clean[col].dropna())
                df_clean[col].fillna(median_val, inplace=True)
                print(f"  [Numeric]  '{col}' → filled {df[col].isnull().sum()} missing with median ({median_val:.2f})")

            # --- Text / categorical columns ---
            else:
                df_clean[col].fillna("Unknown", inplace=True)
                print(f"  [Text]     '{col}' → filled {df[col].isnull().sum()} missing with 'Unknown'")

        print()
        return df_clean

    except Exception as e:
        print(f"[ERROR] handle_missing_values failed: {e}")
        return df


# ============================================================
# FUNCTION: remove_duplicates()
# Purpose : Removes any rows that are 100% identical.
#           Duplicate rows cause wrong statistics.
# ============================================================
def remove_duplicates(df):
    try:
        before = len(df)                  # Count rows BEFORE
        df_clean = df.drop_duplicates()   # Remove exact duplicate rows
        after  = len(df_clean)            # Count rows AFTER
        removed = before - after

        print(f"Duplicates removed : {removed} rows")
        print(f"Rows remaining     : {after}\n")

        return df_clean

    except Exception as e:
        print(f"[ERROR] remove_duplicates failed: {e}")
        return df


# ============================================================
# FUNCTION: fix_data_types()
# Purpose : Makes sure numeric columns are actually stored as
#           numbers, not as text strings.
#           Example: "12.5" (text) → 12.5 (float)
# ============================================================
def fix_data_types(df):
    try:
        df_clean = df.copy()

        # These are typical numeric columns in Wind Turbine SCADA data.
        # ADD or REMOVE column names based on YOUR dataset.
        numeric_columns = [
            'Wind_Speed',         # Wind speed in m/s
            'Power_Output',       # Electrical power in kW
            'Wind Direction',   # Wind direction in degrees
            'Theoretical_Power_Curve' # The expected power output based on wind speed
        ]

        for col in numeric_columns:
            if col in df_clean.columns:
                # pd.to_numeric converts to number;
                # errors='coerce' turns bad values into NaN instead of crashing
                df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
                print(f"  Converted to numeric: '{col}'")

        print()
        return df_clean

    except Exception as e:
        print(f"[ERROR] fix_data_types failed: {e}")
        return df


# ============================================================
# FUNCTION: remove_physical_outliers()
# Purpose : Removes rows with values that are physically
#           IMPOSSIBLE for a wind turbine.
#           e.g., negative power output is physically wrong.
# ============================================================
def remove_physical_outliers(df):
    try:
        df_clean = df.copy()
        before = len(df_clean)

        # --- Rule 1: Power output cannot be negative ---
        if 'Power_Output' in df_clean.columns:
            df_clean = df_clean[df_clean['Power_Output'] >= 0]

        # --- Rule 2: Wind speed cannot be negative ---
        if 'Wind_Speed' in df_clean.columns:
            df_clean = df_clean[df_clean['Wind_Speed'] >= 0]
            # Also: wind speed above 50 m/s is a sensor error
            df_clean = df_clean[df_clean['Wind_Speed'] <= 50]

        # --- Rule 3: Rotor speed must be non-negative ---
        if 'Rotor_Speed' in df_clean.columns:
            df_clean = df_clean[df_clean['Rotor_Speed'] >= 0]

        removed = before - len(df_clean)
        print(f"Physical outliers removed : {removed} rows")
        print(f"Rows remaining            : {len(df_clean)}\n")

        return df_clean

    except Exception as e:
        print(f"[ERROR] remove_physical_outliers failed: {e}")
        return df


# ============================================================
# MAIN BLOCK
# Runs each cleaning function in sequence like an assembly line.
# ============================================================
if __name__ == "__main__":

    # Load the data saved by Step 1
    df = load_filtered_data("data/step1_filtered.csv")

    if df is not None:

        # --- Show problems BEFORE cleaning ---
        report_missing_values(df)

        print("=" * 50)
        print("STEP 2: CLEANING — STARTING")
        print("=" * 50)

        # --- Run each cleaning step in order ---
        df = fix_data_types(df)         # 1. Fix wrong data types first
        df = handle_missing_values(df)  # 2. Fill in missing values
        df = remove_duplicates(df)      # 3. Remove exact duplicate rows
        df = remove_physical_outliers(df) # 4. Remove impossible values

        # --- Save the cleaned dataset ---
        df.to_csv("data/dataset_cleaned.csv", index=False)

        print("=" * 50)
        print("STEP 2: CLEANING — COMPLETE")
        print(f"Clean dataset saved to: data/dataset_cleaned.csv")
        print(f"Final shape: {df.shape[0]} rows x {df.shape[1]} columns")
        print("Ready for STEP 3: Statistical Analysis!")
        print("=" * 50)
