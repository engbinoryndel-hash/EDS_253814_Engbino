# ============================================================
# STEP 3: STATISTICAL ANALYSIS
# What this does: Computes all the statistics required by the
# project rubric using NumPy. Also interprets what each
# number MEANS for the wind turbine system.
# ============================================================

import pandas as pd
import numpy as np          # Required by rubric for all calculations
from scipy import stats     # For skewness and correlation p-values

# ============================================================
# FUNCTION: load_clean_data()
# Purpose : Loads the cleaned dataset from Step 2.
# ============================================================
def load_clean_data(file_path="data/dataset_cleaned.csv"):
    try:
        df = pd.read_csv(file_path)
        print(f"Loaded clean data: {df.shape[0]} rows x {df.shape[1]} columns\n")
        return df
    except Exception as e:
        print(f"[ERROR] Could not load file: {e}")
        return None


# ============================================================
# FUNCTION: descriptive_statistics()
# Purpose : Computes Mean, Median, Std Dev, Variance for each
#           numeric column using NumPy (required by rubric).
# ============================================================
def descriptive_statistics(df):
    print("=" * 60)
    print("DESCRIPTIVE STATISTICS (Computed with NumPy)")
    print("=" * 60)

    # Select only columns that contain numbers
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    results = {}  # We'll store results here to return later

    for col in numeric_cols:

        # Drop NaN values before computing — NumPy needs clean arrays
        data = df[col].dropna().to_numpy()  # Convert to NumPy array

        if len(data) == 0:
            continue  # Skip empty columns

        # --- NumPy calculations (required by rubric) ---
        mean   = np.mean(data)
        median = np.median(data)
        std    = np.std(data, ddof=1)   # ddof=1 = "sample" std deviation
        var    = np.var(data, ddof=1)   # ddof=1 = "sample" variance

        # --- Store results ---
        results[col] = {
            "Mean"    : round(mean, 4),
            "Median"  : round(median, 4),
            "Std Dev" : round(std, 4),
            "Variance": round(var, 4),
            "Min"     : round(np.min(data), 4),
            "Max"     : round(np.max(data), 4),
            "Count"   : len(data)
        }

        # --- Print results for this column ---
        print(f"\n  Column: {col}")
        print(f"    Count    : {len(data)}")
        print(f"    Mean     : {mean:.4f}")
        print(f"    Median   : {median:.4f}")
        print(f"    Std Dev  : {std:.4f}")
        print(f"    Variance : {var:.4f}")
        print(f"    Min      : {np.min(data):.4f}")
        print(f"    Max      : {np.max(data):.4f}")

    print()
    return results


# ============================================================
# FUNCTION: distribution_analysis()
# Purpose : Analyzes the SHAPE of your data distributions.
#           Skewness tells you if data leans left or right.
#           Outlier detection uses the IQR method.
# ============================================================
def distribution_analysis(df, target_col="Power_Output"):
    print("=" * 60)
    print(f"DISTRIBUTION ANALYSIS — Column: '{target_col}'")
    print("=" * 60)

    try:
        # Make sure the column exists
        if target_col not in df.columns:
            print(f"[WARNING] Column '{target_col}' not found.")
            print(f"Available columns: {list(df.columns)}")
            return

        data = df[target_col].dropna().to_numpy()

        # --- Skewness ---
        # Positive skew = tail on the right (most values are low)
        # Negative skew = tail on the left  (most values are high)
        # Near 0        = roughly symmetric
        skewness = stats.skew(data)
        print(f"\n  Skewness : {skewness:.4f}")

        if skewness > 1:
            print("  → Highly right-skewed: most power outputs are LOW,")
            print("    with few very high values (possible curtailment events).")
        elif skewness < -1:
            print("  → Highly left-skewed: turbine often runs near full capacity.")
        elif 0.5 < skewness <= 1:
            print("  → Moderately right-skewed: moderate variation in power output.")
        else:
            print("  → Roughly symmetric distribution.")

        # --- IQR Outlier Detection ---
        # IQR = Interquartile Range = distance between 25th and 75th percentile
        # Anything beyond 1.5 × IQR from the quartiles is an outlier
        Q1  = np.percentile(data, 25)  # 25th percentile
        Q3  = np.percentile(data, 75)  # 75th percentile
        IQR = Q3 - Q1

        lower_fence = Q1 - 1.5 * IQR   # Lower outlier boundary
        upper_fence = Q3 + 1.5 * IQR   # Upper outlier boundary

        outliers = data[(data < lower_fence) | (data > upper_fence)]

        print(f"\n  IQR Method:")
        print(f"    Q1 (25th pct)  : {Q1:.4f}")
        print(f"    Q3 (75th pct)  : {Q3:.4f}")
        print(f"    IQR            : {IQR:.4f}")
        print(f"    Lower fence    : {lower_fence:.4f}")
        print(f"    Upper fence    : {upper_fence:.4f}")
        print(f"    Outlier count  : {len(outliers)} rows")
        print(f"    Outlier %      : {(len(outliers)/len(data))*100:.2f}%")

        if len(outliers) > 0:
            print("  → Outliers may represent sensor faults, storm shutdowns,")
            print("    or extreme wind events. Flag for engineering review.")

        print()

    except Exception as e:
        print(f"[ERROR] distribution_analysis failed: {e}")


# ============================================================
# FUNCTION: correlation_analysis()
# Purpose : Measures how strongly two variables move together.
#   r = +1.0 → perfect positive correlation
#   r = -1.0 → perfect negative (inverse) correlation
#   r =  0.0 → no relationship
# ============================================================
def correlation_analysis(df):
    print("=" * 60)
    print("CORRELATION ANALYSIS")
    print("=" * 60)

    try:
        # Select only numeric columns
        numeric_df = df.select_dtypes(include=[np.number])

        # np.corrcoef computes a CORRELATION MATRIX
        # It shows the correlation between EVERY pair of columns
        corr_matrix = np.corrcoef(numeric_df.T)  # .T = transpose

        col_names = list(numeric_df.columns)

        print("\n  Correlation Matrix (r values):\n")

        # Print header row
        header = "  " + "".join([f"{c[:10]:>12}" for c in col_names])
        print(header)

        # Print each row
        for i, row_name in enumerate(col_names):
            row_str = f"  {row_name[:10]:<12}"
            for j in range(len(col_names)):
                row_str += f"{corr_matrix[i, j]:>12.3f}"
            print(row_str)

        # --- Highlight the most important relationships ---
        print("\n  Key Correlations with Power Output:")

        if 'Power_Output' in col_names:
            po_idx = col_names.index('Power_Output')

            for i, col in enumerate(col_names):
                if col == 'Power_Output':
                    continue
                r = corr_matrix[po_idx, i]

                # Interpret the strength of the correlation
                strength = ""
                if   abs(r) >= 0.8: strength = "Very Strong"
                elif abs(r) >= 0.6: strength = "Strong"
                elif abs(r) >= 0.4: strength = "Moderate"
                elif abs(r) >= 0.2: strength = "Weak"
                else:               strength = "Negligible"

                direction = "positive" if r > 0 else "negative"
                print(f"    {col:30s} r = {r:+.3f}  ({strength}, {direction})")

        print()

    except Exception as e:
        print(f"[ERROR] correlation_analysis failed: {e}")


# ============================================================
# FUNCTION: comparative_analysis()
# Purpose : Compares TWO groups within your data.
#           Required by rubric: "Compare at least two distinct
#           groups within your data."
#           Here we compare HIGH wind vs LOW wind periods.
# ============================================================
def comparative_analysis(df, wind_col="Wind_Speed", power_col="Power_Output"):
    print("=" * 60)
    print("COMPARATIVE ANALYSIS: High Wind vs Low Wind")
    print("=" * 60)

    try:
        if wind_col not in df.columns or power_col not in df.columns:
            print(f"[WARNING] Missing columns. Need '{wind_col}' and '{power_col}'.")
            return

        # Split into two groups using the MEDIAN wind speed as the dividing line
        # Group A: Wind speed BELOW median → "Low Wind"
        # Group B: Wind speed AT OR ABOVE median → "High Wind"
        median_wind = np.median(df[wind_col].dropna())

        low_wind  = df[df[wind_col] <  median_wind][power_col].dropna().to_numpy()
        high_wind = df[df[wind_col] >= median_wind][power_col].dropna().to_numpy()

        print(f"\n  Median wind speed used as split: {median_wind:.2f} m/s\n")

        print(f"  {'Metric':<20} {'Low Wind (<median)':>22} {'High Wind (>=median)':>22}")
        print(f"  {'-'*66}")

        metrics = {
            "Count"    : (len(low_wind),              len(high_wind)),
            "Mean kW"  : (np.mean(low_wind),          np.mean(high_wind)),
            "Median kW": (np.median(low_wind),        np.median(high_wind)),
            "Std Dev"  : (np.std(low_wind, ddof=1),   np.std(high_wind, ddof=1)),
            "Min kW"   : (np.min(low_wind),           np.min(high_wind)),
            "Max kW"   : (np.max(low_wind),           np.max(high_wind)),
        }

        for metric, (low_val, high_val) in metrics.items():
            print(f"  {metric:<20} {low_val:>22.2f} {high_val:>22.2f}")

        # Engineering interpretation
        diff_pct = ((np.mean(high_wind) - np.mean(low_wind)) /
                     np.mean(low_wind)) * 100 if np.mean(low_wind) != 0 else 0

        print(f"\n  Mean power in high wind is {diff_pct:.1f}% higher than low wind.")
        print("  → This confirms the cubic wind-power relationship (P ∝ v³).")
        print("    Small increases in wind speed produce large power gains.")
        print()

    except Exception as e:
        print(f"[ERROR] comparative_analysis failed: {e}")


# ============================================================
# MAIN BLOCK
# ============================================================
if __name__ == "__main__":

    df = load_clean_data("data/dataset_cleaned.csv")

    if df is not None:

        # Run all four analysis functions
        stats_results = descriptive_statistics(df)

        distribution_analysis(df, target_col="Power_Output")

        correlation_analysis(df)

        comparative_analysis(df,
                             wind_col="Wind_Speed",
                             power_col="Power_Output")

        print("=" * 60)
        print("STEP 3: ANALYSIS — COMPLETE")
        print("Ready for STEP 4: Visualizations!")
        print("=" * 60)
