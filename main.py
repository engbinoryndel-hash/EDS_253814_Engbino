# ============================================================
# ============================================================


from STEP1_data_ingestion        import load_data, apply_time_filter
from STEP2_data_cleaning         import (load_filtered_data, report_missing_values,
                                         fix_data_types, handle_missing_values,
                                         remove_duplicates, remove_physical_outliers)
from STEP3_analysis              import (load_clean_data, descriptive_statistics,
                                         distribution_analysis, correlation_analysis,
                                         comparative_analysis)
from STEP4_static_visualizations import (plot_histogram, plot_scatter,
                                         plot_boxplot, plot_heatmap)
from STEP5_animations            import animate_power_trend, animate_histogram_buildup

import os

# ============================================================

# ============================================================
FILE_PATH    = "data/dataset_original.csv" 
TARGET_MONTH = 3                            
TARGET_YEAR  = 2018                         
TIME_COL     = "Timestamp"                  
# ============================================================

def main():

    
    os.makedirs("data",    exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    print("\n" + "=" * 60)
    print("   ENGINEERING DATA SYSTEMS PIPELINE — REN-01")
    print("   Power Curve Deviation | Wind Turbine SCADA")
    print("=" * 60 + "\n")

    # ----------------------------------------------------------
    # STEP 1: LOAD & FILTER BY TIME
    # ----------------------------------------------------------
    print(">>> RUNNING STEP 1: Data Ingestion\n")

    # 1a. Load the raw CSV file
    raw_df = load_data(FILE_PATH)

    # 1b. Stop the whole pipeline if file couldn't be loaded
    if raw_df is None:
        print("Pipeline stopped: could not load data.")
        return

    # 1c. Apply the time-based unique filter (your specific month/year)
    filtered_df = apply_time_filter(raw_df, TARGET_MONTH, TARGET_YEAR, TIME_COL)

    # 1d. Save filtered data so Step 2 can use it
    filtered_df.to_csv("data/step1_filtered.csv", index=False)

    # ----------------------------------------------------------
    # STEP 2: CLEAN THE DATA
    # ----------------------------------------------------------
    print(">>> RUNNING STEP 2: Data Cleaning\n")

    # 2a. Load what Step 1 saved
    df = load_filtered_data("data/step1_filtered.csv")

    # 2b. Show a report of missing values before we fix them
    report_missing_values(df)

    # 2c. Fix wrong data types first (text → numbers)
    df = fix_data_types(df)

    # 2d. Fill in any missing/blank values
    df = handle_missing_values(df)

    # 2e. Remove any rows that are 100% identical duplicates
    df = remove_duplicates(df)

    # 2f. Remove rows with physically impossible values
    df = remove_physical_outliers(df)

    # 2g. Save the cleaned dataset (this is also your submission file)
    df.to_csv("data/dataset_cleaned.csv", index=False)

    # ----------------------------------------------------------
    # STEP 3: STATISTICAL ANALYSIS
    # ----------------------------------------------------------
    print(">>> RUNNING STEP 3: Statistical Analysis\n")

    # 3a. Load the cleaned data
    df = load_clean_data("data/dataset_cleaned.csv")

    # 3b. Compute mean, median, std dev, variance for all columns
    descriptive_statistics(df)

    # 3c. Analyze the shape of the power output distribution
    distribution_analysis(df, target_col="Power_Output")

    # 3d. Check how variables relate to each other
    correlation_analysis(df)

    # 3e. Compare low wind vs high wind power output
    comparative_analysis(df, wind_col="Wind_Speed", power_col="Power_Output")

    # ----------------------------------------------------------
    # STEP 4: STATIC CHARTS 
    # ----------------------------------------------------------
    print(">>> RUNNING STEP 4: Static Visualizations\n")

    plot_histogram(df, col="Power_Output")                          # Chart 1
    plot_scatter(df,   x_col="Wind_Speed", y_col="Power_Output")   # Chart 2
    plot_boxplot(df,   wind_col="Wind_Speed", power_col="Power_Output") # Chart 3
    plot_heatmap(df)                                                # Chart 4

    # ----------------------------------------------------------
    # STEP 5: ANIMATED CHARTS 
    # ----------------------------------------------------------
    print(">>> RUNNING STEP 5: Animated Visualizations\n")

    animate_power_trend(df, power_col="Power_Output", time_col=TIME_COL)  # Anim 1
    animate_histogram_buildup(df, col="Wind_Speed")                        # Anim 2

    # ----------------------------------------------------------
    # DONE
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print("   PIPELINE COMPLETE — ALL OUTPUTS SAVED")
    print("   Check the outputs/ folder for all charts and GIFs")
    print("=" * 60)



if __name__ == "__main__":
    main()
