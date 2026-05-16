# ============================================================
# STEP 4: STATIC VISUALIZATIONS (Minimum 3 required)
# What this does: Creates and saves 3 different chart types:
#   1. Histogram      — shows distribution of power output
#   2. Scatter plot   — shows wind speed vs power output
#   3. Box plot       — compares high vs low wind groups
#   4. Heatmap        — shows correlation between all variables
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

# Make sure outputs folder exists
os.makedirs("outputs", exist_ok=True)


# ============================================================
# FUNCTION: load_clean_data()
# ============================================================
def load_clean_data(file_path="data/dataset_cleaned.csv"):
    try:
        df = pd.read_csv(file_path)
        print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns\n")
        return df
    except Exception as e:
        print(f"[ERROR] {e}")
        return None


# ============================================================
# FUNCTION: plot_histogram()
# Purpose : Shows the frequency distribution of power output.
#           Tells you: what power levels occur most often?
# ============================================================
def plot_histogram(df, col="Power_Output"):
    try:
        if col not in df.columns:
            print(f"[WARNING] Column '{col}' not found. Skipping histogram.")
            return

        data = df[col].dropna().to_numpy()

        fig, ax = plt.subplots(figsize=(10, 6))

        # --- Draw the histogram ---
        # bins=30 means we divide the data into 30 equal-width bars
        ax.hist(data, bins=30, color='steelblue', edgecolor='white', alpha=0.85)

        # --- Add reference lines for Mean and Median ---
        mean_val   = np.mean(data)
        median_val = np.median(data)

        ax.axvline(mean_val,   color='red',    linestyle='--', linewidth=1.8,
                   label=f'Mean = {mean_val:.1f} kW')
        ax.axvline(median_val, color='orange', linestyle='--', linewidth=1.8,
                   label=f'Median = {median_val:.1f} kW')

        # --- Labels and formatting ---
        ax.set_title(f'Distribution of {col} — Wind Turbine Power Output',
                     fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel(f'{col} (kW)', fontsize=12)
        ax.set_ylabel('Frequency (Number of Observations)', fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = "outputs/plot1_histogram.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[Saved] Histogram → {save_path}")

    except Exception as e:
        print(f"[ERROR] plot_histogram: {e}")


# ============================================================
# FUNCTION: plot_scatter()
# Purpose : Shows the relationship between wind speed and
#           power output. Expected: S-shaped power curve.
# ============================================================
def plot_scatter(df, x_col="Wind_Speed", y_col="Power_Output"):
    try:
        if x_col not in df.columns or y_col not in df.columns:
            print(f"[WARNING] Missing column(s). Skipping scatter plot.")
            return

        x = df[x_col].dropna()
        y = df[y_col].dropna()

        # Align the two series (same indices)
        common_idx = x.index.intersection(y.index)
        x = x.loc[common_idx].to_numpy()
        y = y.loc[common_idx].to_numpy()

        fig, ax = plt.subplots(figsize=(10, 6))

        # --- Draw scatter points ---
        # alpha=0.3 makes overlapping dots semi-transparent (easier to read)
        ax.scatter(x, y, alpha=0.3, s=8, color='steelblue')

        # --- Add a trend line using NumPy polynomial fit ---
        # np.polyfit fits a curve to the data
        # deg=3 = cubic curve (matches the wind-power P ∝ v³ relationship)
        try:
            z   = np.polyfit(x, y, deg=3)     # Compute coefficients
            p   = np.poly1d(z)                 # Create polynomial function
            x_line = np.linspace(x.min(), x.max(), 300)
            ax.plot(x_line, p(x_line), color='red', linewidth=2,
                    label='Cubic Trend (P ∝ v³)')
        except Exception:
            pass  # Trend line is optional; skip if it fails

        ax.set_title(f'{y_col} vs {x_col} — Wind Turbine Power Curve',
                     fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel(f'{x_col} (m/s)', fontsize=12)
        ax.set_ylabel(f'{y_col} (kW)',  fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)

        plt.tight_layout()
        save_path = "outputs/plot2_scatter.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[Saved] Scatter Plot → {save_path}")

    except Exception as e:
        print(f"[ERROR] plot_scatter: {e}")


# ============================================================
# FUNCTION: plot_boxplot()
# Purpose : Compares power output in LOW vs HIGH wind periods.
#           The box shows the middle 50% of values (IQR).
#           The line inside = median. Dots = outliers.
# ============================================================
def plot_boxplot(df, wind_col="Wind_Speed", power_col="Power_Output"):
    try:
        if wind_col not in df.columns or power_col not in df.columns:
            print("[WARNING] Missing column(s). Skipping boxplot.")
            return

        median_wind = np.median(df[wind_col].dropna())

        low_wind  = df[df[wind_col] <  median_wind][power_col].dropna().to_numpy()
        high_wind = df[df[wind_col] >= median_wind][power_col].dropna().to_numpy()

        fig, ax = plt.subplots(figsize=(8, 7))

        # --- Draw the box plots ---
        bp = ax.boxplot(
            [low_wind, high_wind],
            labels=[f'Low Wind\n(< {median_wind:.1f} m/s)',
                    f'High Wind\n(≥ {median_wind:.1f} m/s)'],
            patch_artist=True,          # Fill boxes with color
            showfliers=True,            # Show outlier dots
            medianprops=dict(color='red', linewidth=2)
        )

        # Color the two boxes differently
        bp['boxes'][0].set_facecolor('#AED6F1')  # Light blue = low wind
        bp['boxes'][1].set_facecolor('#F9E79F')  # Light yellow = high wind

        ax.set_title('Power Output Distribution: Low Wind vs High Wind',
                     fontsize=13, fontweight='bold', pad=15)
        ax.set_ylabel(f'{power_col} (kW)', fontsize=12)
        ax.set_xlabel('Wind Speed Group', fontsize=12)
        ax.grid(axis='y', alpha=0.3)

        plt.tight_layout()
        save_path = "outputs/plot3_boxplot.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[Saved] Box Plot → {save_path}")

    except Exception as e:
        print(f"[ERROR] plot_boxplot: {e}")


# ============================================================
# FUNCTION: plot_heatmap()
# Purpose : Shows correlations between ALL numeric variables
#           as a color grid. Dark = strong, light = weak.
# ============================================================
def plot_heatmap(df):
    try:
        # Only use numeric columns
        numeric_df = df.select_dtypes(include=[np.number])

        if numeric_df.shape[1] < 2:
            print("[WARNING] Not enough numeric columns for heatmap.")
            return

        # Compute correlation matrix using NumPy
        corr_matrix = np.corrcoef(numeric_df.T)
        col_names   = list(numeric_df.columns)

        fig, ax = plt.subplots(figsize=(11, 9))

        # --- Draw heatmap using imshow (like a colored grid) ---
        im = ax.imshow(corr_matrix, cmap='RdYlGn', vmin=-1, vmax=1)

        # --- Add a color bar legend on the right ---
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Pearson r', fontsize=11)

        # --- Label each axis with column names ---
        ax.set_xticks(range(len(col_names)))
        ax.set_yticks(range(len(col_names)))
        ax.set_xticklabels(col_names, rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(col_names, fontsize=9)

        # --- Print the r value inside each cell ---
        for i in range(len(col_names)):
            for j in range(len(col_names)):
                r_val = corr_matrix[i, j]
                # Use black text for light cells, white for dark
                text_color = 'black' if abs(r_val) < 0.7 else 'white'
                ax.text(j, i, f"{r_val:.2f}",
                        ha='center', va='center',
                        fontsize=8, color=text_color)

        ax.set_title('Correlation Heatmap — Wind Turbine SCADA Variables',
                     fontsize=13, fontweight='bold', pad=15)

        plt.tight_layout()
        save_path = "outputs/plot4_heatmap.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[Saved] Heatmap → {save_path}")

    except Exception as e:
        print(f"[ERROR] plot_heatmap: {e}")


# ============================================================
# MAIN BLOCK
# ============================================================
if __name__ == "__main__":

    df = load_clean_data("data/dataset_cleaned.csv")

    if df is not None:
        print("=" * 50)
        print("STEP 4: STATIC VISUALIZATIONS")
        print("=" * 50)

        plot_histogram(df, col="Power_Output")
        plot_scatter(df,   x_col="Wind_Speed", y_col="Power_Output")
        plot_boxplot(df,   wind_col="Wind_Speed", power_col="Power_Output")
        plot_heatmap(df)

        print("\nAll static plots saved to the 'outputs/' folder.")
        print("Ready for STEP 5: Animated Graphs!")
