# ============================================================
# STEP 5: ANIMATED VISUALIZATIONS (Minimum 2 required)
# What this does: Creates 2 animations using Matplotlib:
#   Animation 1 — Power output trend over time (line chart)
#   Animation 2 — Animated histogram showing distribution build
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os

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
# FUNCTION: animate_power_trend()
# Purpose : Draws a line chart of power output over time,
#           adding one data point per frame.
#           This shows how power fluctuates across the day.
# ============================================================
def animate_power_trend(df, power_col="Power_Output", time_col=None):
    try:
        print("Building Animation 1: Power Output Over Time...")

        # --- Set up the x-axis (time) ---
        if time_col and time_col in df.columns:
            x_data = pd.to_datetime(df[time_col], errors='coerce')
            x_label = "Timestamp"
        else:
            # If there's no time column, just use row numbers
            x_data = np.arange(len(df))
            x_label = "Sample Index"

        if power_col not in df.columns:
            print(f"[WARNING] '{power_col}' not found. Skipping animation 1.")
            return

        y_data = df[power_col].fillna(0).to_numpy()

        # --- Limit to first 300 points so animation runs smoothly ---
        # (too many frames = very slow)
        MAX_POINTS = 300
        x_data = x_data[:MAX_POINTS]
        y_data = y_data[:MAX_POINTS]

        # --- Set up the figure ---
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.set_xlim(0, len(x_data))
        ax.set_ylim(y_data.min() - 50, y_data.max() + 50)
        ax.set_title('Power Output Trend Over Time (Animated)',
                     fontsize=14, fontweight='bold')
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(f'{power_col} (kW)', fontsize=11)
        ax.grid(alpha=0.3)

        # Create an empty line — we'll fill it in frame by frame
        line, = ax.plot([], [], color='steelblue', linewidth=1.5)

        # Text label in the top-left to show current value
        value_text = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                             fontsize=10, verticalalignment='top',
                             color='steelblue')

        # -------------------------------------------------------
        # INNER FUNCTION: init()
        # Called once at the start to "reset" the animation
        # -------------------------------------------------------
        def init():
            line.set_data([], [])
            value_text.set_text('')
            return line, value_text

        # -------------------------------------------------------
        # INNER FUNCTION: animate(frame)
        # Called once per frame. 'frame' = current frame number.
        # Each frame adds ONE more data point to the line.
        # -------------------------------------------------------
        def animate(frame):
            # Slice data from the start up to the current frame
            x_slice = np.arange(frame + 1)
            y_slice = y_data[:frame + 1]

            line.set_data(x_slice, y_slice)

            current_val = y_data[frame]
            value_text.set_text(f'Current: {current_val:.1f} kW')

            return line, value_text

        # --- Create the animation object ---
        anim = animation.FuncAnimation(
            fig,
            animate,                 # Function to call each frame
            init_func=init,          # Function to call at start
            frames=len(x_data),      # Total number of frames
            interval=30,             # Milliseconds between frames
            blit=True                # Only redraw changed parts (faster)
        )

        # --- Save as GIF ---
        save_path = "outputs/animation1_power_trend.gif"
        anim.save(save_path, writer='pillow', fps=30, dpi=100)
        plt.close()
        print(f"[Saved] Animation 1 → {save_path}")

    except Exception as e:
        print(f"[ERROR] animate_power_trend: {e}")


# ============================================================
# FUNCTION: animate_histogram_buildup()
# Purpose : Starts with an empty histogram and adds data
#           progressively. You can SEE the distribution form.
#           This is powerful for showing how data accumulates.
# ============================================================
def animate_histogram_buildup(df, col="Wind_Speed"):
    try:
        print("Building Animation 2: Histogram Distribution Build-Up...")

        if col not in df.columns:
            print(f"[WARNING] Column '{col}' not found. Skipping animation 2.")
            return

        data = df[col].dropna().to_numpy()

        # Limit frames for performance
        MAX_POINTS = 500
        data = data[:MAX_POINTS]

        # Pre-compute fixed bin edges so the chart doesn't rescale each frame
        bins    = 30
        bin_min = data.min()
        bin_max = data.max()
        bin_edges = np.linspace(bin_min, bin_max, bins + 1)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_xlim(bin_min, bin_max)
        ax.set_ylim(0, 1)            # Will be updated dynamically
        ax.set_title(f'Distribution Build-Up: {col} (Animated)',
                     fontsize=13, fontweight='bold')
        ax.set_xlabel(f'{col} (m/s)', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.grid(axis='y', alpha=0.3)

        # Text showing current sample count
        count_text = ax.text(0.98, 0.95, '', transform=ax.transAxes,
                             fontsize=10, ha='right', verticalalignment='top')

        # How many new data points to add per frame
        STEP = 10   # Add 10 rows per frame

        # -------------------------------------------------------
        # INNER FUNCTION: animate(frame)
        # -------------------------------------------------------
        def animate(frame):
            ax.cla()   # Clear the axes each frame (re-draw from scratch)

            # Data up to this frame
            n_points = (frame + 1) * STEP
            current_data = data[:n_points]

            # Compute histogram counts for current data
            counts, _ = np.histogram(current_data, bins=bin_edges)

            # Draw bars manually using ax.bar
            bar_width = bin_edges[1] - bin_edges[0]
            ax.bar(bin_edges[:-1], counts,
                   width=bar_width * 0.9,
                   color='steelblue', alpha=0.8, align='edge')

            # Add mean and median lines
            if len(current_data) > 1:
                ax.axvline(np.mean(current_data),   color='red',
                           linestyle='--', linewidth=1.5,
                           label=f'Mean = {np.mean(current_data):.2f}')
                ax.axvline(np.median(current_data), color='orange',
                           linestyle='--', linewidth=1.5,
                           label=f'Median = {np.median(current_data):.2f}')
                ax.legend(fontsize=9)

            ax.set_xlim(bin_min, bin_max)
            ax.set_ylim(0, max(counts.max() * 1.2, 1) if counts.max() > 0 else 1)
            ax.set_title(f'Distribution Build-Up: {col} (Animated)',
                         fontsize=13, fontweight='bold')
            ax.set_xlabel(f'{col} (m/s)', fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.grid(axis='y', alpha=0.3)
            ax.text(0.98, 0.95, f'n = {len(current_data)}',
                    transform=ax.transAxes, fontsize=10,
                    ha='right', va='top')

        n_frames = len(data) // STEP

        anim = animation.FuncAnimation(
            fig,
            animate,
            frames=n_frames,
            interval=80,     # Slightly slower so you can see it building
            blit=False        # blit=False needed when using ax.cla()
        )

        save_path = "outputs/animation2_histogram.gif"
        anim.save(save_path, writer='pillow', fps=15, dpi=100)
        plt.close()
        print(f"[Saved] Animation 2 → {save_path}")

    except Exception as e:
        print(f"[ERROR] animate_histogram_buildup: {e}")


# ============================================================
# MAIN BLOCK
# ============================================================
if __name__ == "__main__":

    df = load_clean_data("data/dataset_cleaned.csv")

    if df is not None:
        print("=" * 50)
        print("STEP 5: ANIMATED VISUALIZATIONS")
        print("=" * 50)

        # --- Change these column names to match YOUR dataset ---
        animate_power_trend(df,
                            power_col="Power_Output",
                            time_col="Timestamp")      # or None if no time col

        animate_histogram_buildup(df, col="Wind_Speed")

        print("\nAll animations saved to the 'outputs/' folder.")
        print("=" * 50)
        print("ALL 5 STEPS COMPLETE!")
        print("=" * 50)
