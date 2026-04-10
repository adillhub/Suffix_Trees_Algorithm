import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
import subprocess


CSV_FILE = "results.csv"
GRAPH_DIR = "graphs"  

def ensure_graph_dir():
    if not os.path.exists(GRAPH_DIR):
        os.makedirs(GRAPH_DIR, exist_ok=True)

def save_and_open(fig, filename):
    """
    Save figure into graphs/ and open it in an external viewer.
    """
    ensure_graph_dir()
    path = os.path.join(GRAPH_DIR, filename)
    fig.savefig(path)
    print(f"Saved: {path}")

   
    try:
        if os.name == "nt":  
            os.startfile(path)
        elif sys.platform == "darwin":  
            subprocess.call(["open", path])
        else:  
            subprocess.call(["xdg-open", path])
    except Exception as e:
        print(f"Could not auto-open {path}: {e}")

def load_data(csv_file):
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"CSV file '{csv_file}' not found.")
    df = pd.read_csv(csv_file)

    required_cols = {
        "input_size",
        "threads",
        "trial",
        "time_serial",
        "time_parallel",
        "mem_private_mb",
        "mem_shared_mb",
        "mem_other_mb",
    }
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required_cols}")

    numeric_cols = [
        "input_size",
        "threads",
        "trial",
        "time_serial",
        "time_parallel",
        "mem_private_mb",
        "mem_shared_mb",
        "mem_other_mb",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["input_size", "threads", "time_serial", "time_parallel"])
    return df

def plot_exec_time_bar(df):
    """
    1) Execution Time (Bar) - exec_time_bar.png
    Serial vs best parallel per input size (averaged over trials).
    """
    grouped = df.groupby("input_size")

    sizes = []
    serial_times = []
    best_parallel_times = []

    for size, group in grouped:
        size = int(size)
        sizes.append(size)

       
        serial_time = group["time_serial"].mean()
        serial_times.append(serial_time)

       
        parallel_group = group[group["threads"] > 1]
        if not parallel_group.empty:
            per_thread_mean = (
                parallel_group.groupby("threads")["time_parallel"].mean()
            )
            best_parallel = per_thread_mean.min()
        else:
            best_parallel = serial_time

        best_parallel_times.append(best_parallel)

    x = np.arange(len(sizes))
    width = 0.35

    fig = plt.figure()
    plt.bar(x - width / 2, serial_times, width, label="Serial")
    plt.bar(x + width / 2, best_parallel_times, width, label="Best Parallel (avg)")

    plt.xticks(x, [str(s) for s in sizes], rotation=45)
    plt.xlabel("Input Size (N)")
    plt.ylabel("Execution Time (seconds)")
    plt.title("Serial vs Best Parallel Execution Time (averaged over trials)")
    plt.legend()
    plt.tight_layout()

    save_and_open(fig, "exec_time_bar.png")
    plt.close(fig)

def plot_speedup_and_efficiency(df):
    """
    Plot Speedup and Efficiency vs Threads for ALL input sizes.
    Each input size will have its own line.
    """
    input_sizes = sorted(df["input_size"].unique())

    
    fig1 = plt.figure()
    for size in input_sizes:
        subset = df[df["input_size"] == size]

        
        agg = subset.groupby("threads").agg(
            time_parallel=("time_parallel", "mean"),
            time_serial=("time_serial", "mean"),
        ).reset_index()

        threads = agg["threads"].values
        parallel_times = agg["time_parallel"].values
        serial_time = agg["time_serial"].mean()

        speedup = serial_time / parallel_times

        plt.plot(threads, speedup, marker="o", label=f"N={size}")

    plt.xlabel("Number of Threads")
    plt.ylabel("Speedup (T_serial / T_parallel)")
    plt.title("Speedup vs Threads (multiple input sizes)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    save_and_open(fig1, "speedup_line_all_sizes.png")
    plt.close(fig1)

    fig2 = plt.figure()
    for size in input_sizes:
        subset = df[df["input_size"] == size]

        agg = subset.groupby("threads").agg(
            time_parallel=("time_parallel", "mean"),
            time_serial=("time_serial", "mean"),
        ).reset_index()

        threads = agg["threads"].values
        parallel_times = agg["time_parallel"].values
        serial_time = agg["time_serial"].mean()

        speedup = serial_time / parallel_times
        efficiency = speedup / threads

        plt.plot(threads, efficiency, marker="o", label=f"N={size}")

    plt.xlabel("Number of Threads")
    plt.ylabel("Efficiency (Speedup / Threads)")
    plt.title("Parallel Efficiency vs Threads (multiple input sizes)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    save_and_open(fig2, "efficiency_line_all_sizes.png")
    plt.close(fig2)


def plot_memory_pie(df):
    """
    4) Memory (Pie) - memory_pie.png
    Hybrid memory distribution for the largest input size and highest thread count,
    averaged over the 3 trials.
    """
    max_size = df["input_size"].max()
    max_threads = df["threads"].max()

    subset = df[(df["input_size"] == max_size) & (df["threads"] == max_threads)]
    if subset.empty:
        print("No data for memory pie chart; skipping.")
        return

    mem_private = subset["mem_private_mb"].mean()
    mem_shared = subset["mem_shared_mb"].mean()
    mem_other = subset["mem_other_mb"].mean()

    labels = ["Private / Local (per-thread)", "Shared (global structures)", "Other"]
    sizes = [mem_private, mem_shared, mem_other]

    total = sum(sizes)
    if total <= 0 or not np.all(np.isfinite(sizes)):
        print("Memory values invalid; skipping memory pie chart.")
        return

    fig = plt.figure()
    plt.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=140)
    plt.title(f"Hybrid Memory Distribution (N={int(max_size)}, threads={int(max_threads)})")
    plt.tight_layout()
    save_and_open(fig, "memory_pie.png")
    plt.close(fig)

def plot_best_threads(df):
    """
    Bar chart comparing speedup for each thread count grouped by input size.
    X-axis = input size
    Bar groups represent thread counts.
    """
    input_sizes = sorted(df["input_size"].unique())
    threads_sorted = sorted(df["threads"].unique())

    num_sizes = len(input_sizes)
    num_threads = len(threads_sorted)
    bar_width = 0.12  

    fig = plt.figure()

   
    x_positions = np.arange(num_sizes)

    for idx, t in enumerate(threads_sorted):
        subset = df[df["threads"] == t]

       
        agg = subset.groupby("input_size").agg(
            time_parallel=("time_parallel", "mean"),
            time_serial=("time_serial", "mean")
        ).reset_index()

        serial_time = agg["time_serial"].values
        parallel_times = agg["time_parallel"].values
        speedup = serial_time / parallel_times

        offset = (idx - num_threads/2) * bar_width

        plt.bar(
            x_positions + offset,
            speedup,
            width=bar_width,
            label=f"T={t}"
        )

    plt.xticks(x_positions, [str(s) for s in input_sizes], rotation=45)
    plt.xlabel("Input Size (N)")
    plt.ylabel("Speedup (T_serial / T_parallel)")
    plt.title("Speedup vs Input Size (Bars grouped by Thread Count)")
    plt.legend(title="Threads", bbox_to_anchor=(1.02,1), loc="upper left")
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    save_and_open(fig, "best_threads.png")
    plt.close(fig)


def main():
    df = load_data(CSV_FILE)

    # 1) Execution Time (Bar)
    plot_exec_time_bar(df)

    # 2 & 3) Speedup (Line) + Efficiency (Line)
    plot_speedup_and_efficiency(df)

    # 4) Memory (Pie)
    plot_memory_pie(df)

    # 5) Best-performing thread count per input size
    plot_best_threads(df)

if __name__ == "__main__":
    main()
