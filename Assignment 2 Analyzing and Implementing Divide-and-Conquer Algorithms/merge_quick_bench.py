# merge_quick_bench.py
import random, time, tracemalloc, statistics
from typing import List, Tuple
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------
# Divide-and-Conquer Algorithms
# ---------------------------

def merge_sort(arr: List[int]) -> List[int]:
    if len(arr) <= 1: return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return merge(left, right)

def merge(left: List[int], right: List[int]) -> List[int]:
    i = j = 0
    out = []
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    if i < len(left): out.extend(left[i:])
    if j < len(right): out.extend(right[j:])
    return out

def quick_sort_iterative(arr: List[int]) -> List[int]:
    """In-place quicksort using explicit stack + median-of-three pivot."""
    a = arr[:]
    stack = [(0, len(a)-1)]
    while stack:
        lo, hi = stack.pop()
        if lo < hi:
            p = partition(a, lo, hi)
            # Push larger side first to keep stack shallow
            if (p - 1 - lo) > (hi - (p + 1)):
                stack.append((lo, p-1))
                stack.append((p+1, hi))
            else:
                stack.append((p+1, hi))
                stack.append((lo, p-1))
    return a

def partition(a: List[int], lo: int, hi: int) -> int:
    mid = (lo + hi) // 2
    # median-of-three: place median at a[hi]
    if a[mid] < a[lo]: a[lo], a[mid] = a[mid], a[lo]
    if a[hi] < a[lo]: a[lo], a[hi] = a[hi], a[lo]
    if a[hi] < a[mid]: a[mid], a[hi] = a[hi], a[mid]
    a[mid], a[hi] = a[hi], a[mid]
    pivot = a[hi]
    i = lo
    for j in range(lo, hi):
        if a[j] <= pivot:
            a[i], a[j] = a[j], a[i]
            i += 1
    a[i], a[hi] = a[hi], a[i]
    return i

# ---------------------------
# Benchmark Harness
# ---------------------------

def benchmark_once(fn, data: List[int]) -> Tuple[float, float]:
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn(data)
    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert out == sorted(data), "Incorrect sort result"
    return (t1 - t0) * 1000.0, peak / 1024.0  # ms, KiB

def make_datasets(n: int, seed: int = 42):
    rng = random.Random(seed + n)
    random_data = [rng.randint(0, 10**6) for _ in range(n)]
    sorted_data = sorted(random_data)
    reverse_data = list(reversed(sorted_data))
    return {"random": random_data, "sorted": sorted_data, "reverse_sorted": reverse_data}

def plot_metric(df: pd.DataFrame, metric: str, ylabel: str, out_path: str):
    plt.figure()
    for dist in ["random", "sorted", "reverse_sorted"]:
        for alg in ["MergeSort", "QuickSortIterative"]:
            sub = df[(df["distribution"] == dist) & (df["algorithm"] == alg)]
            if not sub.empty:
                plt.plot(sub["n"], sub[metric], marker="o", label=f"{alg} - {dist}")
    plt.xlabel("Input size n")
    plt.ylabel(ylabel)
    plt.title(f"{ylabel} vs n (lower is better)")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def main():
    # Adjust sizes/repeats if your machine is slow or fast
    sizes = [1000, 5000, 10000]
    repeats = 3
    algs = {"MergeSort": merge_sort, "QuickSortIterative": quick_sort_iterative}

    rows = []
    for n in sizes:
        ds = make_datasets(n)
        for dist, data in ds.items():
            for name, fn in algs.items():
                ts = []; ms = []
                for _ in range(repeats):
                    t, m = benchmark_once(fn, data[:])
                    ts.append(t); ms.append(m)
                mu_t = sum(ts)/len(ts)
                mu_m = sum(ms)/len(ms)
                sd_t = (sum((x - mu_t)**2 for x in ts)/len(ts))**0.5
                sd_m = (sum((x - mu_m)**2 for x in ms)/len(ms))**0.5
                rows.append({
                    "n": n,
                    "distribution": dist,
                    "algorithm": name,
                    "time_ms_mean": mu_t,
                    "time_ms_stdev": sd_t,
                    "peak_kib_mean": mu_m,
                    "peak_kib_stdev": sd_m,
                })

    df = pd.DataFrame(rows)
    df.to_csv("dac_benchmarks.csv", index=False)
    plot_metric(df, "time_ms_mean", "Execution time (ms)", "time_vs_n.png")
    plot_metric(df, "peak_kib_mean", "Peak memory (KiB)", "memory_vs_n.png")
    print("Saved: dac_benchmarks.csv, time_vs_n.png, memory_vs_n.png")

if __name__ == "__main__":
    main()
