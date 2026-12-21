from input import *
import pandas as pd
import re
from itertools import combinations
from math import factorial, prod
from time import process_time

SAMPLE_BATCH = 50000
CDF_POINTS = 4000
PDF_BINS = 150
SCATTER_SAMPLES = 10000
DPI = 300
SOBOL_MAX = 1.0

TSE_ORDERS = range(1, MAX_TSE_ORDER+1)
NAMES = [row[0] for row in RANDOM_VARIABLES]
rv_mean = np.array([rv_statistics(*row[1:])[0] for row in RANDOM_VARIABLES])
PAIRS = list(combinations(range(len(NAMES)), 2))
NODE_COLUMN = "node"
XYZ_COLUMNS = ("x", "y", "z")
VALUE_COLUMN = DERIVATIVE_SYMBOL = "f"
COORD_COLUMN = "Coordinate"
DERIVATIVE_PATTERN = r"d(?P<order>\d+){symbol}_(?P<terms>.+)"
PARAMETER_SEPARATOR = "_"

def reference_model(inputs, point):
    return analytical(inputs, np.hypot(point["x"], point["y"]))

def moment_name(k):
    return {2:"Variance", 3:"Third Central Moment", 4:"Fourth Central Moment"}.get(k, f"Central Moment {k}")

def select_rows(df):

    if RADIAL_LINE_ONLY:

        return (
            np.isclose(df["y"], 0)
            & (df["x"] >= 0)
        )

    return np.ones(len(df), dtype=bool)

def evaluation_coordinate(df):

    if RADIAL_LINE_ONLY:

        return np.hypot(df["x"], df["y"])

    return df[NODE_COLUMN]

def read_data():

    chunks = []

    required = [
        NODE_COLUMN,
        *XYZ_COLUMNS,
        VALUE_COLUMN
    ]

    for chunk in pd.read_csv(
        HERE / CSV_FILE,
        chunksize=1000
    ):

        missing = set(required) - set(chunk.columns)

        if missing:
            raise ValueError(
                f"Missing CSV columns: {missing}"
            )

        selected = chunk.loc[
            select_rows(chunk)
        ].copy()

        if len(selected):

            selected[COORD_COLUMN] = (
                evaluation_coordinate(selected)
            )

            chunks.append(selected)

    if not chunks:
        raise ValueError(
            "No evaluation points selected."
        )

    df = (
        pd.concat(chunks, ignore_index=True)
        .sort_values(COORD_COLUMN)
        .reset_index(drop=True)
    )

    if (
        df[COORD_COLUMN].duplicated().any()
        or df[NODE_COLUMN].duplicated().any()
    ):

        raise ValueError(
            "Evaluation coordinates and node IDs "
            "must be unique."
        )

    return df

def point_index(values, target):

    values = np.asarray(values)

    hits = np.flatnonzero(
        np.isclose(
            values,
            target,
            rtol=0,
            atol=1e-7
        )
    )

    if len(hits) != 1:

        raise ValueError(
            f"Expected one evaluation point matching {target}."
        )

    return int(hits[0])

def add_node_metadata(results, data):

    columns = [
        NODE_COLUMN,
        *XYZ_COLUMNS
    ]

    for j, col in enumerate(columns):

        results.insert(
            j,
            col,
            data[col].to_numpy()
        )

    return results


import sys
import subprocess
import warnings

warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning
)

# SAVE COMPUTATIONAL RESULTS
def save(prefix, df, values, predictions):

    RESULTS.mkdir(parents=True, exist_ok=True)

    # Statistical moments and Sobol indices
    df.to_csv(
        RESULTS / f"{prefix}_statistics.csv",
        index=False,
        float_format="%.17e"
    )

    values = np.asarray(values)  # Store native response units

    # PDF
    lo, hi = np.percentile(values, [0.1, 99.9])

    if hi <= lo:
        hi = lo + max(abs(lo)*1e-12, 1e-15)

    counts, edges = np.histogram(
        values,
        bins=PDF_BINS,
        range=(lo, hi)
    )

    pd.DataFrame({
        "Response": (edges[:-1] + edges[1:])/2,
        "Density": counts/(len(values)*np.diff(edges))
    }).to_csv(
        RESULTS / f"{prefix}_pdf.csv",
        index=False,
        float_format="%.17e"
    )

    # CDF
    n = len(values)

    tails = np.geomspace(
        1, max(1, n//2), 200
    ).astype(int)

    ranks = np.unique(np.r_[
        0,
        n-1,
        np.linspace(0, n-1, CDF_POINTS).astype(int),
        tails-1,
        n-tails
    ])

    ordered = np.sort(values)

    pd.DataFrame({
        "Response": ordered[ranks],
        "Probability": (ranks+0.5)/n
    }).to_csv(
        RESULTS / f"{prefix}_cdf.csv",
        index=False,
        float_format="%.17e"
    )

    # Response predictions
    pd.DataFrame({
        f"prediction_{j}": predictions[point]
        for j, point in enumerate(PREDICTION_POINTS)
    }).to_csv(
        RESULTS / f"{prefix}_predictions.csv",
        index=False,
        float_format="%.17e"
    )

    # Terminal output
    row = df.iloc[
        point_index(df[COORD_COLUMN], REFERENCE_POINT)
    ]

    if PRINT_EXPECTED_VALUE:
        print(
            f"{prefix} Expected value: "
            f"{row['Expected Value']:.10e}"
        )

    if prefix == "mcs":

        if PRINT_TOTAL_VARIANCE:
            print(
                f"{prefix} Total variance: "
                f"{row['Variance']:.10e}"
            )

        if PRINT_PARTIAL_SOBOL:
            print(row[[f"S_{n}" for n in NAMES]].to_string())

        if PRINT_PARTIAL_VARIANCE:
            print(
                row[[f"S_{n}" for n in NAMES]]
                * row["Variance"]
            )

    if PRINT_TOTAL_SOBOL:
        print(row[[f"ST_{n}" for n in NAMES]].to_string())

# SAVE CPU TIMING
def save_timing(order, repeat, timing):

    pd.DataFrame([{
        "Order": order,
        "Repeat": repeat,
        **timing
    }]).to_csv(
        RESULTS / f"cpu_order{order}_repeat{repeat}.csv",
        index=False,
        float_format="%.17e"
    )

# COMPUTATIONAL WORKER
def worker(order, repeat=1, benchmark_only=False):

    RESULTS.mkdir(parents=True, exist_ok=True)

    # CPU benchmarking only
    if benchmark_only:

        from tseuq import run_hypad_uq

        timing = run_hypad_uq(
            order,
            benchmark_only=True
        )

        save_timing(order, repeat, timing)
        return

    # Monte Carlo simulation
    if order == 0:

        from monte_carlo import run_mcs_analytical

        start = process_time()

        df, values, effects, predictions = (
            run_mcs_analytical()
        )

        cpu = process_time() - start
        prefix = "mcs"

    # HYPAD-OTI TSEUQ
    else:

        from tseuq import run_hypad_uq

        (
            df,
            values,
            effects,
            predictions,
            cpu,
            timing
        ) = run_hypad_uq(order)

        save_timing(order, repeat, timing)

        prefix = f"tseuq_order{order}"

    # Save numerical results
    save(prefix, df, values, predictions)

    # Save CPU time
    pd.DataFrame({
        "Order": [order],
        "Seconds": [cpu]
    }).to_csv(
        RESULTS / f"{prefix}_cpu.csv",
        index=False,
        float_format="%.17e"
    )

# RUN INDEPENDENT SUBPROCESS
def run_worker(order, repeat=1, benchmark_only=False):

    mode = (
        "--benchmark-worker"
        if benchmark_only
        else "--worker"
    )

    subprocess.run([
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        mode,
        str(order),
        str(repeat)
    ], check=True)

# CPU BENCHMARKING
def benchmark(orders, full=False):

    if CPU_REPEATS < 1:
        raise ValueError("CPU_REPEATS must be positive.")

    RESULTS.mkdir(parents=True, exist_ok=True)

    orders = list(orders)

    # Alternate execution order to reduce run-order bias
    for repeat in range(1, CPU_REPEATS+1):

        sequence = (
            orders if repeat % 2
            else orders[::-1]
        )

        for order in sequence:

            run_worker(
                order,
                repeat,
                benchmark_only=not(full and repeat == 1)
            )

            print(
                f"TSE order {order}, "
                f"CPU repeat {repeat}/{CPU_REPEATS} done.",
                flush=True
            )

    # Combine independent CPU measurements
    raw = pd.concat([
        pd.read_csv(
            RESULTS / f"cpu_order{o}_repeat{r}.csv"
        )
        for o in orders
        for r in range(1, CPU_REPEATS+1)
    ], ignore_index=True)

    raw.to_csv(
        RESULTS / "cpu_time_repeats.csv",
        index=False,
        float_format="%.17e"
    )

    # Median CPU time for each computational stage
    summary = (
        raw.groupby("Order")
        .median(numeric_only=True)
        .drop(columns="Repeat")
        .reset_index()
    )

    # CPU time variability
    spread = (
        raw.groupby("Order")["Total UQ"]
        .agg(["min", "max", "std"])
        .reset_index()
    )

    summary = summary.merge(
        spread,
        on="Order"
    ).rename(columns={
        "min": "Minimum UQ",
        "max": "Maximum UQ",
        "std": "Std UQ"
    })

    summary["Repeats"] = CPU_REPEATS

    summary.to_csv(
        RESULTS / "cpu_time_breakdown.csv",
        index=False,
        float_format="%.17e"
    )

    print(
        "\nCPU TIME SUMMARY\n",
        summary.to_string(index=False),
        flush=True
    )

    # Use median total UQ time
    times = summary[
        ["Order", "Total UQ"]
    ].rename(columns={
        "Total UQ": "Seconds"
    })

    # Update individual CPU files
    for row in times.itertuples(index=False):

        pd.DataFrame({
            "Order": [row.Order],
            "Seconds": [row.Seconds]
        }).to_csv(
            RESULTS / f"tseuq_order{row.Order}_cpu.csv",
            index=False,
            float_format="%.17e"
        )

    # Combined MCS and TSEUQ CPU times
    if full or set(orders) == set(TSE_ORDERS):

        mcs_file = RESULTS / "mcs_cpu.csv"

        if mcs_file.exists():

            times = pd.concat([
                pd.read_csv(mcs_file),
                times
            ], ignore_index=True)

        times.to_csv(
            RESULTS / "mcs_tseuq_cpu.csv",
            index=False,
            float_format="%.17e"
        )

# GENERATE ALL PLOTS
def generate_plots():

    from plot_results import main as build_report

    print("\nGenerating plots...", flush=True)

    build_report()

    print(
        f"All plots generated successfully:\n"
        f"{PLOTS.resolve()}",
        flush=True
    )

# MAIN PROGRAM
def main():

    if K_MAX < 2:
        raise ValueError(
            "K_MAX must be at least 2 for Sobol analysis."
        )

    RESULTS.mkdir(parents=True, exist_ok=True)

    # Random variable information
    if PRINT_INPUTS:

        print(
            pd.DataFrame(
                [(name, dist, *rv_statistics(dist, a, b))
                 for name, dist, a, b in RANDOM_VARIABLES],
                columns=[
                    "Parameter",
                    "Distribution",
                    "Mean",
                    "Standard Deviation"
                ]
            ).to_string(index=False),
            flush=True
        )

    # Monte Carlo simulation
    run_worker(0)

    print(
        "\nMonte Carlo sampling done.",
        flush=True
    )

    # TSEUQ computation and CPU benchmarking
    benchmark(TSE_ORDERS, full=True)

    # Remainder error computation
    from tseuq import save_remainder_errors

    save_remainder_errors()

    print(
        "\nRemainder error computation done.",
        flush=True
    )

    # Automatic plotting
    if RUN_PLOTS:
        generate_plots()

    print(
        f"\nAll computations completed.\n"
        f"Results saved in: {RESULTS.resolve()}",
        flush=True
    )

# PROGRAM EXECUTION
if __name__ == "__main__":

    args = sys.argv[1:]

    if args[:1] in (
        ["--worker"],
        ["--benchmark-worker"]
    ):

        worker(
            int(args[1]),
            int(args[2]) if len(args) > 2 else 1,
            benchmark_only=args[0] == "--benchmark-worker"
        )

    elif "--results-only" in args:

        generate_plots()

    elif args[:1] == ["--benchmark-only"]:

        orders = (
            [int(x) for x in args[1:]]
            or list(TSE_ORDERS)
        )

        if (
            len(set(orders)) != len(orders)
            or any(o not in TSE_ORDERS for o in orders)
        ):
            raise ValueError(
                "Provide distinct valid TSE orders."
            )

        benchmark(orders)

        if RUN_PLOTS:

            from plot_results import plot_cpu_breakdown

            plot_cpu_breakdown()

    else:

        main()