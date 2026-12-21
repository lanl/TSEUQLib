from run import *

def distribution_parameters(dist, mean, std):
    # K uses shape parameters directly, not mean/std.
    if dist == "K":
        rv_statistics(dist, mean, std)
        return mean, std


    if not np.isfinite([mean, std]).all() or std <= 0:

        raise ValueError(
            "Mean must be finite and "
            "standard deviation positive."
        )

    # NORMAL DISTRIBUTION
    if dist == "N":

        return mean, std

    # UNIFORM DISTRIBUTION
    if dist == "U":

        lower = mean - np.sqrt(3)*std
        upper = mean + np.sqrt(3)*std

        return lower, upper

    # LOGNORMAL DISTRIBUTION
    if dist == "LN":

        if mean <= 0:

            raise ValueError(
                "Lognormal mean must be positive."
            )

        v = np.log1p((std/mean)**2)

        log_mean = np.log(mean) - v/2
        log_std = np.sqrt(v)

        return log_mean, log_std

    # SYMMETRIC TRIANGULAR DISTRIBUTION
    if dist == "T":

        lower = mean - np.sqrt(6)*std
        upper = mean + np.sqrt(6)*std

        return lower, upper

    raise ValueError(
        f"Unsupported distribution: {dist}"
    )

# RANDOM VARIABLE SAMPLING
def draw_samples(seed):
    rng = np.random.default_rng(seed)
    samples = np.empty((len(RANDOM_VARIABLES), N_SAMPLES))

    for j, (name, dist, mean, std) in enumerate(RANDOM_VARIABLES):
        a, b = distribution_parameters(dist, mean, std)

        if dist == "N":
            values = rng.normal(a, b, N_SAMPLES)

        elif dist == "U":
            values = rng.uniform(a, b, N_SAMPLES)

        elif dist == "LN":
            values = rng.lognormal(a, b, N_SAMPLES)

        elif dist == "T":
            values = rng.triangular(a, (a+b)/2, b, N_SAMPLES)

        elif dist == "K":
            u = rng.random(N_SAMPLES)
            values = (-np.expm1(np.log1p(-u)/b))**(1/a)

        else:
            raise ValueError(f"Unsupported distribution: {dist}")

        samples[j] = values

    return samples

# DIRECT MONTE CARLO SIMULATION
def run_mcs_analytical():

    RESULTS.mkdir(parents=True, exist_ok=True)

    data = read_data()
    coordinates = data[COORD_COLUMN].to_numpy()
    n_var = len(RANDOM_VARIABLES)

    # Evaluate the analytical model.
    def evaluate(inputs, coordinate):
        inputs = np.asarray(inputs, dtype=float)

        i = point_index(coordinates, coordinate)
        point = data.iloc[i]

        values = np.asarray(
            reference_model(inputs, point),
            dtype=float
        )

        if inputs.ndim == 2:
            return np.broadcast_to(values, (inputs.shape[1],))

        return values.item()

    # Independent sample matrices for Sobol estimation.
    A = draw_samples(SEED)
    B = draw_samples(SEED + 1)

    results = []

    # COMPUTE STATISTICAL MOMENTS AND SOBOL INDICES
    for coordinate in coordinates:

        # Nominal response
        f0 = evaluate(rv_mean, coordinate)

        # Analytical model evaluations
        fA = evaluate(A, coordinate)
        fB = evaluate(B, coordinate)

        # Expected value
        mean = np.mean(fA)
        centered = fA - mean

        # Central moments
        moments = {
            k: np.mean(centered**k)
            for k in range(2, max(K_MAX, 2)+1)
        }

        variance = moments[2]

        # Skewness and Pearson kurtosis
        standardized = []

        if K_MAX >= 3:
            skewness = (
                moments[3]/variance**1.5
                if variance > 0 else np.nan
            )
            standardized.append(skewness)

        if K_MAX >= 4:
            kurtosis = (
                moments[4]/variance**2
                if variance > 0 else np.nan
            )
            standardized.append(kurtosis)

        # FIRST-ORDER AND TOTAL SOBOL INDICES
        first_order = []
        total_order = []

        for j in range(n_var):

            if variance <= 0:
                first_order.append(np.nan)
                total_order.append(np.nan)
                continue

            # First-order pick-freeze estimator
            hybrid = list(B)
            hybrid[j] = A[j]

            f_hybrid = evaluate(hybrid, coordinate)

            Si = np.mean(
                centered*(f_hybrid-fB)
            )/variance

            first_order.append(Si)

            # Total-effect Sobol estimator
            hybrid = list(A)
            hybrid[j] = B[j]

            f_hybrid = evaluate(hybrid, coordinate)

            STi = np.mean(
                (fA-f_hybrid)**2
            )/(2*variance)

            total_order.append(STi)

        results.append([
            coordinate,
            f0,
            mean,
            *[moments[k] for k in range(2, K_MAX+1)],
            *standardized,
            *first_order,
            *total_order
        ])

    # STORE STATISTICAL RESULTS
    columns = [
        "Coordinate",
        "f",
        "Expected Value",
        *[moment_name(k) for k in range(2, K_MAX+1)],
        *(["Skewness"] if K_MAX >= 3 else []),
        *(["Kurtosis"] if K_MAX >= 4 else []),
        *[f"S_{name}" for name in NAMES],
        *[f"ST_{name}" for name in NAMES]
    ]

    df = pd.DataFrame(results, columns=columns)

    # Combined contribution of all interaction effects.
    df["Interactions"] = (
        1.0 - df[[f"S_{name}" for name in NAMES]].sum(
            axis=1, skipna=False
        )
    )

    # HDMR AT THE REFERENCE POINT
    fA = evaluate(A, REFERENCE_POINT)
    fB = evaluate(B, REFERENCE_POINT)

    centered = fA - np.mean(fA)
    variance = np.var(fA)

    # Closed Sobol index for a subset of random variables.
    def closed(subset):

        if variance <= 0:
            return np.nan

        hybrid = list(B)

        for j in subset:
            hybrid[j] = A[j]

        f_hybrid = evaluate(hybrid, REFERENCE_POINT)

        return np.mean(
            centered*(f_hybrid-fB)
        )/variance

    # PARTIAL VARIANCES AND PARTIAL SOBOL INDICES
    partial = {}

    for k in range(1, n_var+1):

        for subset in combinations(range(n_var), k):

            closed_variance = (
                variance if k == n_var
                else closed(subset)*variance
            )

            lower_variance = sum(
                value
                for previous, value in partial.items()
                if set(previous) < set(subset)
            )

            partial[subset] = (
                closed_variance - lower_variance
            )

    # First-order and pairwise Sobol indices.
    def partial_sobol(subset):
        return (
            partial[subset]/variance
            if variance > 0 else np.nan
        )

    main = np.array([
        partial_sobol((j,))
        for j in range(n_var)
    ])

    pairs = np.array([
        partial_sobol((j, k))
        for j, k in PAIRS
    ])

    # SAVE HDMR RESULTS
    hdmr_rows = [
        [
            REFERENCE_POINT,
            len(subset),
            "+".join(NAMES[j] for j in subset),
            value,
            partial_sobol(subset)
        ]
        for subset, value in partial.items()
    ]

    pd.DataFrame(
        hdmr_rows,
        columns=[
            "Coordinate",
            "Interaction Order",
            "Subset",
            "Partial Variance",
            "Partial Sobol"
        ]
    ).to_csv(
        RESULTS/"mcs_hdmr.csv",
        index=False,
        float_format="%.17e"
    )

    # RESPONSE PREDICTIONS
    predictions = {
        coordinate: evaluate(
            A[:, :SCATTER_SAMPLES],
            coordinate
        )
        for coordinate in PREDICTION_POINTS
    }

    return (
        add_node_metadata(df, data),
        fA,
        np.r_[main, pairs],
        predictions
    )