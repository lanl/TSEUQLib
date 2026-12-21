import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run import *
import re
from monte_carlo import draw_samples, distribution_parameters

def read_derivative_terms(data, TSE_ORDER):
    PARAMETERS = [row[0] for row in RANDOM_VARIABLES]
    n_var = len(PARAMETERS)
    names_pattern = "|".join(re.escape(name) for name in sorted(PARAMETERS, key=len, reverse=True))
    token_pattern = rf"(?P<name>{names_pattern})(?P<power>[1-9]\d*)"
    # RECONSTRUCT TAYLOR SERIES FROM CSV DERIVATIVES
    # Each column contains a raw derivative, not a Taylor coefficient.
    # Divide by the product of the individual exponent factorials.
    terms = {}
    for col in data.columns:
        match = re.fullmatch(DERIVATIVE_PATTERN.format(symbol=re.escape(DERIVATIVE_SYMBOL)), col)
        if not match or int(match["order"]) > TSE_ORDER:
            continue
        powers = [0]*n_var
        for token in match["terms"].split(PARAMETER_SEPARATOR):
            m = re.fullmatch(token_pattern, token)
            if m is None: raise ValueError(f"Invalid derivative token: {token}")
            name, power = m["name"], m["power"]
            if name not in PARAMETERS or int(power) < 1 or powers[PARAMETERS.index(name)]:
                raise ValueError(f"Invalid derivative column: {col}")
            powers[PARAMETERS.index(name)] = int(power)
        if sum(powers) != int(match["order"]) or tuple(powers) in terms:
            raise ValueError(f"Invalid or duplicate derivative: {col}")
        terms[tuple(powers)] = col
    from math import comb
    if len(terms) != comb(n_var+TSE_ORDER,TSE_ORDER)-1:
        raise ValueError("Missing derivative columns: provide all pure and mixed derivatives, including zeros")
    columns = list(terms.values())
    return terms, data[columns].to_numpy(), data[VALUE_COLUMN].to_numpy()

def construct_oti_basis(terms, TSE_ORDER):
    import pyoti.sparse as oti
    oti.set_printoptions(terms_print=-1)
    n_var = len(RANDOM_VARIABLES)
    # Precompute OTI monomials once for all nodes.
    e = [oti.e(j+1, order=TSE_ORDER) for j in range(n_var)]
    monomials = []
    for powers in terms:
        term = 1.0
        for j, power in enumerate(powers):
            if power:
                term = term * e[j]**power
        monomials.append(term / prod(factorial(power) for power in powers))
    return e, monomials

def construct_hypad_tse(nominal, derivatives, e, monomials):
    """f = f0 + sum(D^alpha f / alpha! * e^alpha)."""
    y = float(nominal) + 0.0*e[0]
    for value, term in zip(derivatives, monomials):
        if value != 0.0:
            y = y + float(value)*term
    return y

def sample_tse(nominal, terms, derivatives, samples):
    """Evaluate the same Taylor polynomial on random inputs for PDF/CDF."""
    delta = samples - rv_mean[:, None]
    values = np.full(samples.shape[1], nominal, dtype=float)
    for powers, derivative in zip(terms, derivatives):
        if derivative == 0.0:
            continue
        term = derivative / prod(factorial(k) for k in powers)
        for j, k in enumerate(powers):
            if k:
                term = term * delta[j]**k
        values += term
    return values

# HYPAD-OTI UQ: EXACT POLYNOMIAL MOMENTS VIA TSEUQLIB
def safe_sobol(oti_mu, y, order):
    variance = float(oti_mu.central_moment(y, 2).real)
    if variance > 0:
        return oti_mu.sobol_indices(y)
    # A constant polynomial has zero partial variances; indices are undefined.
    sizes = {k: len(list(combinations(range(len(NAMES)), k)))
             for k in range(1, min(order, len(NAMES))+1)}
    return ({k: [np.nan]*n for k,n in sizes.items()},
            {k: [0.0]*n for k,n in sizes.items()},
            {k: [0.0]*n for k,n in sizes.items()})

def run_hypad_uq(TSE_ORDER, benchmark_only=False):
    start = process_time()
    import tseuqlib.oti_util as uoti
    import tseuqlib.oti_moments as moti
    import tseuqlib.rv_moments as rv
    PARAMETERS = [row[0] for row in RANDOM_VARIABLES]
    rv_pdf_name = np.array([row[1] for row in RANDOM_VARIABLES])
    n_var = len(PARAMETERS)
    data = read_data()
    r_values = data[COORD_COLUMN].to_numpy()
    N_POINTS = len(data)
    compute_sobol = K_MAX >= 2
    terms, derivatives, nominal = read_derivative_terms(data, TSE_ORDER)
    timing = {"Initialization": process_time() - start}
    t = process_time()
    e, monomials = construct_oti_basis(terms, TSE_ORDER)
    # RANDOM VARIABLE PARAMETERS
    rv_a = np.empty(n_var)
    rv_b = np.empty(n_var)
    for j, (name, dist, mean, std) in enumerate(RANDOM_VARIABLES):
        if dist == "K":
            rv_a[j], rv_b[j] = mean, std  # Kumaraswamy shape parameters
        else:
            a, b = rv.get_pdf_params([dist], [mean], [std])
            rv_a[j], rv_b[j] = a[0], b[0]
    rv_params = rv.rv_mean_from_ab([
        rv_pdf_name,
        rv_a,
        rv_b
    ])
    # RANDOM VARIABLE CENTRAL MOMENTS
    # Required input moments depend on both TSE order
    # and maximum requested central moment.
    rv_moments_order = TSE_ORDER*K_MAX
    rv_moments = rv.rv_central_moments(
        rv_params,
        rv_moments_order
    )
    rv_moments.compute_central_moments()
    rv_mu = rv_moments.rv_mu
    # Joint moments of independent random variables
    rv_mu_joint = uoti.build_rv_joint_moments(rv_mu)
    # INITIALIZE TSEUQLIB
    oti_mu = moti.tse_uq(n_var, rv_mu_joint)
    # INITIALIZE RESULTS
    nominal_values = np.zeros(N_POINTS)
    mean_values = np.zeros(N_POINTS)
    # Automatically initialize requested central moments
    central_moments = {
        k: np.zeros(N_POINTS)
        for k in range(2, K_MAX+1)
    }
    if K_MAX >= 3:
        skewness_values = np.zeros(N_POINTS)
    if K_MAX >= 4:
        kurtosis_values = np.zeros(N_POINTS)
    if compute_sobol:
        sobol_values = np.zeros((N_POINTS, n_var))
    effect_rows = []
    total_indices = np.zeros((N_POINTS,n_var))
    timing["UQ preparation"] = process_time() - t
    stages = ["TSE construction", "Expected value", "Central moments", "Sobol indices"]
    timing.update(dict.fromkeys(stages, 0.0))
    loop_start = process_time()
    # COMPUTE UQ STATISTICS
    for i, r in enumerate(r_values):
        # Nominal response
        nominal_values[i] = nominal[i]
        # Construct Taylor series using OTI
        t = process_time()
        y = construct_hypad_tse(nominal[i], derivatives[i], e, monomials)
        timing["TSE construction"] += process_time() - t
        # Expected value
        t = process_time()
        mean = oti_mu.expectation(y).real
        mean_values[i] = mean
        timing["Expected value"] += process_time() - t
        t = process_time()
        # Automatically compute requested central moments
        for k in range(2, K_MAX+1):
            central_moments[k][i] = (
                oti_mu.central_moment(y, k).real
            )
        # Skewness
        if K_MAX >= 3:
            mu2 = central_moments[2][i]
            mu3 = central_moments[3][i]
            skewness_values[i] = (
                mu3/mu2**1.5 if mu2 > 0 else np.nan
            )
        # Kurtosis
        if K_MAX >= 4:
            mu2 = central_moments[2][i]
            mu4 = central_moments[4][i]
            kurtosis_values[i] = (
                mu4/mu2**2 if mu2 > 0 else np.nan
            )
        timing["Central moments"] += process_time() - t
        # Sobol indices
        t = process_time()
        if compute_sobol:
            sobol, Vy_hdmr, f_hdmr = safe_sobol(oti_mu, y, TSE_ORDER)
            for k in range(1,min(TSE_ORDER,n_var)+1):
                for j, subset in enumerate(combinations(range(n_var),k)):
                    v = float(Vy_hdmr[k][j].real)
                    si = float(sobol[k][j].real)
                    effect_rows.append([r, k, "+".join(NAMES[q] for q in subset), v, si])
                    for q in subset: total_indices[i,q] += si
            for j in range(n_var):
                sobol_values[i, j] = sobol[1][j].real
        timing["Sobol indices"] += process_time() - t
    timing["UQ computation"] = process_time() - loop_start
    timing["Other loop overhead"] = max(0.0, timing["UQ computation"] - sum(timing[k] for k in stages))
    timing["Total UQ"] = timing["UQ preparation"] + timing["UQ computation"]
    timing["Evaluation points"] = N_POINTS
    if benchmark_only:
        return timing
    RESULTS.mkdir(parents=True, exist_ok=True)
    # STORE UQ RESULTS IN MEMORY
    results = pd.DataFrame({
        "Coordinate": r_values,
        "f": nominal_values,
        "Expected Value": mean_values
    })
    # Central moment column names
    moment_names = {
        2: "Variance", #First Central Moments
        3: "Third Central Moment",
        4: "Fourth Central Moment"
    }
    # Automatically save requested central moments
    for k in range(2, K_MAX+1):
        name = moment_names.get(k, f"Central Moment {k}")
        results[name] = central_moments[k]
    # Standardized moments
    if K_MAX >= 3:
        results["Skewness"] = skewness_values
    if K_MAX >= 4:
        results["Kurtosis"] = kurtosis_values
    # First-order Sobol indices
    if compute_sobol:
        for j, parameter in enumerate(PARAMETERS):
            results[f"S_{parameter}"] = sobol_values[:, j]
        results["Interactions"] = 1.0 - sobol_values.sum(axis=1)
    for j,n in enumerate(NAMES):
        results[f"ST_{n}"] = total_indices[:,j]
    pd.DataFrame(effect_rows,columns=["Coordinate","Interaction Order","Subset","Partial Variance","Partial Sobol"]).to_csv(RESULTS/f"tseuq_order{TSE_ORDER}_hdmr.csv",index=False,float_format="%.17e")
    # Evaluate the same Taylor polynomial on shared MCS inputs for PDF/CDF.
    i = point_index(r_values, REFERENCE_POINT)
    if not np.isclose(r_values[i], REFERENCE_POINT):
        raise ValueError("REFERENCE_POINT must match an evaluation coordinate.")
    if PRINT_TSE_EXPANSION:
        print(f"\nTSE order {TSE_ORDER}, point = {r_values[i]:g}")
        print(construct_hypad_tse(nominal[i], derivatives[i], e, monomials), flush=True)
    y = construct_hypad_tse(nominal[i], derivatives[i], e, monomials)
    sobol, Vy_hdmr, f_hdmr = safe_sobol(oti_mu, y, TSE_ORDER)
    if any((PRINT_HDMR, PRINT_PARTIAL_VARIANCE, PRINT_TOTAL_VARIANCE, PRINT_PARTIAL_SOBOL)):
        print_hdmr(TSE_ORDER, r_values[i], y, oti_mu,
                   sobol, Vy_hdmr, f_hdmr)
    main = [v.real for v in sobol[1]]
    pairs = [v.real for v in sobol[2]] if TSE_ORDER >= 2 and len(NAMES) >= 2 else [0.0]*len(PAIRS)
    cpu = timing["Total UQ"]
    inputs = draw_samples(SEED)
    values = np.empty(inputs.shape[1])
    for lo in range(0, len(values), SAMPLE_BATCH):
        hi = min(lo + SAMPLE_BATCH, len(values))
        values[lo:hi] = sample_tse(nominal[i], terms, derivatives[i], inputs[:, lo:hi])
    predictions = {}
    for r in PREDICTION_POINTS:
        j = point_index(r_values, r)
        if not np.isclose(r_values[j], r):
            raise ValueError(f"Prediction point {r} must match an evaluation coordinate.")
        predictions[r] = sample_tse(nominal[j], terms, derivatives[j], inputs[:, :SCATTER_SAMPLES])
    return add_node_metadata(results, data), values, np.r_[main, pairs], predictions, cpu, timing

def print_hdmr(order, radius, y, oti_mu, sobol, Vy_hdmr, f_hdmr):
    """Print the ANOVA-HDMR of the existing TSE at the selected node."""
    import pyoti.sparse as oti

    oti.set_printoptions(terms_print=-1)
    parameters = [row[0] for row in RANDOM_VARIABLES]
    n_var = len(parameters)

    print("\n" + "="*80)
    print(f"HDMR OF TSE ORDER {order}")
    print(f"Evaluation coordinate = {radius:g}")
    print("="*80)
    print("\nCONSTANT COMPONENT")
    if PRINT_HDMR: print(f"f0 = {oti_mu.expectation(y).real:.10e}")

    total_variance = 0.0
    main_variance = 0.0
    interaction_variance = 0.0
    total_sobol = 0.0
    for k in range(1, min(order, n_var) + 1):
        print("\n" + "-"*80)
        print(f"{k}-VARIABLE HDMR COMPONENT FUNCTIONS")
        print("-"*80)
        subsets = list(combinations(range(n_var), k))
        for j, subset in enumerate(subsets):
            names = ",".join(parameters[p] for p in subset)
            component = f_hdmr[k][j]
            variance = float(Vy_hdmr[k][j].real)
            index = float(sobol[k][j].real)
            if PRINT_HDMR: print(f"\nf_({names}) =", component)
            if PRINT_PARTIAL_VARIANCE: print(f"Partial variance = {variance:.10e}")
            if PRINT_PARTIAL_SOBOL: print(f"Sobol index = {index:.10e}")
            total_variance += variance
            if k == 1:
                main_variance += variance
            else:
                interaction_variance += variance
            total_sobol += index

    direct_variance = float(oti_mu.central_moment(y, 2).real)
    if PRINT_TOTAL_VARIANCE:
        print(f"Total variance (HDMR) = {total_variance:.10e}; direct = {direct_variance:.10e}")
        print(f"Sum of partial Sobol indices = {total_sobol:.10e}")

def save_remainder_errors():
    """Compare nested TSE metric differences against analytical MCS."""
    orders = range(1, MAX_TSE_ORDER+1)
    subsets = ["+".join(t) for k in range(1,len(NAMES)+1) for t in combinations(NAMES,k)]
    def at(df):
        rows = df.loc[np.isclose(df.Coordinate,REFERENCE_POINT)]
        if len(rows)!=1: raise ValueError(f"Expected one row at coordinate {REFERENCE_POINT}")
        return rows.iloc[0]
    metrics = ['Expected Value','Variance'] + [moment_name(k) for k in range(3,K_MAX+1)]
    def load(prefix, order):
        row = at(pd.read_csv(RESULTS/f'{prefix}_statistics.csv'))
        h = pd.read_csv(RESULTS/f'{prefix}_hdmr.csv')
        lookup = h.loc[np.isclose(h.Coordinate,REFERENCE_POINT)].set_index('Subset')['Partial Variance'].to_dict()
        out = {m:row[m] for m in metrics}
        out.update({'V_'+t:lookup[t] if len(t.split('+'))<=order else 0.0 for t in subsets})
        return out
    reference = load('mcs',len(NAMES))
    values = {n:load(f'tseuq_order{n}',n) for n in orders}
    nominal = at(pd.read_csv(RESULTS/'tseuq_order1_statistics.csv'))['f']
    values[0] = {m:nominal if m=='Expected Value' else 0.0 for m in reference}
    rows=[]
    for metric in reference:
        for n in range(MAX_TSE_ORDER):
            base=values[n][metric]
            error=reference[metric]-base
            row={'Coordinate':REFERENCE_POINT,'Metric':metric,'n':n,'Reference (MCS)':reference[metric],'Base metric':base,'Reference error':error}
            for m in range(1,MAX_TSE_ORDER-n+1):
                est=values[n+m][metric]-base
                row[f'Remainder m={m}']=est
                row[f'Absolute error m={m}']=abs(error-est)
            rows.append(row)
    df=pd.DataFrame(rows)
    cols=['Coordinate','Metric','n']+[f'Absolute error m={m}' for m in range(1,MAX_TSE_ORDER+1)]
    df.to_csv(RESULTS/'remainder_error_details.csv',index=False,float_format='%.10e',na_rep='-')
    df[cols].to_csv(RESULTS/'remainder_error_table.csv',index=False,float_format='%.10e',na_rep='-')
    if PRINT_REMAINDER_ERROR:
        print(df[cols].to_string(index=False,float_format=lambda x:f'{x:.3E}',na_rep='-'))

