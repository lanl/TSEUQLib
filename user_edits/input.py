import numpy as np
from pathlib import Path
from scipy.special import betaln

# Change these settings for a new problem.
PROBLEM = "poly3"
CSV_FILE = f"derivatives_{PROBLEM}.csv"
MAX_TSE_ORDER = 3       #Highest Taylor series order to evaluate.
K_MAX = 4               #Highest statistical central moment to compute. This is NOT the TSE order.
N_SAMPLES = 1_000_000   #Number of samples per Monte Carlo input matrix.
CPU_REPEATS = 5         #Number of independent TSEUQ timing runs per order.
SEED = 123              #Random seed. Keep it unchanged for reproducible sampling and comparisons.


# Input format: (name, distribution, mean, std), except K: (name, K, a, b).
# ANALYTICAL FOR "3RD-DEGREE POLYNOMIAL"
RANDOM_VARIABLES = [
    ("x1", "K", 1, 3),
    ("x2", "K", 1, 8),
    ("x3", "K", 2, 6),
    ("x4", "K", 2, 4)
]

def rv_statistics(dist, a, b):
    if not np.isfinite([a, b]).all() or b <= 0:
        raise ValueError("Invalid distribution parameters.")
    if dist != "K":
        return a, b
    if a <= 0:
        raise ValueError("Kumaraswamy shape parameters must be positive.")
    m1 = np.exp(np.log(b) + betaln(1 + 1/a, b))
    m2 = np.exp(np.log(b) + betaln(1 + 2/a, b))
    return m1, np.sqrt(max(0.0, m2 - m1*m1))


def funct(x):
    return (1 + 2*x[0] + 3*x[1] + 5*x[2] + 7*x[3])**3

def analytical(x, coordinate=None):
    return funct(x)

"""

# ANALYTICAL FOR "ISHIGAM FUNCTION"
# Name, distribution, mean, standard deviation (independent inputs).
RANDOM_VARIABLES = [
    ("x1", "U", 0., np.pi/np.sqrt(3)),
    ("x2", "U", 0., np.pi/np.sqrt(3)),
    ("x3", "U", 0., np.pi/np.sqrt(3)),
]
def analytical(x, coordinate=None):
    x1, x2, x3 = x
    return np.sin(x1) + 7*np.sin(x2)**2 + .1*x3**4*np.sin(x1)

# ANALYTICALSOLUTION FOR "THICK CYLINDER"
RANDOM_VARIABLES = [
    ("E",  "U",  200000.0, 50000.0),
    ("nu", "U",        0.30,    0.10),
    ("pi", "N",       20.00,    3.00),
    ("po", "LN",      10.00,    2.00),
    ("ri", "N",      500.00,   30.00),
    ("ro", "U",     1000.00,  100.00)
]
def analytical(x, r_nominal):
    E, nu, pi, po, ri, ro = x
    ri0, ro0 = rv_mean[4:6]
    xi = (r_nominal - ri0) / (ro0 - ri0)
    r = ri + xi * (ro - ri)
    return (1 + nu) / E * (
        ri**2 * ro**2 * (pi - po)
        / ((ro**2 - ri**2) * r)
        + (1 - 2*nu)
        * (ri**2*pi - ro**2*po)
        / (ro**2 - ri**2) * r
    )

"""
# Scalar or spatial response settings.
RADIAL_LINE_ONLY = False
QUARTER_CYLINDER = False
REFERENCE_POINT = 1
PREDICTION_POINTS = (1,)
N_TOTAL_NODES = 1
COORD_LABEL = "Evaluation Point"
VALUE_LABEL = PDF_CDF_LABEL = "Function Response"
VALUE_UNIT = ""
COORD_SCALE = 1
VALUE_SCALE = 1.0
PDF_CDF_SCALE = 1.0  # Conversion from native response to display units
PDF_CDF_MCS_RANGE = True
PARAMETER_LABELS = {"x1": "x_1", "x2": "x_2", "x3": "x_3", "x4": "x_4"}
#PARAMETER_LABELS = {"x1": "x_1", "x2": "x_2", "x3": "x_3"}
#PARAMETER_LABELS = {"E": "E", "nu": "r'\nu'", "pi": "p_i", "po": "p_o", "ri": "r_i", "ro": "r_o"}

PRINT_INPUTS = PRINT_EXPECTED_VALUE = PRINT_TOTAL_VARIANCE = True
PRINT_TOTAL_SOBOL = PRINT_TSE_EXPANSION = True
PRINT_HDMR = PRINT_PARTIAL_VARIANCE = PRINT_PARTIAL_SOBOL = False
PRINT_REMAINDER_ERROR = False
RUN_PLOTS = True

HERE = Path(__file__).resolve().parent
RESULTS = HERE / f"{PROBLEM}_results"
PLOTS = HERE / f"{PROBLEM}_plot"
