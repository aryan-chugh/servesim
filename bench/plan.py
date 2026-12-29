"""Which traffic the holdout sends. Shared by load.py (on Kaggle) and predict.py (before it)."""

MAXIMUM = 2.01  # requests/s, measured in the first full run; fixed so the traffic is known in advance

# (name, role, load as a share of MAXIMUM, seed, median prompt length, burstiness)
HOLDOUT = [
    ("hold-medium", "test", 0.65, 101, 500, 1.0),
    ("hold-busy", "test", 0.90, 102, 500, 1.0),
    ("hold-longer", "test", 0.35, 103, 900, 1.0),
    ("hold-short", "test", 1.50, 104, 250, 1.0),
    ("hold-bursty", "test", 0.60, 105, 500, 2.0),
    ("hold-repeat", "repeat", 0.65, 101, 500, 1.0),  # same as hold-medium: how much does reality vary?
    ("hold-policy", "policy", 1.00, 106, 500, 1.0),  # also sent to the priority server
]


def count_for(rate, seconds):
    return max(40, min(800, int(rate * seconds)))
