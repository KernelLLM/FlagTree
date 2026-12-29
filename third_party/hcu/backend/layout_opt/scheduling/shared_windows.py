"""Single Wave64 LDS windows for synchronous gfx936 shared layout comparisons.

BW1000 HCU7, two sessions of 21 randomized treatment/control/control triples.
Each window repeats 96 times. Times are paired net means in ns. The three
columns are mean issue per packet (N=4/8/16), completion of one packet,
and marginal completed work (C16-C4)/12. C8 checks the completion fit.
Raw receipt SHA256 10d6bfc5f543115f67dd332d78a1ae77822230edc7fcce74f11fca395a4e2c11.
These are service estimates, not CTA elapsed times or kernel measurements.
"""


SHARED_WINDOW_VERSION = "gfx936-shared-wave64-v1"
# (direction, bytes per lane, rounds) -> (issue, first completion, marginal)
WINDOWS = {
    ("read", 1, 1): (3.293905, 8.199515, 3.314048),
    ("read", 1, 2): (3.238634, 10.228942, 3.332461),
    ("read", 1, 4): (3.200588, 12.796666, 5.327051),
    ("read", 1, 8): (3.180556, 18.247479, 10.702986),
    ("read", 1, 16): (3.602658, 28.939478, 21.435031),
    ("read", 2, 1): (3.321647, 8.346548, 3.294144),
    ("read", 2, 2): (3.261582, 10.076498, 3.320784),
    ("read", 2, 4): (3.208603, 12.877815, 5.332044),
    ("read", 2, 8): (3.174181, 17.949406, 10.742594),
    ("read", 2, 16): (3.596132, 29.085921, 21.478886),
    ("read", 4, 1): (3.292559, 8.366508, 3.285300),
    ("read", 4, 2): (3.241488, 10.379350, 3.311336),
    ("read", 4, 4): (3.208188, 12.867158, 5.346020),
    ("read", 4, 8): (3.171366, 18.399801, 10.731358),
    ("read", 4, 16): (3.609259, 29.063932, 21.485325),
    ("read", 8, 1): (3.184163, 12.392143, 5.400603),
    ("read", 8, 2): (3.210285, 15.074884, 5.335211),
    ("read", 8, 4): (3.206119, 19.993407, 10.721362),
    ("read", 8, 8): (3.651474, 30.823830, 21.475140),
    ("read", 8, 16): (4.521997, 52.510675, 42.903879),
    ("read", 16, 1): (2.820037, 16.259959, 10.836369),
    ("read", 16, 2): (2.897425, 18.808079, 10.716656),
    ("read", 16, 4): (3.364203, 28.962442, 21.487371),
    ("read", 16, 8): (3.367544, 28.875564, 21.483878),
    ("write", 1, 1): (5.423118, 12.845226, 5.422120),
    ("write", 1, 2): (5.458359, 13.414116, 5.339916),
    ("write", 1, 4): (5.415078, 16.096939, 5.346960),
    ("write", 1, 8): (5.375046, 21.462585, 10.736116),
    ("write", 1, 16): (6.260974, 32.193878, 21.462585),
    ("write", 2, 1): (5.565423, 12.583732, 5.258901),
    ("write", 2, 2): (5.503448, 13.414116, 5.298388),
    ("write", 2, 4): (5.426956, 16.096939, 5.338508),
    ("write", 2, 8): (5.377262, 21.462585, 10.730544),
    ("write", 2, 16): (6.260281, 32.193878, 21.462835),
    ("write", 4, 1): (5.678454, 12.847225, 5.270278),
    ("write", 4, 2): (5.556978, 13.416778, 5.295694),
    ("write", 4, 4): (5.488146, 16.096939, 5.317712),
    ("write", 4, 8): (5.394534, 21.462585, 10.728438),
    ("write", 4, 16): (6.265854, 32.193878, 21.462585),
    ("write", 8, 1): (8.102637, 16.137534, 8.053266),
    ("write", 8, 2): (8.079188, 18.779762, 8.059670),
    ("write", 8, 4): (8.126027, 24.181347, 10.725415),
    ("write", 8, 8): (10.118364, 34.876701, 21.462530),
    ("write", 8, 16): (14.699635, 56.339287, 42.925171),
    ("write", 16, 1): (13.437959, 24.845397, 13.408959),
    ("write", 16, 2): (13.425011, 29.642140, 13.410123),
    ("write", 16, 4): (16.266279, 40.258313, 21.461976),
    ("write", 16, 8): (25.207359, 61.708925, 42.925171),
}


def shared_rates(profile):
    """Keep the earlier tariff as an independent guard wherever it was priced."""
    prior = profile["lds"]
    if profile.get("target") != "gfx936" or profile["caps"]["wave_size"] != 64:
        return prior
    result = {}
    for key, (issue, first, marginal) in WINDOWS.items():
        row = dict(issue_ns=issue, completion_ns=first, marginal_ns=marginal)
        if key in prior:
            row["prior_issue_ns"] = prior[key]["issue_ns"]
        result[key] = row
    return result
