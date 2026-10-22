"""WandB Grid Search Configuration for Forced Viscous Burgers' Equation (Unidirectional Forcing sin1).

Governing PDE:
    u_t + u * u_x = (1 / R) * u_xx + f^beta(x),   x in (0, 1),  t in (0, T],
    u(0, t) = u(1, t) = 0,   u(x, 0) = sin(pi * x),
where f^beta(x) is the beta-fractal perturbation of f(x) = 0.5 * sin(pi * x)
with compatible base g(x) = 0.5 * x * (1 - x) and
beta = [0.38, -0.38, 0.38, -0.38] (D_beta ≈ 1.3020, Hurst H ≈ 0.70).

Optimization Method:
    Strictly deterministic 3D Grid Search ONLY ("method": "grid") over the symmetric
    6-subinterval fractal MQQI scaling vector (M = 3 independent alphas):
        f_alpha = [f_alpha1, f_alpha2, f_alpha3, f_alpha3, f_alpha2, f_alpha1]
    on J_0 = [-1, 1].
"""

sweep_config_best = {
    "method": "grid",
    "metric": {"name": "Linf_error", "goal": "minimize"},
    "parameters": {
        "f_alpha1": {"values": [-0.0100]},
        "f_alpha2": {"values": [0.0005]},
        "f_alpha3": {"values": [0.0045]},
    },
}

sweep_config = {
    "method": "grid",
    "metric": {"name": "Linf_error", "goal": "minimize"},
    "parameters": {
        # f_alpha1: Far-field boundary tail subintervals (|r| in [2/3, 1])
        "f_alpha1": {
            "values": [
                -0.0130,
                -0.0125,
                -0.0120,
                -0.0115,
                -0.0110,
                -0.0105,
                -0.0100,
                -0.0090,
                -0.0080,
                -0.0070,
                -0.0060,
                -0.0050,
                -0.0040,
                -0.0030,
                -0.0020,
                -0.0015,
                -0.0010,
                -0.0005,
                -0.0002,
                0.0000,
                0.0002,
                0.0005,
                0.0010,
                0.0015,
                0.0020,
                0.0025,
                0.0030,
                0.0040,
                0.0050,
                0.0060,
                0.0080,
                0.0100,
                0.0120,
                0.0150,
            ]
        },
        # f_alpha2: Intermediate buffer transition subintervals (|r| in [1/3, 2/3])
        "f_alpha2": {
            "values": [
                -0.0060,
                -0.0040,
                -0.0030,
                -0.0020,
                -0.0015,
                -0.0010,
                -0.0008,
                -0.0005,
                -0.0003,
                -0.0002,
                -0.0001,
                0.0000,
                0.0001,
                0.0002,
                0.0003,
                0.0004,
                0.0005,
                0.0006,
                0.0008,
                0.0010,
                0.0012,
                0.0014,
                0.0016,
                0.0020,
                0.0030,
                0.0040,
                0.0060,
            ]
        },
        # f_alpha3: Near-field core peak subintervals centered at r = 0 (|r| in [0, 1/3])
        "f_alpha3": {
            "values": [
                -0.0050,
                -0.0030,
                -0.0020,
                -0.0015,
                -0.0010,
                -0.0005,
                -0.0002,
                0.0000,
                0.0002,
                0.0005,
                0.0010,
                0.0015,
                0.0020,
                0.0025,
                0.0030,
                0.0035,
                0.0040,
                0.0045,
                0.0050,
                0.0055,
                0.0060,
                0.0065,
                0.0070,
                0.0075,
                0.0080,
                0.0085,
                0.0090,
                0.0095,
                0.0100,
                0.0110,
                0.0120,
                0.0135,
                0.0150,
            ]
        },
    },
}
