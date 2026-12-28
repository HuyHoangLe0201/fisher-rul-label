"""Command-line interface for fisher-rul-label."""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from .fisher import screen_label_sensitivity, sigma2_power_growth
from .horizon import solve_optimal_horizon


def _cmd_screen(args: argparse.Namespace) -> int:
    params: dict[str, float] = {}
    if args.family == "power":
        params["beta"] = args.beta
    elif args.family == "exp":
        params["alpha"] = args.alpha
    elif args.family == "stretched":
        params["alpha_b"] = args.alpha_b
        params["b"] = args.b
    elif args.family == "logistic":
        params["k"] = args.k
        params["t0"] = args.t0

    sigma2 = None
    if args.noise_c > 0.0:
        c = float(args.noise_c)
        p = float(args.noise_p)
        sigma2 = lambda tau: sigma2_power_growth(tau, sigma0=1.0, c=c, p=p)

    res = screen_label_sensitivity(
        args.family,
        sigma2=sigma2,
        include_spread_term=args.include_spread,
        **params,
    )
    print(f"family              = {args.family}")
    print(f"params              = {params}")
    print(f"noise_c             = {args.noise_c}")
    print(f"CV_sqrt(I)          = {res.cv_sqrt_i:.3f}")
    print(f"cost_ratio          = {res.cost_ratio:.3f}")
    print(f"misspec_gap (Delta) = {res.misspecification_gap:.4f}")
    print(f"regime              = {res.regime}")
    print(f"guidance            = {res.guidance}")
    return 0


def _cmd_horizon(args: argparse.Namespace) -> int:
    if args.rul_file:
        raw = np.loadtxt(args.rul_file, dtype=np.float64)
        rul = np.atleast_1d(raw).reshape(-1)
    else:
        rul = np.array([float(x.strip()) for x in args.rul_values.split(",") if x.strip()], dtype=np.float64)

    r_star = solve_optimal_horizon(args.eps, rul, r_min=args.r_min)
    print(f"eps         = {args.eps:.4f}")
    print(f"n_units     = {len(rul)}")
    print(f"mean_rul    = {float(np.mean(rul)):.2f}")
    print(f"R_max*      = {r_star:.2f}")
    print(f"R_max*_int  = {round(r_star)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fisher-rul",
        description="Fisher information-guided label screening and clipping-horizon design.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_screen = sub.add_parser("screen", help="Compute CV_sqrt(I), cost ratio, and regime (Eqs. 14-15).")
    p_screen.add_argument(
        "--family",
        choices=("linear", "power", "exp", "stretched", "logistic"),
        default="power",
    )
    p_screen.add_argument("--beta", type=float, default=2.72)
    p_screen.add_argument("--alpha", type=float, default=2.5)
    p_screen.add_argument("--alpha-b", dest="alpha_b", type=float, default=1.353)
    p_screen.add_argument("--b", type=float, default=2.243)
    p_screen.add_argument("--k", type=float, default=10.0)
    p_screen.add_argument("--t0", type=float, default=0.7)
    p_screen.add_argument("--noise-c", dest="noise_c", type=float, default=0.0)
    p_screen.add_argument("--noise-p", dest="noise_p", type=float, default=2.0)
    p_screen.add_argument("--include-spread", dest="include_spread", action="store_true")
    p_screen.set_defaults(func=_cmd_screen)

    p_hor = sub.add_parser("horizon", help="Solve optimal clipping horizon R_max* (Eq. 20).")
    p_hor.add_argument("--eps", type=float, required=True)
    src = p_hor.add_mutually_exclusive_group(required=True)
    src.add_argument("--rul-file", dest="rul_file", help="Text file of remaining-life samples (e.g. RUL_FD001.txt).")
    src.add_argument("--rul-values", dest="rul_values", help="Comma-separated remaining-life values.")
    p_hor.add_argument("--r-min", dest="r_min", type=float, default=1.0)
    p_hor.set_defaults(func=_cmd_horizon)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
