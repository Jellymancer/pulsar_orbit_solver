#!/usr/bin/env python3
"""
fitOrbit.py

Script to fit orbital parameters from barycentered MJD-Ps data.
Usage:
- Give it barycentered MJD-PS data alone to plot.
- Give it barycentered MJD-PS data and an initial parameter file to fit.
- Use --fit circular/eccentric to skip the interactive eccentricity prompt.
- Use --no-explore to disable local parameter-space plots.

Requires orbital_tools.py
"""

import argparse
import orbital_tools as ot

parser = argparse.ArgumentParser(
    description="Take barycentered MJD-Ps measurements and plot/fit an orbital model."
)
parser.add_argument(
    "-d", "--data",
    help="Files with MJD, Ps and error measurements (ms), separated by commas or using a path/wildcard."
)
parser.add_argument(
    "-p", "--parameter",
    help="Parameter file with folding ephemeris. Give only if you want to fit."
)
parser.add_argument(
    "--freq", action="store_true",
    help="Set if the data are given in Hz instead of ms."
)
parser.add_argument(
    "--fit", choices=["circular", "eccentric"], default=None,
    help="Fit type. If omitted, the script asks interactively."
)
parser.add_argument(
    "--no-explore", action="store_true",
    help="Disable local parameter-space plots around the best solution."
)
parser.add_argument(
    "--output-prefix", default="orbit_fit",
    help="Prefix for parameter-space PNG files."
)
parser.add_argument(
    "--scan-fraction", type=float, default=0.05,
    help="Fallback half-width for local scans as a fraction of each best-fit value."
)
parser.add_argument(
    "--sigma-span", type=float, default=5.0,
    help="Half-width for local scans in units of covariance sigma, when available."
)
parser.add_argument(
    "--scan-points", type=int, default=1001,
    help="Number of samples in each 1-D chi-square profile."
)
parser.add_argument(
    "--pair-grid-points", type=int, default=60,
    help="Grid size per axis for each 2-D parameter-pair plot."
)
args = parser.parse_args()


data = ot.dataObject(args.data, freq=args.freq)

if not args.parameter:
    print("")
    print("Will only plot the data")
    print("")
    data.plot_data()
else:
    print("")
    params = ot.parObject(args.parameter)

    analysis = ot.analysisObject(data, params)
    analysis.plot_folded(save="pre_fit.png")

    if args.fit is None:
        ecc_flag = input("Do you want to include eccentricity (y/n)? ").strip().lower()
        eccentric = ecc_flag == "y"
    else:
        eccentric = args.fit == "eccentric"

    if not eccentric:
        print("Eccentricity will be set at 0, OM at 0, and T0=Ta.")
        params.ecc = 0
        params.om = 0

    fit = input("Are you ready to fit (y/n)? ").strip().lower()

    while fit == "n":
        par_change = input("Which parameter would you like to modify (ps,pb,x,e,om,t0)? ").strip().lower()
        if par_change == "ps":
            params.f0 = 1000 / float(input("Input new Ps (ms): "))
        elif par_change == "pb":
            params.pb = float(input("Input new Pb (days): "))
        elif par_change == "x":
            params.x = float(input("Input new x (ls): "))
        elif par_change == "e":
            params.ecc = float(input("Input new ecc: "))
        elif par_change == "om":
            params.om = float(input("Input new OM (deg): "))
        elif par_change == "t0":
            params.t0 = float(input("Input new T0 (TA if circular) (days): "))

        if not eccentric:
            params.ecc = 0
            params.om = 0

        print("")
        print("- Pulsar frequency: {} Hz".format(params.f0))
        print("- Pulsar spin: {} ms".format(1000 / params.f0))
        print("- Orbital period: {} days".format(params.pb))
        print("- Projected axis: {} ls".format(params.x))
        print("- Eccentricity: {}".format(params.ecc))
        print("- Periastron angle: {} degrees".format(params.om))
        print("- Periastron passage: {} (MJD)".format(params.t0))
        print("")

        analysis.refold()
        analysis.plot_folded(save="post_folded.png")

        fit = input("Are you ready to fit (y/n)? ").strip().lower()
        print("")

    analysis.fit_orbit(
        eccentric=eccentric,
        plot_parameter_space=not args.no_explore,
        output_prefix=args.output_prefix,
        scan_fraction=args.scan_fraction,
        sigma_span=args.sigma_span,
        scan_points=args.scan_points,
        pair_grid_points=args.pair_grid_points,
    )

    analysis.refold()
    analysis.plot_publication(save="fitted_orbit.png")

    new_file = input("Give a file name to save the solution: ")
    params.write(new_file)
