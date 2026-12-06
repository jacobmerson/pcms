#!/usr/bin/env python3
"""Plots fio_trace's output (fio_trace.bp): the Poincare plot in (R, Z), the
punctures in (theta, normalized flux) and the q profile.

usage: plot_trace.py [fio_trace.bp] [--plane DEGREES] [--prefix PREFIX] [--show]

Writes <prefix>poincare.png, <prefix>theta_psi.png and <prefix>q.png. Needs the
ADIOS2 Python bindings (pip install adios2), NumPy and Matplotlib.
"""

import argparse

import adios2
import numpy as np


def read(path):
    """The punctures as (plane angle, line, R, Z, theta, psi) rows, and r, q."""
    rows, r, q = [], None, None
    with adios2.Stream(path, "r") as f:
        for _ in f.steps():
            names = f.available_variables()
            if "punctures" in names:
                punctures = f.read("punctures")
                plane = float(f.read("plane"))
                lines = np.arange(punctures.shape[0])
                crossed = ~np.isnan(punctures[:, 0])
                rows.append(np.column_stack(
                    (np.full(crossed.sum(), plane), lines[crossed],
                     punctures[crossed])))
            if "q" in names:
                r, q = f.read("r"), f.read("q")
    return (np.vstack(rows) if rows else np.empty((0, 6))), r, q


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", nargs="?", default="fio_trace.bp")
    parser.add_argument("--plane", type=float,
                        help="only the punctures of this plane (degrees)")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--show", action="store_true",
                        help="show the plots instead of writing PNG files")
    args = parser.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    punctures, r, q = read(args.path)
    if args.plane is not None:
        punctures = punctures[np.isclose(punctures[:, 0], args.plane)]

    figures = []
    if len(punctures):
        fig, ax = plt.subplots(figsize=(6, 8))
        ax.scatter(punctures[:, 2], punctures[:, 3], c=punctures[:, 1], s=0.2,
                   cmap="turbo", linewidths=0)
        ax.set(xlabel="R", ylabel="Z", aspect="equal", title="Poincare plot")
        figures.append((fig, "poincare"))
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(punctures[:, 4], punctures[:, 5], c=punctures[:, 1], s=0.2,
                   cmap="turbo", linewidths=0)
        ax.set(xlabel="theta (degrees)", ylabel="normalized flux",
               xlim=(-180, 180))
        figures.append((fig, "theta_psi"))
    if q is not None:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(r, q, ".-")
        ax.set(xlabel="r", ylabel="q")
        figures.append((fig, "q"))

    if args.show:
        plt.show()
    else:
        for fig, name in figures:
            fig.savefig(f"{args.prefix}{name}.png", dpi=150)
            print(f"wrote {args.prefix}{name}.png")


if __name__ == "__main__":
    main()
