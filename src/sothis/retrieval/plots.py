"""Plots of a retrieval: corner plot, temperature profile and the fit seen as a cross-correlation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

PROFILES_DRAWN = 200


def plot_all(run, result: dict, best: dict, fit: dict, folder: Path) -> None:
    """``corner.png``, ``temperature.png`` and ``fit.png`` in ``folder``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import corner

    points, weights = result["points"], result["weights"]
    figure = corner.corner(points, weights=weights, labels=run.names, quantiles=[0.16, 0.5, 0.84], show_titles=True,
                           truths=[best[n] for n in run.names], truth_color="tab:red", plot_datapoints=False,
                           range=[0.995] * len(run.names))
    figure.savefig(folder / "corner.png", dpi=110)
    plt.close(figure)

    rng = np.random.default_rng(0)
    chosen = points[rng.choice(len(points), PROFILES_DRAWN, p=weights / weights.sum())]
    profiles = np.array([run.model.temperature(run.parameters(x)) for x in chosen])
    pressure = run.model.planet.pressure
    figure, axis = plt.subplots(figsize=(5, 6), constrained_layout=True)
    for (low, high), alpha in (((2.5, 97.5), 0.2), ((16, 84), 0.4)):
        axis.fill_betweenx(pressure, *np.percentile(profiles, (low, high), axis=0), color="tab:blue", alpha=alpha, lw=0,
                           label=f"{high - low:.0f}% of the posterior")
    axis.plot(run.model.temperature(best), pressure, color="tab:red", label="best fit")
    axis.set(yscale="log", xlabel="Temperature [K]", ylabel="Pressure [bar]", ylim=(pressure[0], pressure[-1]))
    axis.legend(frameon=False)
    figure.savefig(folder / "temperature.png", dpi=150)
    plt.close(figure)

    velocities = np.arange(-200.0, 200.1, 2.0)
    contrast = run.model.contrast(best)
    curve = [run.likelihood.fit(contrast, v, best.get("radius"))["lnl"] for v in velocities]
    figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    axis.plot(velocities, curve, color="tab:blue")
    axis.axvline(best["velocity"], color="tab:red", lw=1, label=f"best fit, {best['velocity']:.1f} km/s")
    axis.set(xlabel="Velocity of the best-fit model [km/s]", ylabel="ln(L) gained over no planet", xlim=(-200, 200))
    axis.legend(frameon=False)
    figure.savefig(folder / "fit.png", dpi=150)
    plt.close(figure)
