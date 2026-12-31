"""Shared coordinate rendering helpers. Stored data stay raw."""

import os
import shutil
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from scipy.ndimage import gaussian_filter

# For display, one percent of the sheet limit gives 14 percent intensity. Select the physical sign
# before smoothing with nearest-edge extension.
DISPLAY_GAMMA = float(np.log(0.14) / np.log(0.01))
DISPLAY_SIGMA = (0.225, 0.325)  # Gaussian display widths in tuning and torsional grid cells.
NEUTRAL = (254 / 255, 252 / 255, 247 / 255)
STATE_MAXIMA = ((0.780, 0.050, 0.050), (0.150, 0.250, 0.900))


def coordinate_extent(x, phi_deg):
    """Return image edges that place pixel centres on the uniform DVR nodes."""
    extent = []
    for nodes in (phi_deg, x):
        nodes = np.asarray(nodes, dtype=float)
        # Image pixels require uniformly spaced, ordered coordinate nodes.
        if nodes.ndim != 1 or nodes.size < 2 or not np.all(np.isfinite(nodes)):
            raise ValueError("Coordinate images need finite one-dimensional grids")
        spacing = (nodes[-1] - nodes[0]) / (nodes.size - 1)
        if spacing <= 0 or not np.allclose(
            np.diff(nodes), spacing, rtol=1e-10, atol=1e-12
        ):
            raise ValueError("Coordinate images need uniformly increasing DVR nodes")
        # Extend the axis limits by half a cell so pixel centres coincide with the DVR nodes.
        extent.extend((nodes[0] - spacing / 2, nodes[-1] + spacing / 2))
    return tuple(extent)


def require_latex():
    """Use the paper's label renderer consistently, without silent font fallback."""
    missing = [name for name in ("latex", "dvipng") if shutil.which(name) is None]
    if missing:
        raise RuntimeError(
            "Install LaTeX and dvipng for paper figures. Missing: " + ", ".join(missing)
        )


def latex_style(overrides):
    import matplotlib as mpl

    require_latex()
    mpl.rcParams.update({"text.usetex": True, **overrides})


def coordinate_limits(runs, paper_limits, signed):
    """Paper limits stay fixed. Optional auto limits pool displayed data by sheet."""
    mode = os.environ.get("MASH_BR_PLOT_SCALES", "paper")
    if mode == "paper":
        return paper_limits
    if mode != "auto":
        raise ValueError("MASH_BR_PLOT_SCALES must be paper or auto")
    limits = []
    for state in (0, 1):
        maxima = []
        for run in runs.values():
            rho = run["rho"]
            panels = rho[None, ...] if rho.ndim == 3 else rho
            maxima.extend(
                float(np.max(np.abs(display_density(panel[state], state, signed))))
                for panel in panels
            )
        limits.append(max(maxima, default=0.0) or 1.0)
    return tuple(limits)


class PositivePowerNorm(Normalize):
    def __init__(self, vmax: float):
        super().__init__(vmin=0.0, vmax=float(vmax), clip=True)

    def __call__(self, value, clip=None):
        scaled = np.ma.clip(np.ma.asarray(value) / self.vmax, 0.0, 1.0)
        return np.ma.masked_invalid(np.ma.power(scaled, DISPLAY_GAMMA))

    def inverse(self, value):
        return self.vmax * np.clip(np.asarray(value), 0.0, 1.0) ** (1.0 / DISPLAY_GAMMA)


class SignedPowerNorm(Normalize):
    def __init__(self, vmax: float, *, gamma: float = DISPLAY_GAMMA):
        super().__init__(vmin=-float(vmax), vmax=float(vmax), clip=True)
        self.gamma = gamma

    def __call__(self, value, clip=None):
        scaled = np.ma.clip(np.ma.asarray(value) / self.vmax, -1.0, 1.0)
        mapped = 0.5 + 0.5 * np.sign(scaled) * np.ma.power(
            np.abs(scaled), self.gamma
        )
        return np.ma.masked_invalid(mapped)

    def inverse(self, value):
        centered = np.clip(2.0 * (np.asarray(value) - 0.5), -1.0, 1.0)
        return self.vmax * np.sign(centered) * np.abs(centered) ** (1.0 / self.gamma)


def display_density(density, state: int, signed: bool):
    """Select the displayed sign, then smooth once. Never filter yields or time."""
    selected = (
        np.minimum(density, 0.0) if signed and state == 0 else np.maximum(density, 0.0)
    )
    return gaussian_filter(selected, sigma=DISPLAY_SIGMA, mode="nearest")


def positive_state_cmap(state: int):
    return LinearSegmentedColormap.from_list(
        f"state_{state}_sequential", (NEUTRAL, STATE_MAXIMA[state])
    )


def signed_cmap():
    purple = LinearSegmentedColormap.from_list(
        "purple", ["#6b5ca5", "#a79dcc", "#d9d4e9", NEUTRAL]
    )
    orange = colormaps["PuOr_r"](np.linspace(0.5, 1.0, 256))
    warm_yellow = np.asarray([0.949, 0.694, 0.204])
    blend = np.linspace(0.0, 0.12, 256)[:, None]
    orange[:, :3] = (1.0 - blend) * orange[:, :3] + blend * warm_yellow[None, :]
    distance = np.linspace(0.0, 1.0, 256)[:, None]
    zero_blend = np.exp(-distance / 0.10)
    orange[:, :3] = (1.0 - zero_blend) * orange[:, :3] + zero_blend * np.asarray(
        NEUTRAL
    )[None, :]
    return ListedColormap(
        np.vstack((purple(np.linspace(0.0, 1.0, 256, endpoint=False)), orange)),
        name="radiative_response",
    )


SIGNED_CMAP = signed_cmap()
