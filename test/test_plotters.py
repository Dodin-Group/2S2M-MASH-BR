"""Check coordinate registration without rendering labels or running dynamics."""

import sys
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plotters"))
from display import coordinate_extent, display_density
from dynamics import plot_density_axis


class CoordinateRegistration(unittest.TestCase):
    def setUp(self):
        self.x = np.linspace(-7, 7, 28)
        self.phi = -90 + np.arange(210) * 360 / 210

    def test_pixel_centres_equal_nodes(self):
        extent = coordinate_extent(self.x, self.phi)
        for nodes, left, right in (
            (self.phi, *extent[:2]),
            (self.x, *extent[2:]),
        ):
            centres = left + (np.arange(nodes.size) + 0.5) * (right - left) / nodes.size
            np.testing.assert_allclose(centres, nodes, atol=1e-12, rtol=0)
            self.assertAlmostEqual(left, nodes[0] - (nodes[1] - nodes[0]) / 2)
            self.assertAlmostEqual(right, nodes[-1] + (nodes[-1] - nodes[-2]) / 2)

    def test_invalid_grids_fail(self):
        for nodes in ([0], [0, 1, 3], [1, 0], [0, np.nan], [[0, 1]]):
            with self.subTest(nodes=nodes), self.assertRaises(ValueError):
                coordinate_extent(nodes, self.phi)

    def test_density_axis_preserves_data_and_limits(self):
        density = np.arange(self.x.size * self.phi.size, dtype=float).reshape(28, 210)
        run = {"x": self.x, "phi_deg": self.phi}
        for state, signed in ((0, False), (1, False), (0, True), (1, True)):
            with self.subTest(state=state, signed=signed):
                values = -density if signed and state == 0 else density
                untouched = values.copy()
                fig, axis = plt.subplots()
                try:
                    plot_density_axis(
                        axis, run, values, state, 6000, signed, False, False, False
                    )
                    image = axis.images[0]
                    self.assertEqual(
                        tuple(image.get_extent()), coordinate_extent(self.x, self.phi)
                    )
                    np.testing.assert_array_equal(
                        image.get_array(), display_density(values, state, signed)
                    )
                    np.testing.assert_array_equal(values, untouched)
                    self.assertEqual(axis.get_xlim(), (self.phi[0], self.phi[-1]))
                    self.assertEqual(axis.get_ylim(), (self.x[0], self.x[-1]))
                    self.assertEqual(image.get_interpolation(), "bilinear")
                finally:
                    plt.close(fig)


if __name__ == "__main__":
    unittest.main()
