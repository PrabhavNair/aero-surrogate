"""NACA 4-digit parametric airfoil shape generator.

Turns 3 numbers (max camber, camber location, max thickness) into a full
set of 2D (x, y) coordinates tracing an airfoil's upper and lower surface.

This is the "shape generator" step of the neural wind tunnel project:
instead of needing thousands of hand-made airfoil files, we can generate
as many valid airfoil shapes as we want just by picking different
(m, p, t) combinations.
"""

import numpy as np


def naca_4digit(m: float, p: float, t: float, num_points: int = 100):
    """Generate a NACA 4-digit airfoil shape.

    Args:
        m: max camber, as a fraction of chord (e.g. 0.02 = 2%)
        p: location of max camber, as a fraction of chord (e.g. 0.4 = 40%)
        t: max thickness, as a fraction of chord (e.g. 0.12 = 12%)
        num_points: number of x-stations to compute along the chord

    Returns:
        (x, yu, yl) - three numpy arrays: the shared x-coordinates, the
        upper surface y-coordinates, and the lower surface y-coordinates.
    """
    # x goes from 0 (leading edge) to 1 (trailing edge). Points are packed
    # more densely near the leading edge (using cosine spacing) because
    # that's where the shape curves the fastest - evenly spaced points
    # would waste resolution on the straighter trailing section.
    beta = np.linspace(0, np.pi, num_points)
    x = (1 - np.cos(beta)) / 2

    # --- Thickness distribution: how far the surface bulges away from
    # the camber line at each x station. This formula is the standard
    # NACA thickness envelope - not something we're deriving, just using.
    yt = 5 * t * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )

    # --- Camber line: the curved "spine" of the airfoil. Split into two
    # formulas depending on whether we're before or after the point of
    # max camber (p). Handle m == 0 (symmetric airfoil) as a special case
    # to avoid dividing by zero.
    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)

    if m > 0 and p > 0:
        front = x < p
        back = ~front

        yc[front] = (m / p**2) * (2 * p * x[front] - x[front] ** 2)
        dyc_dx[front] = (2 * m / p**2) * (p - x[front])

        yc[back] = (m / (1 - p) ** 2) * (
            (1 - 2 * p) + 2 * p * x[back] - x[back] ** 2
        )
        dyc_dx[back] = (2 * m / (1 - p) ** 2) * (p - x[back])

    # --- Combine: offset the camber line up/down by the thickness,
    # perpendicular to the camber line's slope (theta), not straight
    # vertically - this matters more for high-camber shapes.
    theta = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    return xu, yu, xl, yl


if __name__ == "__main__":
    # Quick sanity check: generate a NACA 2412 (m=0.02, p=0.4, t=0.12)
    # and print a few points so we can eyeball that it looks reasonable.
    xu, yu, xl, yl = naca_4digit(m=0.02, p=0.4, t=0.12, num_points=10)
    print("Upper surface (x, y):")
    for x, y in zip(xu, yu):
        print(f"  {x:.4f}, {y:.4f}")
    print("Lower surface (x, y):")
    for x, y in zip(xl, yl):
        print(f"  {x:.4f}, {y:.4f}")
