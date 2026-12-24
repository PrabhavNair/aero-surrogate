"""NACA 4-digit airfoil coordinates from camber, camber location and thickness."""

import numpy as np


def naca_4digit(m: float, p: float, t: float, num_points: int = 100):
    """Return surface points (xu, yu, xl, yl).

    m, p and t are max camber, its location and max thickness, as fractions
    of chord.
    """
    # Cosine spacing: more points at the leading edge, where curvature is highest.
    beta = np.linspace(0, np.pi, num_points)
    x = (1 - np.cos(beta)) / 2

    # Standard NACA thickness formula
    yt = 5 * t * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )

    # Camber line. m == 0 is skipped to avoid dividing by zero.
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

    # Apply thickness perpendicular to the camber line, not vertically;
    # it matters for high camber.
    theta = np.arctan(dyc_dx)
    xu = x - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = x + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    return xu, yu, xl, yl


if __name__ == "__main__":
    xu, yu, xl, yl = naca_4digit(m=0.02, p=0.4, t=0.12, num_points=10)
    print("Upper surface (x, y):")
    for x, y in zip(xu, yu):
        print(f"  {x:.4f}, {y:.4f}")
    print("Lower surface (x, y):")
    for x, y in zip(xl, yl):
        print(f"  {x:.4f}, {y:.4f}")
