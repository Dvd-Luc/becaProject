"""Small statistics shared by the scripts: Wilson interval, Cohen's kappa."""
import math

import numpy as np


def wilson(successes, n, z=1.96):
    """Wilson score interval of a proportion.

    Args:
        successes (int): Number of successes.
        n (int): Number of trials.
        z (float): Normal quantile (1.96: 95 %).

    Returns:
        tuple[float, float]: (low, high); (nan, nan) when n is 0.
    """
    if not n:
        return float("nan"), float("nan")
    share = successes / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def kappa(first, second):
    """Cohen's kappa of two answer lists.

    Args:
        first (np.ndarray): First answers (category codes).
        second (np.ndarray): Second answers, same items.

    Returns:
        float: Kappa (nan when chance agreement is 1).
    """
    first, second = np.asarray(first), np.asarray(second)
    observed = float(np.mean(first == second))
    categories = np.union1d(first, second)
    chance = float(sum(np.mean(first == cat) * np.mean(second == cat) for cat in categories))
    return float("nan") if chance >= 1 else (observed - chance) / (1 - chance)
