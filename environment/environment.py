"""
Business Investor Model - Business Grid Environment

Grid of business patches, each representing a business investment opportunity.
Patches are NOT spatial - they represent discrete business alternatives.
"""

import numpy as np
from typing import Optional, Tuple
from config import (
    GRID_SIZE, PROFIT_MIN, PROFIT_MAX,
    FAILURE_RISK_MIN, FAILURE_RISK_MAX
)


class BusinessPatch:
    """
    A business investment opportunity.

    Attributes:
        x (int): Grid x-coordinate
        y (int): Grid y-coordinate
        profit (float): Annual net profit (dollars/year)
        failure_risk (float): Annual probability of business failure (0-1)
        occupant (Optional): Reference to investor currently in this business
    """

    def __init__(self, x: int, y: int, profit: float, failure_risk: float):
        self.x = x
        self.y = y
        self.profit = profit
        self.failure_risk = failure_risk
        self.occupant = None  # Will hold Investor object

    def is_occupied(self) -> bool:
        """Check if patch has an investor."""
        return self.occupant is not None

    def get_neighbors(self, grid: 'BusinessGrid') -> list:
        """
        Get Moore neighborhood (8 adjacent patches).

        Args:
            grid: The BusinessGrid this patch belongs to

        Returns:
            List of BusinessPatch objects that are neighbors
        """
        neighbors = []

        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue  # Skip self

                nx, ny = self.x + dx, self.y + dy

                # Check bounds (no wrapping)
                if 0 <= nx < grid.size and 0 <= ny < grid.size:
                    neighbors.append(grid.patches[nx, ny])

        return neighbors

    def __repr__(self):
        return f"BusinessPatch({self.x}, {self.y}, P=${self.profit:.0f}, F={self.failure_risk:.3f})"


class BusinessGrid:
    """
    Grid of business investment opportunities.

    This is NOT a spatial model - patches represent discrete business
    alternatives, and position only matters for determining neighbors.
    """

    def __init__(
            self,
            size: int = GRID_SIZE,
            profit_min: float = PROFIT_MIN,
            profit_max: float = PROFIT_MAX,
            risk_min: float = FAILURE_RISK_MIN,
            risk_max: float = FAILURE_RISK_MAX,
            seed: Optional[int] = None
    ):
        """
        Initialize grid with random business opportunities.

        Args:
            size: Grid dimension (size x size)
            profit_min: Minimum annual profit
            profit_max: Maximum annual profit
            risk_min: Minimum failure risk
            risk_max: Maximum failure risk
            seed: Random seed for reproducibility
        """
        self.size = size
        self.profit_min = profit_min
        self.profit_max = profit_max
        self.risk_min = risk_min
        self.risk_max = risk_max

        # Set random seed if provided
        if seed is not None:
            np.random.seed(seed)

        # Create grid of patches
        self.patches = np.empty((size, size), dtype=object)

        for x in range(size):
            for y in range(size):
                # Random profit and risk for each patch
                profit = np.random.uniform(profit_min, profit_max)
                risk = np.random.uniform(risk_min, risk_max)

                self.patches[x, y] = BusinessPatch(x, y, profit, risk)

    def get_patch(self, x: int, y: int) -> BusinessPatch:
        """Get patch at coordinates."""
        return self.patches[x, y]

    def get_random_empty_patch(self) -> Optional[BusinessPatch]:
        """
        Get a random unoccupied patch.

        Returns:
            BusinessPatch or None if all occupied
        """
        empty_patches = []

        for x in range(self.size):
            for y in range(self.size):
                patch = self.patches[x, y]
                if not patch.is_occupied():
                    empty_patches.append(patch)

        if empty_patches:
            return np.random.choice(empty_patches)
        return None

    def get_all_patches(self) -> list:
        """Get flat list of all patches."""
        return [self.patches[x, y] for x in range(self.size) for y in range(self.size)]

    def get_patch_stats(self) -> dict:
        """Get summary statistics about the business landscape."""
        patches = self.get_all_patches()

        profits = [p.profit for p in patches]
        risks = [p.failure_risk for p in patches]

        return {
            'mean_profit': np.mean(profits),
            'std_profit': np.std(profits),
            'min_profit': np.min(profits),
            'max_profit': np.max(profits),
            'mean_risk': np.mean(risks),
            'std_risk': np.std(risks),
            'min_risk': np.min(risks),
            'max_risk': np.max(risks),
            'num_occupied': sum(1 for p in patches if p.is_occupied()),
            'num_empty': sum(1 for p in patches if not p.is_occupied())
        }

    def reset_occupancy(self):
        """Clear all occupants from patches."""
        for x in range(self.size):
            for y in range(self.size):
                self.patches[x, y].occupant = None

    def __repr__(self):
        stats = self.get_patch_stats()
        return f"BusinessGrid({self.size}x{self.size}, {stats['num_occupied']} occupied)"