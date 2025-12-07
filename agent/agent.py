"""
Business Investor Model - Investor Agent

Investors make decisions about which business to invest in,
balancing profit and risk of failure.
"""

import numpy as np
from typing import Optional, TYPE_CHECKING
from config import INITIAL_WEALTH

if TYPE_CHECKING:
    from environment.environment import BusinessPatch, BusinessGrid
    from agent.strategies.base import DecisionStrategy


class Agent:
    """
    An investor agent that chooses business opportunities.

    Attributes:
        wealth (float): Current wealth in dollars
        patch (BusinessPatch): Current business patch
        strategy (DecisionStrategy): Decision-making strategy
        failed (bool): Whether investor has experienced failure
        total_failures (int): Count of failures experienced
    """

    # Class variable for unique IDs
    _next_id = 0

    def __init__(
            self,
            patch: 'BusinessPatch',
            strategy: 'DecisionStrategy',
            wealth: float = INITIAL_WEALTH
    ):
        """
        Initialize investor.

        Args:
            patch: Initial business patch
            strategy: Decision-making strategy
            wealth: Initial wealth
        """
        self.id = Agent._next_id
        Agent._next_id += 1

        self.wealth = wealth
        self.patch = patch
        self.strategy = strategy
        self.failed = False
        self.total_failures = 0

        # Occupy the patch
        patch.occupant = self

        # Bayesian learning for failure risk
        self.alpha = 1.0  # Beta prior parameter (failures)
        self.beta = 10.0  # Beta prior parameter (successes)
        self.years_at_patch = 0


    def get_candidate_patches(self, grid: 'BusinessGrid') -> list:
        """
        Get list of patches investor can move to.

        Candidates are:
        - All unoccupied neighbor patches
        - Current patch (option to stay)

        Args:
            grid: The BusinessGrid environment

        Returns:
            List of candidate BusinessPatch objects
        """
        candidates = []

        # Get neighbors
        neighbors = self.patch.get_neighbors(grid)

        # Filter to unoccupied
        for neighbor in neighbors:
            if not neighbor.is_occupied():
                candidates.append(neighbor)

        # Always include current patch as option
        candidates.append(self.patch)

        return candidates

    def reposition(self, grid: 'BusinessGrid'):
        """
        Decide whether to move to a different business.

        Uses the investor's strategy to evaluate candidates
        and choose the best one.

        Args:
            grid: The BusinessGrid environment
        """
        # Get candidate patches
        candidates = self.get_candidate_patches(grid)

        # Use strategy to choose
        chosen_patch = self.strategy.choose_patch(self, candidates)

        # Move if different from current
        if chosen_patch != self.patch:
            # Moved to new patch - reset beliefs to prior
            self.alpha = 1.0
            self.beta = 10.0
            self.years_at_patch = 0

            # Vacate current patch
            self.patch.occupant = None

            # Move to new patch
            self.patch = chosen_patch
            chosen_patch.occupant = self

    def update_wealth(self):
        """
        Update wealth based on current business.

        Adds profit from current patch.
        Then checks for stochastic business failure.
        """
        # Earn profit from current business
        self.wealth += self.patch.profit
        self.years_at_patch += 1

        # Check for business failure (stochastic)
        if np.random.random() < self.patch.failure_risk:
            self.wealth = 0.0
            self.failed = True
            self.total_failures += 1
            # Business fails - lose all wealth
            self.alpha += 1  # Add failure observation
        else:
            self.failed = False
            self.beta += 1  # Add success observation

    def get_expected_utility(self) -> float:
        """
        Get expected utility at current patch.

        Uses investor's strategy to calculate.

        Returns:
            Expected utility value
        """
        # Optimizer strategy has calculate_utility method
        if hasattr(self.strategy, 'calculate_utility'):
            return self.strategy.calculate_utility(self, self.patch)
        return 0.0

    def get_stats(self) -> dict:
        """Get investor statistics."""
        return {
            'id': self.id,
            'wealth': self.wealth,
            'patch_x': self.patch.x,
            'patch_y': self.patch.y,
            'profit': self.patch.profit,
            'risk': self.patch.failure_risk,
            'failed': self.failed,
            'total_failures': self.total_failures,
            'utility': self.get_expected_utility()
        }

    @classmethod
    def reset_id_counter(cls):
        """Reset ID counter (for new simulations)."""
        cls._next_id = 0

    def __repr__(self):
        return f"Investor({self.id}, W=${self.wealth:.0f}, @({self.patch.x},{self.patch.y}))"