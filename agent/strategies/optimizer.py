"""
Business Investor Model - Utility Optimization Strategy

Chapter 10 base strategy: Maximize expected utility.
Utility = (W + T*P) * (1 - F)^T

Where:
- W = current wealth
- T = time horizon (years)
- P = patch annual profit
- F = patch failure probability
"""

from typing import TYPE_CHECKING
from agent.strategies.base import DecisionStrategy
from config import TIME_HORIZON

if TYPE_CHECKING:
    from agent.agent import Agent
    from environment.environment import BusinessPatch


class OptimizerStrategy(DecisionStrategy):
    """
    Utility optimization strategy (Chapter 10).

    Investors evaluate all candidate patches and choose the one
    that maximizes expected future wealth over a time horizon.
    """

    def __init__(self, time_horizon: int = TIME_HORIZON):
        """
        Initialize optimizer strategy.

        Args:
            time_horizon: Number of years to look ahead (T parameter)
        """
        self.time_horizon = time_horizon

    def calculate_utility(
            self,
            investor: 'Agent',
            patch: 'BusinessPatch'
    ) -> float:
        """
        Calculate expected utility for investor at this patch.

        Formula: U = (W + T*P) * (1 - F)^T

        Components:
        - (W + T*P): Expected wealth if no failures occur
        - (1 - F)^T: Probability of surviving T years without failure

        Args:
            investor: The investor evaluating the patch
            patch: The business patch being evaluated

        Returns:
            Expected utility (expected future wealth accounting for risk)
        """
        W = investor.wealth
        P = patch.profit
        F = patch.failure_risk
        T = self.time_horizon

        # Expected wealth at end of horizon (no failures)
        expected_wealth = W + T * P

        # Probability of surviving without failure
        survival_prob = (1 - F) ** T

        # Utility = expected wealth * survival probability
        utility = expected_wealth * survival_prob

        return utility

    def choose_patch(
            self,
            investor: 'Agent',
            candidates: list
    ) -> 'BusinessPatch':
        """
        Choose patch with highest utility.

        Args:
            investor: The investor making the decision
            candidates: List of candidate BusinessPatch objects

        Returns:
            BusinessPatch with maximum utility
        """
        if not candidates:
            # No candidates - stay where you are
            return investor.patch

        # Calculate utility for each candidate
        utilities = [
            (self.calculate_utility(investor, patch), patch)
            for patch in candidates
        ]

        # Find maximum utility
        max_utility, best_patch = max(utilities, key=lambda x: x[0])

        return best_patch

    def get_name(self) -> str:
        return f"Utility Optimizer (T={self.time_horizon})"

    def __repr__(self):
        return f"OptimizerStrategy(time_horizon={self.time_horizon})"