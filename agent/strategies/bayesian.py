"""
Business Investor Model - Bayesian Learning Strategy

Agents learn about failure risk through experience using Bayesian updating.
Uses Beta distribution as conjugate prior for Bernoulli (success/failure).
"""

from typing import TYPE_CHECKING
from agent.strategies.base import DecisionStrategy
from config import TIME_HORIZON

if TYPE_CHECKING:
    from agent.agent import Agent
    from environment.environment import BusinessPatch


class BayesianStrategy(DecisionStrategy):
    """
    Bayesian learning strategy.

    Agents start with prior beliefs about failure risk (F) and update
    beliefs based on observed successes/failures using Bayes' rule.

    Uses Beta distribution: F ~ Beta(α, β)
    - α = failures observed + prior
    - β = successes observed + prior
    - Posterior mean: F_est = α / (α + β)
    """

    def __init__(self, time_horizon: int = TIME_HORIZON,
                 prior_alpha: float = 1.0, prior_beta: float = 10.0):
        """
        Initialize Bayesian strategy.

        Args:
            time_horizon: Years to look ahead
            prior_alpha: Prior failures (default: optimistic)
            prior_beta: Prior successes (default: optimistic)
        """
        self.time_horizon = time_horizon
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta

    def calculate_utility(self, investor: 'Investor', patch: 'BusinessPatch') -> float:
        """
        Calculate utility using learned beliefs about failure risk.

        For current patch: uses learned F (posterior mean)
        For other patches: uses true F (no experience yet)
        """
        W = investor.wealth
        P = patch.profit
        T = self.time_horizon

        # Determine which F to use
        if patch == investor.patch and hasattr(investor, 'alpha'):
            # Use learned belief (posterior mean)
            F_estimated = investor.alpha / (investor.alpha + investor.beta)
        else:
            # Use true F for unexplored patches
            F_estimated = patch.failure_risk

        # Standard utility formula with estimated F
        return (W + T*P) * ((1 - F_estimated)**T)

    def choose_patch(self, investor: 'Investor', candidates: list) -> 'BusinessPatch':
        """Choose patch with highest utility (using learned beliefs)."""
        if not candidates:
            return investor.patch

        utilities = [
            (self.calculate_utility(investor, patch), patch)
            for patch in candidates
        ]

        _, best_patch = max(utilities, key=lambda x: x[0])
        return best_patch

    def get_name(self) -> str:
        return f"Bayesian Learning (T={self.time_horizon})"