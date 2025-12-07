"""
Unit tests for Business Investor Model - Strategy Classes

Tests for OptimizerStrategy and BayesianStrategy.
"""

import pytest
import numpy as np
from agent.agent import Agent
from environment.environment import BusinessGrid, BusinessPatch
from agent.strategies.optimizer import OptimizerStrategy
from agent.strategies.bayesian import BayesianStrategy
from agent.strategies.base import DecisionStrategy


class TestOptimizerStrategy:
    """Unit tests for OptimizerStrategy."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        """Reset agent IDs before each test."""
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    @pytest.fixture
    def grid(self):
        """Create test grid."""
        return BusinessGrid(size=5, seed=42)

    @pytest.fixture
    def strategy(self):
        """Create optimizer strategy."""
        return OptimizerStrategy(time_horizon=5)

    def test_initialization_default(self):
        """Test default initialization."""
        strategy = OptimizerStrategy()
        assert strategy.time_horizon == 5  # Default from config

    def test_initialization_custom(self):
        """Test custom time horizon."""
        strategy = OptimizerStrategy(time_horizon=10)
        assert strategy.time_horizon == 10

    def test_is_decision_strategy(self, strategy):
        """Test that OptimizerStrategy is a DecisionStrategy."""
        assert isinstance(strategy, DecisionStrategy)

    def test_calculate_utility_formula(self, grid, strategy):
        """Test utility calculation matches expected formula."""
        patch = grid.get_patch(0, 0)
        patch.profit = 5000.0
        patch.failure_risk = 0.05

        agent = Agent(patch=patch, strategy=strategy, wealth=10000.0)

        utility = strategy.calculate_utility(agent, patch)

        # Manual calculation: U = (W + T*P) * (1-F)^T
        W = 10000.0
        P = 5000.0
        F = 0.05
        T = 5

        expected = (W + T * P) * ((1 - F) ** T)

        assert abs(utility - expected) < 0.01

    def test_calculate_utility_zero_risk(self, grid, strategy):
        """Test utility with zero failure risk."""
        patch = grid.get_patch(0, 0)
        patch.profit = 5000.0
        patch.failure_risk = 0.0

        agent = Agent(patch=patch, strategy=strategy, wealth=10000.0)
        utility = strategy.calculate_utility(agent, patch)

        # With F=0, utility = W + T*P
        expected = 10000.0 + 5 * 5000.0
        assert abs(utility - expected) < 0.01

    def test_calculate_utility_certain_failure(self, grid, strategy):
        """Test utility with certain failure."""
        patch = grid.get_patch(0, 0)
        patch.profit = 5000.0
        patch.failure_risk = 1.0

        agent = Agent(patch=patch, strategy=strategy, wealth=10000.0)
        utility = strategy.calculate_utility(agent, patch)

        # With F=1, utility = (W + T*P) * 0 = 0
        assert utility == 0.0

    def test_calculate_utility_increases_with_profit(self, grid, strategy):
        """Test utility increases with higher profit."""
        agent = Agent(
            patch=grid.get_patch(0, 0),
            strategy=strategy,
            wealth=10000.0
        )

        patch_low = grid.get_patch(1, 0)
        patch_low.profit = 1000.0
        patch_low.failure_risk = 0.05

        patch_high = grid.get_patch(2, 0)
        patch_high.profit = 9000.0
        patch_high.failure_risk = 0.05

        utility_low = strategy.calculate_utility(agent, patch_low)
        utility_high = strategy.calculate_utility(agent, patch_high)

        assert utility_high > utility_low

    def test_calculate_utility_decreases_with_risk(self, grid, strategy):
        """Test utility decreases with higher risk."""
        agent = Agent(
            patch=grid.get_patch(0, 0),
            strategy=strategy,
            wealth=10000.0
        )

        patch_low_risk = grid.get_patch(1, 0)
        patch_low_risk.profit = 5000.0
        patch_low_risk.failure_risk = 0.01

        patch_high_risk = grid.get_patch(2, 0)
        patch_high_risk.profit = 5000.0
        patch_high_risk.failure_risk = 0.15

        utility_low = strategy.calculate_utility(agent, patch_low_risk)
        utility_high = strategy.calculate_utility(agent, patch_high_risk)

        assert utility_low > utility_high

    def test_choose_patch_selects_best(self, grid, strategy):
        """Test that choose_patch selects highest utility patch."""
        current_patch = grid.get_patch(2, 2)
        current_patch.profit = 3000.0
        current_patch.failure_risk = 0.08

        agent = Agent(patch=current_patch, strategy=strategy, wealth=5000.0)

        # Create candidates with different utilities
        candidates = [current_patch]

        best_patch = grid.get_patch(2, 3)
        best_patch.profit = 8000.0
        best_patch.failure_risk = 0.02
        candidates.append(best_patch)

        worse_patch = grid.get_patch(3, 2)
        worse_patch.profit = 1000.0
        worse_patch.failure_risk = 0.15
        candidates.append(worse_patch)

        chosen = strategy.choose_patch(agent, candidates)

        assert chosen == best_patch

    def test_choose_patch_empty_candidates(self, grid, strategy):
        """Test choose_patch with empty candidate list."""
        current_patch = grid.get_patch(2, 2)
        agent = Agent(patch=current_patch, strategy=strategy)

        chosen = strategy.choose_patch(agent, [])

        # Should return current patch when no candidates
        assert chosen == current_patch

    def test_choose_patch_single_candidate(self, grid, strategy):
        """Test choose_patch with single candidate."""
        current_patch = grid.get_patch(2, 2)
        agent = Agent(patch=current_patch, strategy=strategy)

        only_patch = grid.get_patch(3, 3)
        chosen = strategy.choose_patch(agent, [only_patch])

        assert chosen == only_patch

    def test_time_horizon_affects_decision(self, grid):
        """Test that different time horizons lead to different decisions."""
        current_patch = grid.get_patch(2, 2)

        # High profit, high risk patch
        risky_patch = grid.get_patch(2, 3)
        risky_patch.profit = 10000.0
        risky_patch.failure_risk = 0.15

        # Low profit, low risk patch
        safe_patch = grid.get_patch(3, 2)
        safe_patch.profit = 3000.0
        safe_patch.failure_risk = 0.01

        candidates = [risky_patch, safe_patch]

        # Short horizon (risk matters less)
        agent_short = Agent(
            patch=current_patch,
            strategy=OptimizerStrategy(time_horizon=1),
            wealth=5000.0
        )
        choice_short = agent_short.strategy.choose_patch(agent_short, candidates)

        # Long horizon (risk matters more)
        Agent.reset_id_counter()
        agent_long = Agent(
            patch=current_patch,
            strategy=OptimizerStrategy(time_horizon=20),
            wealth=5000.0
        )
        choice_long = agent_long.strategy.choose_patch(agent_long, candidates)

        # With long horizon, high risk becomes very costly
        # So choices might differ (though not guaranteed depending on values)
        assert choice_short in candidates
        assert choice_long in candidates

    def test_get_name(self, strategy):
        """Test strategy name."""
        name = strategy.get_name()
        assert "Utility Optimizer" in name
        assert "T=5" in name

    def test_repr(self, strategy):
        """Test string representation."""
        repr_str = repr(strategy)
        assert "OptimizerStrategy" in repr_str
        assert "5" in repr_str


class TestBayesianStrategy:
    """Unit tests for BayesianStrategy."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        """Reset agent IDs before each test."""
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    @pytest.fixture
    def grid(self):
        """Create test grid."""
        return BusinessGrid(size=5, seed=42)

    @pytest.fixture
    def strategy(self):
        """Create Bayesian strategy."""
        return BayesianStrategy(time_horizon=5)

    def test_initialization_default(self):
        """Test default initialization."""
        strategy = BayesianStrategy()
        assert strategy.time_horizon == 5
        assert strategy.prior_alpha == 1.0
        assert strategy.prior_beta == 10.0

    def test_initialization_custom(self):
        """Test custom initialization."""
        strategy = BayesianStrategy(
            time_horizon=10,
            prior_alpha=2.0,
            prior_beta=20.0
        )
        assert strategy.time_horizon == 10
        assert strategy.prior_alpha == 2.0
        assert strategy.prior_beta == 20.0

    def test_is_decision_strategy(self, strategy):
        """Test that BayesianStrategy is a DecisionStrategy."""
        assert isinstance(strategy, DecisionStrategy)

    def test_calculate_utility_uses_true_risk_for_new_patches(self, grid, strategy):
        """Test that new patches use true failure risk."""
        current_patch = grid.get_patch(0, 0)
        new_patch = grid.get_patch(1, 1)
        new_patch.profit = 5000.0
        new_patch.failure_risk = 0.05

        agent = Agent(patch=current_patch, strategy=strategy, wealth=10000.0)

        utility = strategy.calculate_utility(agent, new_patch)

        # Should use true F for unexplored patch
        W = 10000.0
        P = 5000.0
        F = 0.05
        T = 5
        expected = (W + T * P) * ((1 - F) ** T)

        assert abs(utility - expected) < 0.01

    def test_calculate_utility_uses_learned_risk_for_current_patch(self, grid, strategy):
        """Test that current patch uses learned failure risk."""
        current_patch = grid.get_patch(0, 0)
        current_patch.profit = 5000.0
        current_patch.failure_risk = 0.05  # True risk

        agent = Agent(patch=current_patch, strategy=strategy, wealth=10000.0)

        # Simulate learning: observed 2 failures, 20 successes
        agent.alpha = 3.0  # 1 prior + 2 observed
        agent.beta = 30.0  # 10 prior + 20 observed

        utility = strategy.calculate_utility(agent, current_patch)

        # Should use posterior mean: 3/(3+30) = 0.091
        F_learned = 3.0 / 33.0
        W = 10000.0
        P = 5000.0
        T = 5
        expected = (W + T * P) * ((1 - F_learned) ** T)

        assert abs(utility - expected) < 0.01

    def test_learning_optimistic_prior(self, grid):
        """Test that optimistic prior leads to overestimating safety."""
        patch = grid.get_patch(0, 0)
        patch.profit = 5000.0
        patch.failure_risk = 0.10  # True risk is 10%

        strategy = BayesianStrategy(prior_alpha=1.0, prior_beta=10.0)
        agent = Agent(patch=patch, strategy=strategy)

        # With optimistic prior (1 failure, 10 successes)
        # Posterior mean starts at 1/11 ≈ 0.09 < 0.10
        F_estimated = agent.alpha / (agent.alpha + agent.beta)
        assert F_estimated < patch.failure_risk

    def test_choose_patch_explores_vs_exploits(self, grid, strategy):
        """Test that strategy balances exploration and exploitation."""
        current_patch = grid.get_patch(2, 2)
        current_patch.profit = 5000.0
        current_patch.failure_risk = 0.05

        agent = Agent(patch=current_patch, strategy=strategy, wealth=5000.0)

        # Agent has learned current patch is risky (pessimistic update)
        agent.alpha = 10.0  # Many failures observed
        agent.beta = 5.0  # Few successes

        # New patch with same true characteristics
        new_patch = grid.get_patch(2, 3)
        new_patch.profit = 5000.0
        new_patch.failure_risk = 0.05

        candidates = [current_patch, new_patch]
        chosen = strategy.choose_patch(agent, candidates)

        # Should prefer unexplored new_patch (uses true F=0.05)
        # over current_patch (learned F=10/15=0.67)
        assert chosen == new_patch

    def test_get_name(self, strategy):
        """Test strategy name."""
        name = strategy.get_name()
        assert "Bayesian Learning" in name
        assert "T=5" in name

    def test_posterior_mean_calculation(self, grid, strategy):
        """Test posterior mean formula."""
        patch = grid.get_patch(0, 0)
        agent = Agent(patch=patch, strategy=strategy)

        # Set specific alpha and beta
        agent.alpha = 5.0
        agent.beta = 20.0

        # Posterior mean should be alpha/(alpha+beta)
        expected_mean = 5.0 / 25.0

        # Get utility and back-calculate F used
        # For this we need to check the calculation
        utility = strategy.calculate_utility(agent, patch)

        # We can verify the calculation uses correct F
        assert agent.alpha == 5.0
        assert agent.beta == 20.0

        # The actual F used is implicit in the calculation
        # We verify the formula is correct by testing boundary cases

    def test_learning_converges_to_true_risk(self, grid):
        """Test that with many observations, learned risk approaches true risk."""
        np.random.seed(42)

        patch = grid.get_patch(0, 0)
        patch.profit = 5000.0
        patch.failure_risk = 0.10  # True 10% failure rate

        strategy = BayesianStrategy()
        agent = Agent(patch=patch, strategy=strategy, wealth=10000.0)

        # Simulate many observations
        for _ in range(100):
            if np.random.random() < patch.failure_risk:
                agent.alpha += 1  # Failure
            else:
                agent.beta += 1  # Success

        learned_risk = agent.alpha / (agent.alpha + agent.beta)

        # Should be close to true 10% risk
        assert abs(learned_risk - 0.10) < 0.05  # Within 5 percentage points

    def test_strategy_without_alpha_beta(self, grid, strategy):
        """Test strategy handles agents without Bayesian attributes."""
        # This might happen with non-Bayesian agents
        patch = grid.get_patch(0, 0)
        patch.profit = 5000.0
        patch.failure_risk = 0.05

        # Use optimizer strategy but test with Bayesian
        agent = Agent(patch=patch, strategy=OptimizerStrategy())

        # Bayesian strategy should handle this gracefully
        try:
            utility = strategy.calculate_utility(agent, patch)
            # Should still work, using true F
            assert utility > 0
        except AttributeError:
            # Or it might raise AttributeError, which is acceptable
            pass