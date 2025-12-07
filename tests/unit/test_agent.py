"""
Unit tests for Business Investor Model - Agent Module

Tests for Agent (Investor) class.
"""

import pytest
import numpy as np
from agent.agent import Agent
from environment.environment import BusinessGrid, BusinessPatch
from agent.strategies.optimizer import OptimizerStrategy
from agent.strategies.bayesian import BayesianStrategy
from config import INITIAL_WEALTH, TIME_HORIZON


class TestAgent:
    """Unit tests for Agent class."""

    @pytest.fixture(autouse=True)
    def reset_agent_ids(self):
        """Reset agent ID counter before each test."""
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    @pytest.fixture
    def grid(self):
        """Create a test grid."""
        return BusinessGrid(size=5, seed=42)

    @pytest.fixture
    def strategy(self):
        """Create a test strategy."""
        return OptimizerStrategy()

    @pytest.fixture
    def patch(self, grid):
        """Get a test patch."""
        return grid.get_patch(2, 2)

    def test_agent_initialization(self, patch, strategy):
        """Test agent initialization with default wealth."""
        agent = Agent(patch=patch, strategy=strategy)

        assert agent.id == 0
        assert agent.wealth == INITIAL_WEALTH
        assert agent.patch == patch
        assert agent.strategy == strategy
        assert not agent.failed
        assert agent.total_failures == 0
        assert patch.occupant == agent

    def test_agent_initialization_custom_wealth(self, patch, strategy):
        """Test agent initialization with custom wealth."""
        agent = Agent(patch=patch, strategy=strategy, wealth=5000.0)

        assert agent.wealth == 5000.0

    def test_agent_unique_ids(self, grid, strategy):
        """Test that agents get unique sequential IDs."""
        patch1 = grid.get_patch(0, 0)
        patch2 = grid.get_patch(1, 1)
        patch3 = grid.get_patch(2, 2)

        agent1 = Agent(patch=patch1, strategy=strategy)
        agent2 = Agent(patch=patch2, strategy=strategy)
        agent3 = Agent(patch=patch3, strategy=strategy)

        assert agent1.id == 0
        assert agent2.id == 1
        assert agent3.id == 2

    def test_agent_occupies_patch(self, patch, strategy):
        """Test that agent properly occupies patch on creation."""
        agent = Agent(patch=patch, strategy=strategy)

        assert patch.is_occupied()
        assert patch.occupant == agent

    def test_reset_id_counter(self, patch, strategy):
        """Test resetting ID counter."""
        agent1 = Agent(patch=patch, strategy=strategy)
        assert agent1.id == 0

        Agent.reset_id_counter()

        # Need a new patch since first is occupied
        grid = BusinessGrid(size=5, seed=42)
        new_patch = grid.get_patch(0, 0)
        agent2 = Agent(patch=new_patch, strategy=strategy)
        assert agent2.id == 0  # ID resets

    def test_get_candidate_patches_center(self, grid, strategy):
        """Test getting candidates from center patch."""
        center_patch = grid.get_patch(2, 2)
        agent = Agent(patch=center_patch, strategy=strategy)

        candidates = agent.get_candidate_patches(grid)

        # Should include 8 unoccupied neighbors + current patch = 9
        assert len(candidates) == 9
        assert center_patch in candidates

    def test_get_candidate_patches_excludes_occupied(self, grid, strategy):
        """Test that candidates exclude occupied neighbors."""
        center_patch = grid.get_patch(2, 2)
        agent = Agent(patch=center_patch, strategy=strategy)

        # Occupy a neighbor
        neighbor = grid.get_patch(2, 3)
        neighbor.occupant = "OtherInvestor"

        candidates = agent.get_candidate_patches(grid)

        # Should be 7 unoccupied neighbors + current = 8
        assert len(candidates) == 8
        assert neighbor not in candidates
        assert center_patch in candidates

    def test_get_candidate_patches_corner(self, grid, strategy):
        """Test getting candidates from corner patch."""
        corner_patch = grid.get_patch(0, 0)
        agent = Agent(patch=corner_patch, strategy=strategy)

        candidates = agent.get_candidate_patches(grid)

        # Corner has 3 neighbors + current = 4
        assert len(candidates) == 4
        assert corner_patch in candidates

    def test_update_wealth_adds_profit(self, patch, strategy):
        """Test that update_wealth adds patch profit."""
        np.random.seed(42)
        patch.profit = 5000.0
        patch.failure_risk = 0.0  # No failure

        agent = Agent(patch=patch, strategy=strategy, wealth=10000.0)
        initial_wealth = agent.wealth

        agent.update_wealth()

        assert agent.wealth == initial_wealth + 5000.0
        assert not agent.failed

    def test_update_wealth_failure_zeros_wealth(self, patch, strategy):
        """Test that business failure zeros out wealth."""
        np.random.seed(42)
        patch.profit = 5000.0
        patch.failure_risk = 1.0  # Guaranteed failure

        agent = Agent(patch=patch, strategy=strategy, wealth=10000.0)
        agent.update_wealth()

        assert agent.wealth == 0.0
        assert agent.failed
        assert agent.total_failures == 1

    def test_update_wealth_multiple_failures(self, patch, strategy):
        """Test tracking multiple failures."""
        np.random.seed(42)
        patch.profit = 5000.0
        patch.failure_risk = 1.0  # Guaranteed failure

        agent = Agent(patch=patch, strategy=strategy, wealth=10000.0)

        agent.update_wealth()
        assert agent.total_failures == 1

        # Can fail again
        agent.wealth = 5000.0
        agent.update_wealth()
        assert agent.total_failures == 2

    def test_update_wealth_stochastic(self, patch, strategy):
        """Test stochastic nature of failures."""
        patch.profit = 1000.0
        patch.failure_risk = 0.5

        # Run many times and check we get both outcomes
        failures = 0
        successes = 0

        for _ in range(100):
            Agent.reset_id_counter()
            grid = BusinessGrid(size=5, seed=None)
            test_patch = grid.get_patch(2, 2)
            test_patch.profit = 1000.0
            test_patch.failure_risk = 0.5

            agent = Agent(patch=test_patch, strategy=strategy, wealth=1000.0)
            agent.update_wealth()

            if agent.failed:
                failures += 1
            else:
                successes += 1

        # With 50% risk and 100 trials, we should see both outcomes
        assert failures > 0
        assert successes > 0

    def test_reposition_stays_if_current_best(self, grid, strategy):
        """Test agent stays if current patch is best."""
        # Create agent at high-profit, low-risk patch
        best_patch = grid.get_patch(2, 2)
        best_patch.profit = 10000.0
        best_patch.failure_risk = 0.01

        agent = Agent(patch=best_patch, strategy=strategy, wealth=5000.0)

        # Make neighbors worse
        for neighbor in best_patch.get_neighbors(grid):
            neighbor.profit = 1000.0
            neighbor.failure_risk = 0.1

        agent.reposition(grid)

        # Should stay at best patch
        assert agent.patch == best_patch

    def test_reposition_moves_to_better_patch(self, grid, strategy):
        """Test agent moves to better patch."""
        # Create agent at poor patch
        poor_patch = grid.get_patch(2, 2)
        poor_patch.profit = 1000.0
        poor_patch.failure_risk = 0.1

        agent = Agent(patch=poor_patch, strategy=strategy, wealth=5000.0)

        # Make a neighbor much better
        better_patch = grid.get_patch(2, 3)
        better_patch.profit = 10000.0
        better_patch.failure_risk = 0.01

        agent.reposition(grid)

        # Should move to better patch
        assert agent.patch == better_patch
        assert not poor_patch.is_occupied()
        assert better_patch.is_occupied()
        assert better_patch.occupant == agent

    def test_reposition_updates_bayesian_beliefs(self, grid):
        """Test that repositioning resets Bayesian beliefs."""
        strategy = BayesianStrategy()
        patch1 = grid.get_patch(2, 2)
        agent = Agent(patch=patch1, strategy=strategy)

        # Simulate experience at patch1
        agent.alpha = 5.0
        agent.beta = 20.0
        agent.years_at_patch = 10

        # Move to different patch
        patch2 = grid.get_patch(2, 3)
        patch2.profit = 10000.0
        patch1.profit = 1000.0

        agent.reposition(grid)

        # Beliefs should reset if moved
        if agent.patch != patch1:
            assert agent.alpha == 1.0
            assert agent.beta == 10.0
            assert agent.years_at_patch == 0

    def test_get_expected_utility(self, patch, strategy):
        """Test getting expected utility."""
        patch.profit = 5000.0
        patch.failure_risk = 0.05

        agent = Agent(patch=patch, strategy=strategy, wealth=10000.0)
        utility = agent.get_expected_utility()

        # Should be positive and calculable
        assert utility > 0
        assert isinstance(utility, float)

    def test_get_stats(self, patch, strategy):
        """Test getting agent statistics."""
        patch.profit = 5000.0
        patch.failure_risk = 0.05

        agent = Agent(patch=patch, strategy=strategy, wealth=10000.0)
        stats = agent.get_stats()

        assert stats['id'] == 0
        assert stats['wealth'] == 10000.0
        assert stats['patch_x'] == patch.x
        assert stats['patch_y'] == patch.y
        assert stats['profit'] == 5000.0
        assert stats['risk'] == 0.05
        assert not stats['failed']
        assert stats['total_failures'] == 0
        assert 'utility' in stats

    def test_bayesian_learning_updates_on_success(self, grid):
        """Test Bayesian belief update on success."""
        np.random.seed(42)
        strategy = BayesianStrategy()
        patch = grid.get_patch(2, 2)
        patch.profit = 5000.0
        patch.failure_risk = 0.0  # No failure

        agent = Agent(patch=patch, strategy=strategy, wealth=1000.0)

        initial_beta = agent.beta
        agent.update_wealth()

        # Beta should increase on success
        assert agent.beta == initial_beta + 1
        assert not agent.failed

    def test_bayesian_learning_updates_on_failure(self, grid):
        """Test Bayesian belief update on failure."""
        np.random.seed(42)
        strategy = BayesianStrategy()
        patch = grid.get_patch(2, 2)
        patch.profit = 5000.0
        patch.failure_risk = 1.0  # Guaranteed failure

        agent = Agent(patch=patch, strategy=strategy, wealth=1000.0)

        initial_alpha = agent.alpha
        agent.update_wealth()

        # Alpha should increase on failure
        assert agent.alpha == initial_alpha + 1
        assert agent.failed

    def test_agent_repr(self, patch, strategy):
        """Test string representation."""
        agent = Agent(patch=patch, strategy=strategy, wealth=12345.0)
        repr_str = repr(agent)

        assert "Investor" in repr_str
        assert "12345" in repr_str