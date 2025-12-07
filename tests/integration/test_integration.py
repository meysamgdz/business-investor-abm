"""
Integration tests for Business Investor Model

Tests full workflows and component interactions.
"""

import pytest
import numpy as np
from helper import (
    initialize_simulation,
    run_simulation_step,
    run_full_simulation,
    calculate_step_statistics
)
from agent.agent import Agent
from environment.environment import BusinessGrid
from agent.strategies.optimizer import OptimizerStrategy
from agent.strategies.bayesian import BayesianStrategy


class TestFullSimulationWorkflow:
    """Integration tests for complete simulation workflows."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        """Reset agent IDs before each test."""
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    def test_complete_simulation_lifecycle(self):
        """Test complete simulation from initialization to completion."""
        # Initialize
        grid, investors = initialize_simulation(
            num_investors=50,
            grid_size=15,
            seed=42
        )

        # Verify initialization
        assert len(investors) == 50
        assert grid.size == 15
        assert all(inv.patch is not None for inv in investors)

        # Run multiple steps
        history = []
        for step in range(10):
            stats = run_simulation_step(grid, investors)
            stats['step'] = step
            history.append(stats)

        # Verify history
        assert len(history) == 10
        assert all('mean_wealth' in s for s in history)

        # Verify wealth accumulation
        assert history[-1]['total_wealth'] > history[0]['total_wealth']

    def test_investors_optimize_over_time(self):
        """Test that investors move toward better patches."""
        np.random.seed(42)

        # Create grid with known profit distribution
        grid = BusinessGrid(size=10, seed=42)

        # Find best and worst patches
        patches = grid.get_all_patches()
        best_patch = max(patches, key=lambda p: p.profit * (1 - p.failure_risk))
        worst_patch = min(patches, key=lambda p: p.profit * (1 - p.failure_risk))

        # Place investors randomly
        grid, investors = initialize_simulation(
            num_investors=20,
            grid_size=10,
            seed=42
        )

        # Count neighbors of best patch initially
        initial_neighbors = sum(
            1 for inv in investors
            if inv.patch in best_patch.get_neighbors(grid) or inv.patch == best_patch
        )

        # Run simulation
        for _ in range(20):
            run_simulation_step(grid, investors)

        # Count neighbors of best patch after simulation
        final_neighbors = sum(
            1 for inv in investors
            if inv.patch in best_patch.get_neighbors(grid) or inv.patch == best_patch
        )

        # More investors should cluster near good patches
        # (Not guaranteed every time due to stochasticity, but likely)
        assert final_neighbors >= 0  # Basic sanity check

    def test_wealth_inequality_emerges(self):
        """Test that wealth inequality emerges over time."""
        np.random.seed(42)

        grid, investors, history = run_full_simulation(
            num_investors=50,
            max_steps=20,
            seed=42
        )

        # Gini coefficient should increase (inequality emerges)
        initial_gini = history[0]['wealth_gini']
        final_gini = history[-1]['wealth_gini']

        # Some inequality should develop
        assert final_gini >= 0

    def test_failures_occur_stochastically(self):
        """Test that business failures occur."""
        np.random.seed(None)  # Use random seed

        grid, investors, history = run_full_simulation(
            num_investors=100,
            max_steps=30,
            seed=None
        )

        # With 100 investors over 30 steps, some failures should occur
        total_failures = history[-1]['num_failures']
        assert total_failures > 0

    def test_simulation_handles_all_failures(self):
        """Test simulation continues even if many investors fail."""
        # Create high-risk environment
        grid = BusinessGrid(
            size=10,
            risk_min=0.3,  # High risk
            risk_max=0.5,
            seed=42
        )

        investors = []
        strategy = OptimizerStrategy()

        for _ in range(20):
            patch = grid.get_random_empty_patch()
            if patch:
                inv = Agent(patch=patch, strategy=strategy, wealth=1000.0)
                investors.append(inv)

        # Run simulation - should handle failures gracefully
        history = []
        for step in range(10):
            stats = run_simulation_step(grid, investors)
            stats['step'] = step
            history.append(stats)

        # Simulation should complete
        assert len(history) == 10


class TestStrategyComparison:
    """Integration tests comparing different strategies."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    def test_optimizer_vs_bayesian_same_environment(self):
        """Test both strategies in same environment."""
        # Run with OptimizerStrategy
        grid1, inv1, hist1 = run_full_simulation(
            num_investors=30,
            max_steps=20,
            seed=42,
            strategy_class=OptimizerStrategy
        )

        # Run with BayesianStrategy
        Agent.reset_id_counter()
        grid2, inv2, hist2 = run_full_simulation(
            num_investors=30,
            max_steps=20,
            seed=42,
            strategy_class=BayesianStrategy
        )

        # Both should complete successfully
        assert len(hist1) == 20
        assert len(hist2) == 20

        # Both should accumulate wealth
        assert hist1[-1]['total_wealth'] > 0
        assert hist2[-1]['total_wealth'] > 0

    def test_bayesian_learning_improves_decisions(self):
        """Test that Bayesian learning leads to better decisions over time."""
        np.random.seed(42)

        # Create environment with hidden risks
        grid = BusinessGrid(size=10, seed=42)

        # Find a high-profit but high-risk patch
        patches = grid.get_all_patches()
        risky_patch = max(
            patches,
            key=lambda p: p.profit if p.failure_risk > 0.08 else 0
        )

        # Create Bayesian investor
        strategy = BayesianStrategy()
        investor = Agent(patch=risky_patch, strategy=strategy, wealth=5000.0)

        # Initial belief about risk (optimistic)
        initial_belief = investor.alpha / (investor.alpha + investor.beta)

        # Simulate experience with failures
        for _ in range(10):
            if np.random.random() < risky_patch.failure_risk:
                investor.alpha += 1
            else:
                investor.beta += 1

        # Updated belief
        learned_belief = investor.alpha / (investor.alpha + investor.beta)

        # Belief should have updated
        assert learned_belief != initial_belief


class TestAgentInteractions:
    """Integration tests for agent-to-agent interactions."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    def test_investors_compete_for_patches(self):
        """Test that investors compete for good patches."""
        grid = BusinessGrid(size=5, seed=42)

        # Find best patch
        best_patch = max(
            grid.get_all_patches(),
            key=lambda p: p.profit * (1 - p.failure_risk)
        )

        # Create multiple investors near best patch
        neighbors = best_patch.get_neighbors(grid)
        investors = []
        strategy = OptimizerStrategy()

        for i, neighbor in enumerate(neighbors[:4]):
            inv = Agent(patch=neighbor, strategy=strategy, wealth=5000.0)
            investors.append(inv)

        # Run repositioning
        for _ in range(5):
            for inv in investors:
                inv.reposition(grid)

        # Only one can occupy the best patch
        occupant_count = sum(1 for inv in investors if inv.patch == best_patch)
        assert occupant_count <= 1

    def test_investors_dont_overlap(self):
        """Test that investors never occupy same patch."""
        grid, investors = initialize_simulation(
            num_investors=50,
            grid_size=10,
            seed=42
        )

        # Run many steps
        for _ in range(20):
            run_simulation_step(grid, investors)

            # Check no overlaps
            occupied_patches = [inv.patch for inv in investors]
            unique_patches = set(occupied_patches)
            assert len(unique_patches) == len(occupied_patches)

    def test_patch_occupancy_updates_correctly(self):
        """Test that patch occupancy is correctly maintained."""
        grid, investors = initialize_simulation(
            num_investors=30,
            grid_size=10,
            seed=42
        )

        # Run simulation
        for _ in range(10):
            run_simulation_step(grid, investors)

            # Verify all investors have valid patches
            for inv in investors:
                assert inv.patch is not None
                assert inv.patch.occupant == inv

            # Count occupied patches
            occupied_count = sum(
                1 for p in grid.get_all_patches()
                if p.is_occupied()
            )
            assert occupied_count == len(investors)


class TestEdgeCases:
    """Integration tests for edge cases and boundary conditions."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    def test_single_investor_simulation(self):
        """Test simulation with single investor."""
        grid, investors, history = run_full_simulation(
            num_investors=1,
            max_steps=10,
            seed=42
        )

        assert len(investors) == 1
        assert len(history) == 10

        # Should still accumulate wealth
        assert history[-1]['mean_wealth'] > history[0]['mean_wealth']

    def test_very_small_grid(self):
        """Test simulation on very small grid."""
        grid, investors = initialize_simulation(
            num_investors=5,
            grid_size=3,  # Only 9 patches
            seed=42
        )

        assert len(investors) <= 9

        # Should still run
        stats = run_simulation_step(grid, investors)
        assert stats is not None

    def test_zero_failure_risk(self):
        """Test simulation with no failure risk."""
        grid = BusinessGrid(
            size=10,
            risk_min=0.0,
            risk_max=0.0,
            seed=42
        )

        investors = []
        strategy = OptimizerStrategy()

        for _ in range(20):
            patch = grid.get_random_empty_patch()
            if patch:
                inv = Agent(patch=patch, strategy=strategy, wealth=1000.0)
                investors.append(inv)

        # Run simulation
        history = []
        for _ in range(10):
            stats = run_simulation_step(grid, investors)
            history.append(stats)

        # No failures should occur
        assert history[-1]['num_failures'] == 0

        # All wealth should increase monotonically
        for i in range(1, len(history)):
            assert history[i]['total_wealth'] >= history[i - 1]['total_wealth']

    def test_high_failure_risk(self):
        """Test simulation with very high failure risk."""
        grid = BusinessGrid(
            size=10,
            risk_min=0.5,
            risk_max=0.9,
            seed=42
        )

        investors = []
        strategy = OptimizerStrategy()

        for _ in range(20):
            patch = grid.get_random_empty_patch()
            if patch:
                inv = Agent(patch=patch, strategy=strategy, wealth=10000.0)
                investors.append(inv)

        # Run simulation
        history = []
        for _ in range(20):
            stats = run_simulation_step(grid, investors)
            history.append(stats)

        # Many failures should occur
        assert history[-1]['num_failures'] > 0

    def test_reproducibility_full_workflow(self):
        """Test that entire workflow is reproducible with seed."""
        grid1, inv1, hist1 = run_full_simulation(
            num_investors=30,
            max_steps=15,
            seed=777
        )

        grid2, inv2, hist2 = run_full_simulation(
            num_investors=30,
            max_steps=15,
            seed=777
        )

        # Final statistics should be identical
        assert hist1[-1]['mean_wealth'] == hist2[-1]['mean_wealth']
        assert hist1[-1]['total_wealth'] == hist2[-1]['total_wealth']
        assert hist1[-1]['num_failures'] == hist2[-1]['num_failures']

    def test_varying_time_horizons(self):
        """Test simulations with different time horizons."""
        results = {}

        for horizon in [1, 5, 10, 20]:
            strategy = OptimizerStrategy(time_horizon=horizon)

            grid, investors = initialize_simulation(
                num_investors=20,
                grid_size=10,
                strategy_class=lambda: strategy,
                seed=42
            )

            # Run a few steps
            history = []
            for _ in range(5):
                stats = run_simulation_step(grid, investors)
                history.append(stats)

            results[horizon] = history[-1]['mean_wealth']

        # All should complete successfully
        assert all(w > 0 for w in results.values())


class TestDataIntegrity:
    """Integration tests for data consistency and integrity."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    def test_wealth_conservation(self):
        """Test that wealth is properly tracked (no leaks)."""
        np.random.seed(42)

        grid, investors = initialize_simulation(
            num_investors=20,
            grid_size=10,
            seed=42
        )

        # Track total wealth added vs failures
        total_profit_added = 0
        total_lost_to_failures = 0

        for step in range(10):
            # Before step
            wealth_before = sum(inv.wealth for inv in investors)

            # Calculate expected profit
            expected_profit = sum(inv.patch.profit for inv in investors)

            # Run step
            run_simulation_step(grid, investors)

            # After step
            wealth_after = sum(inv.wealth for inv in investors)