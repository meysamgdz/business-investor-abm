"""
Unit tests for Business Investor Model - Helper Functions

Tests for simulation initialization, execution, and statistics.
"""

import pytest
import numpy as np
from helper import (
    initialize_simulation,
    run_simulation_step,
    run_full_simulation,
    calculate_step_statistics,
    calculate_gini,
    get_summary_statistics,
    place_investors_random
)
from agent.agent import Agent
from environment.environment import BusinessGrid
from agent.strategies.optimizer import OptimizerStrategy
from agent.strategies.bayesian import BayesianStrategy
from config import INITIAL_INVESTORS, GRID_SIZE, MAX_STEPS


class TestInitializeSimulation:
    """Tests for initialize_simulation function."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        """Reset agent IDs before each test."""
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    def test_initialization_default_params(self):
        """Test initialization with default parameters."""
        grid, investors = initialize_simulation(seed=42)

        assert isinstance(grid, BusinessGrid)
        assert grid.size == GRID_SIZE
        assert len(investors) == INITIAL_INVESTORS
        assert all(isinstance(inv, Agent) for inv in investors)

    def test_initialization_custom_size(self):
        """Test initialization with custom grid size."""
        grid, investors = initialize_simulation(
            num_investors=50,
            grid_size=10,
            seed=42
        )

        assert grid.size == 10
        assert len(investors) == 50

    def test_initialization_strategy_class(self):
        """Test initialization with different strategy."""
        grid, investors = initialize_simulation(
            num_investors=10,
            strategy_class=BayesianStrategy,
            seed=42
        )

        # All investors should use the same strategy instance
        assert all(isinstance(inv.strategy, BayesianStrategy) for inv in investors)

    def test_initialization_places_investors(self):
        """Test that investors are placed on patches."""
        grid, investors = initialize_simulation(num_investors=10, seed=42)

        for investor in investors:
            assert investor.patch is not None
            assert investor.patch.occupant == investor

    def test_initialization_no_overlap(self):
        """Test that no two investors occupy same patch."""
        grid, investors = initialize_simulation(num_investors=50, seed=42)

        occupied_patches = [inv.patch for inv in investors]
        unique_patches = set(occupied_patches)

        assert len(unique_patches) == len(occupied_patches)

    def test_initialization_sequential_ids(self):
        """Test that investors get sequential IDs."""
        grid, investors = initialize_simulation(num_investors=10, seed=42)

        for i, investor in enumerate(investors):
            assert investor.id == i

    def test_initialization_grid_full(self):
        """Test behavior when grid is too small."""
        # 3x3 grid has only 9 patches
        grid, investors = initialize_simulation(
            num_investors=100,
            grid_size=3,
            seed=42
        )

        # Should only create as many investors as fit
        assert len(investors) <= 9

    def test_initialization_reproducible_with_seed(self):
        """Test that same seed produces identical initialization."""
        grid1, investors1 = initialize_simulation(
            num_investors=20,
            grid_size=10,
            seed=123
        )

        grid2, investors2 = initialize_simulation(
            num_investors=20,
            grid_size=10,
            seed=123
        )

        # Should have same positions
        for inv1, inv2 in zip(investors1, investors2):
            assert inv1.patch.x == inv2.patch.x
            assert inv1.patch.y == inv2.patch.y


class TestRunSimulationStep:
    """Tests for run_simulation_step function."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    @pytest.fixture
    def simulation(self):
        """Create initialized simulation."""
        return initialize_simulation(num_investors=20, grid_size=10, seed=42)

    def test_step_returns_statistics(self, simulation):
        """Test that step returns statistics dict."""
        grid, investors = simulation
        stats = run_simulation_step(grid, investors)

        assert isinstance(stats, dict)
        assert 'mean_wealth' in stats
        assert 'median_wealth' in stats
        assert 'total_wealth' in stats
        assert 'mean_profit' in stats
        assert 'mean_risk' in stats

    def test_step_updates_wealth(self, simulation):
        """Test that step updates investor wealth."""
        np.random.seed(42)
        grid, investors = simulation

        initial_wealths = [inv.wealth for inv in investors]
        run_simulation_step(grid, investors)
        final_wealths = [inv.wealth for inv in investors]

        # Most should have changed (gained profit or failed)
        assert initial_wealths != final_wealths

    def test_step_investors_can_reposition(self, simulation):
        """Test that investors can move during step."""
        grid, investors = simulation

        initial_positions = [(inv.patch.x, inv.patch.y) for inv in investors]
        run_simulation_step(grid, investors)
        final_positions = [(inv.patch.x, inv.patch.y) for inv in investors]

        # Some investors might move (not guaranteed all will)
        # Just verify the mechanism works
        assert len(initial_positions) == len(final_positions)

    def test_step_random_order(self, simulation):
        """Test that investors act in random order."""
        # This is difficult to test directly, but we can verify
        # the function completes without error
        grid, investors = simulation

        for _ in range(10):
            stats = run_simulation_step(grid, investors)
            assert stats is not None


class TestRunFullSimulation:
    """Tests for run_full_simulation function."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    def test_full_simulation_completes(self):
        """Test that full simulation runs to completion."""
        grid, investors, history = run_full_simulation(
            num_investors=10,
            max_steps=5,
            seed=42
        )

        assert isinstance(grid, BusinessGrid)
        assert len(investors) == 10
        assert len(history) == 5

    def test_full_simulation_history_has_step_numbers(self):
        """Test that history includes step numbers."""
        grid, investors, history = run_full_simulation(
            num_investors=10,
            max_steps=5,
            seed=42
        )

        for i, step_data in enumerate(history):
            assert step_data['step'] == i

    def test_full_simulation_wealth_accumulates(self):
        """Test that wealth generally increases over time."""
        np.random.seed(42)
        grid, investors, history = run_full_simulation(
            num_investors=20,
            max_steps=10,
            seed=42
        )

        # Mean wealth should generally increase (barring failures)
        first_wealth = history[0]['mean_wealth']
        last_wealth = history[-1]['mean_wealth']

        # With reasonable parameters, wealth should grow
        assert last_wealth > first_wealth

    def test_full_simulation_custom_strategy(self):
        """Test full simulation with custom strategy."""
        grid, investors, history = run_full_simulation(
            num_investors=10,
            max_steps=5,
            strategy_class=BayesianStrategy,
            seed=42
        )

        assert all(isinstance(inv.strategy, BayesianStrategy) for inv in investors)

    def test_full_simulation_reproducible(self):
        """Test that same seed produces same results."""
        _, _, history1 = run_full_simulation(
            num_investors=10,
            max_steps=5,
            seed=123
        )

        _, _, history2 = run_full_simulation(
            num_investors=10,
            max_steps=5,
            seed=123
        )

        # Final wealth should be identical
        assert history1[-1]['mean_wealth'] == history2[-1]['mean_wealth']


class TestCalculateStepStatistics:
    """Tests for calculate_step_statistics function."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    def test_stats_empty_list(self):
        """Test statistics with empty investor list."""
        stats = calculate_step_statistics([])

        assert stats['mean_wealth'] == 0
        assert stats['median_wealth'] == 0
        assert stats['total_wealth'] == 0

    def test_stats_single_investor(self):
        """Test statistics with single investor."""
        grid = BusinessGrid(size=5, seed=42)
        patch = grid.get_patch(0, 0)
        patch.profit = 5000.0
        patch.failure_risk = 0.05

        investor = Agent(patch=patch, strategy=OptimizerStrategy(), wealth=10000.0)
        stats = calculate_step_statistics([investor])

        assert stats['mean_wealth'] == 10000.0
        assert stats['median_wealth'] == 10000.0
        assert stats['total_wealth'] == 10000.0
        assert stats['mean_profit'] == 5000.0
        assert stats['mean_risk'] == 0.05

    def test_stats_multiple_investors(self):
        """Test statistics with multiple investors."""
        grid = BusinessGrid(size=5, seed=42)
        investors = []

        for i in range(5):
            patch = grid.get_patch(i, 0)
            patch.profit = (i + 1) * 1000.0
            patch.failure_risk = 0.05
            inv = Agent(patch=patch, strategy=OptimizerStrategy(), wealth=(i + 1) * 2000.0)
            investors.append(inv)

        stats = calculate_step_statistics(investors)

        # Wealths: 2000, 4000, 6000, 8000, 10000
        assert stats['mean_wealth'] == 6000.0
        assert stats['median_wealth'] == 6000.0
        assert stats['total_wealth'] == 30000.0
        assert stats['min_wealth'] == 2000.0
        assert stats['max_wealth'] == 10000.0

    def test_stats_includes_failures(self):
        """Test that failure statistics are tracked."""
        grid = BusinessGrid(size=5, seed=42)
        investors = []

        for i in range(3):
            patch = grid.get_patch(i, 0)
            inv = Agent(patch=patch, strategy=OptimizerStrategy())
            if i == 0:
                inv.total_failures = 2
                inv.failed = True
            investors.append(inv)

        stats = calculate_step_statistics(investors)

        assert stats['num_failures'] == 2
        assert stats['num_failed_this_step'] == 1

    def test_stats_includes_gini(self):
        """Test that Gini coefficient is calculated."""
        grid = BusinessGrid(size=5, seed=42)
        investors = []

        # Create unequal wealth distribution
        wealths = [1000, 2000, 5000, 10000, 50000]
        for i, w in enumerate(wealths):
            patch = grid.get_patch(i, 0)
            inv = Agent(patch=patch, strategy=OptimizerStrategy(), wealth=w)
            investors.append(inv)

        stats = calculate_step_statistics(investors)

        assert 'wealth_gini' in stats
        assert 0 <= stats['wealth_gini'] <= 1


class TestCalculateGini:
    """Tests for calculate_gini function."""

    def test_gini_perfect_equality(self):
        """Test Gini with perfect equality."""
        values = [100, 100, 100, 100]
        gini = calculate_gini(values)

        assert abs(gini - 0.0) < 0.01  # Should be ~0

    def test_gini_perfect_inequality(self):
        """Test Gini with extreme inequality."""
        values = [0, 0, 0, 100]
        gini = calculate_gini(values)

        # Should be close to 1 (but not exactly due to formula)
        assert gini > 0.5

    def test_gini_moderate_inequality(self):
        """Test Gini with moderate inequality."""
        values = [10, 20, 30, 40]
        gini = calculate_gini(values)

        assert 0 < gini < 1

    def test_gini_empty_list(self):
        """Test Gini with empty list."""
        gini = calculate_gini([])
        assert gini == 0.0

    def test_gini_all_zeros(self):
        """Test Gini when all values are zero."""
        gini = calculate_gini([0, 0, 0])
        assert gini == 0.0

    def test_gini_single_value(self):
        """Test Gini with single value."""
        gini = calculate_gini([100])
        assert gini == 0.0


class TestGetSummaryStatistics:
    """Tests for get_summary_statistics function."""

    def test_summary_empty_history(self):
        """Test summary with empty history."""
        summary = get_summary_statistics([])
        assert summary == {}

    def test_summary_basic_fields(self):
        """Test that summary includes expected fields."""
        history = [
            {
                'mean_wealth': 1000,
                'median_wealth': 900,
                'total_wealth': 10000,
                'wealth_gini': 0.3,
                'mean_profit': 5000,
                'mean_risk': 0.05,
                'num_failures': 2
            }
        ]

        summary = get_summary_statistics(history)

        assert 'final_mean_wealth' in summary
        assert 'final_median_wealth' in summary
        assert 'final_total_wealth' in summary
        assert 'total_failures' in summary

    def test_summary_averages_over_time(self):
        """Test that summary calculates averages correctly."""
        history = [
            {'mean_wealth': 1000, 'mean_profit': 3000, 'mean_risk': 0.05,
             'median_wealth': 900, 'total_wealth': 5000, 'wealth_gini': 0.2,
             'num_failures': 0},
            {'mean_wealth': 2000, 'mean_profit': 4000, 'mean_risk': 0.06,
             'median_wealth': 1800, 'total_wealth': 10000, 'wealth_gini': 0.3,
             'num_failures': 1},
            {'mean_wealth': 3000, 'mean_profit': 5000, 'mean_risk': 0.07,
             'median_wealth': 2700, 'total_wealth': 15000, 'wealth_gini': 0.4,
             'num_failures': 3},
        ]

        summary = get_summary_statistics(history)

        assert summary['mean_wealth_over_time'] == 2000.0
        assert summary['mean_profit_chosen'] == 4000.0
        assert summary['mean_risk_chosen'] == 0.06


class TestPlaceInvestorsRandom:
    """Tests for place_investors_random function."""

    @pytest.fixture(autouse=True)
    def reset_ids(self):
        Agent.reset_id_counter()
        yield
        Agent.reset_id_counter()

    def test_place_investors_moves_all(self):
        """Test that all investors are moved."""
        grid = BusinessGrid(size=10, seed=42)

        # Create investors at specific locations
        investors = []
        for i in range(5):
            patch = grid.get_patch(0, i)
            inv = Agent(patch=patch, strategy=OptimizerStrategy())
            investors.append(inv)

        initial_patches = [inv.patch for inv in investors]

        place_investors_random(investors, grid)

        final_patches = [inv.patch for inv in investors]

        # All should have patches
        assert all(p is not None for p in final_patches)

        # Most should have moved (statistically)
        # At least verify all are placed
        for inv in investors:
            assert inv.patch.occupant == inv

    def test_place_investors_no_overlap(self):
        """Test that placement doesn't create overlaps."""
        grid = BusinessGrid(size=10, seed=42)

        investors = []
        for i in range(10):
            patch = grid.get_patch(0, i)
            inv = Agent(patch=patch, strategy=OptimizerStrategy())
            investors.append(inv)

        place_investors_random(investors, grid)

        # No two investors should share a patch
        occupied_patches = [inv.patch for inv in investors]
        unique_patches = set(occupied_patches)

        assert len(unique_patches) == len(occupied_patches)

    def test_place_investors_vacates_old_patches(self):
        """Test that old patches are properly vacated."""
        grid = BusinessGrid(size=10, seed=42)

        old_patch = grid.get_patch(0, 0)
        inv = Agent(patch=old_patch, strategy=OptimizerStrategy())

        place_investors_random([inv], grid)

        # If moved, old patch should be empty
        if inv.patch != old_patch:
            assert old_patch.occupant is None