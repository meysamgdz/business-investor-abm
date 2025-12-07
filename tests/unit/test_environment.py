"""
Unit tests for Business Investor Model - Environment Module

Tests for BusinessPatch and BusinessGrid classes.
"""

import pytest
import numpy as np
from environment.environment import BusinessPatch, BusinessGrid
from config import GRID_SIZE, PROFIT_MIN, PROFIT_MAX, FAILURE_RISK_MIN, FAILURE_RISK_MAX


class TestBusinessPatch:
    """Unit tests for BusinessPatch class."""

    def test_patch_initialization(self):
        """Test that patches are created with correct attributes."""
        patch = BusinessPatch(x=5, y=10, profit=5000.0, failure_risk=0.05)

        assert patch.x == 5
        assert patch.y == 10
        assert patch.profit == 5000.0
        assert patch.failure_risk == 0.05
        assert patch.occupant is None

    def test_is_occupied_empty(self):
        """Test is_occupied returns False for empty patch."""
        patch = BusinessPatch(x=0, y=0, profit=1000.0, failure_risk=0.01)
        assert not patch.is_occupied()

    def test_is_occupied_with_occupant(self):
        """Test is_occupied returns True when patch has occupant."""
        patch = BusinessPatch(x=0, y=0, profit=1000.0, failure_risk=0.01)
        patch.occupant = "MockInvestor"  # Simple mock
        assert patch.is_occupied()

    def test_get_neighbors_center_patch(self):
        """Test getting neighbors for a center patch (8 neighbors)."""
        grid = BusinessGrid(size=5, seed=42)
        center_patch = grid.get_patch(2, 2)
        neighbors = center_patch.get_neighbors(grid)

        assert len(neighbors) == 8  # Moore neighborhood

        # Verify neighbor coordinates
        expected_coords = [
            (1, 1), (1, 2), (1, 3),
            (2, 1),         (2, 3),
            (3, 1), (3, 2), (3, 3)
        ]
        actual_coords = [(n.x, n.y) for n in neighbors]
        assert set(actual_coords) == set(expected_coords)

    def test_get_neighbors_corner_patch(self):
        """Test getting neighbors for corner patch (3 neighbors)."""
        grid = BusinessGrid(size=5, seed=42)
        corner_patch = grid.get_patch(0, 0)
        neighbors = corner_patch.get_neighbors(grid)

        assert len(neighbors) == 3  # Corner has 3 neighbors

        expected_coords = [(0, 1), (1, 0), (1, 1)]
        actual_coords = [(n.x, n.y) for n in neighbors]
        assert set(actual_coords) == set(expected_coords)

    def test_get_neighbors_edge_patch(self):
        """Test getting neighbors for edge patch (5 neighbors)."""
        grid = BusinessGrid(size=5, seed=42)
        edge_patch = grid.get_patch(0, 2)  # Left edge, middle
        neighbors = edge_patch.get_neighbors(grid)

        assert len(neighbors) == 5  # Edge has 5 neighbors

    def test_patch_repr(self):
        """Test string representation of patch."""
        patch = BusinessPatch(x=3, y=4, profit=7500.5, failure_risk=0.075)
        repr_str = repr(patch)

        assert "BusinessPatch" in repr_str
        assert "3" in repr_str
        assert "4" in repr_str


class TestBusinessGrid:
    """Unit tests for BusinessGrid class."""

    def test_grid_initialization_default(self):
        """Test grid initialization with default parameters."""
        grid = BusinessGrid(seed=42)

        assert grid.size == GRID_SIZE
        assert grid.patches.shape == (GRID_SIZE, GRID_SIZE)
        assert grid.profit_min == PROFIT_MIN
        assert grid.profit_max == PROFIT_MAX

    def test_grid_initialization_custom_size(self):
        """Test grid initialization with custom size."""
        grid = BusinessGrid(size=10, seed=42)

        assert grid.size == 10
        assert grid.patches.shape == (10, 10)

    def test_all_patches_created(self):
        """Test that all grid positions have patch objects."""
        grid = BusinessGrid(size=5, seed=42)

        for x in range(5):
            for y in range(5):
                patch = grid.patches[x, y]
                assert isinstance(patch, BusinessPatch)
                assert patch.x == x
                assert patch.y == y

    def test_profit_range(self):
        """Test that all profits are within specified range."""
        grid = BusinessGrid(size=10, seed=42)
        patches = grid.get_all_patches()

        for patch in patches:
            assert PROFIT_MIN <= patch.profit <= PROFIT_MAX

    def test_risk_range(self):
        """Test that all failure risks are within specified range."""
        grid = BusinessGrid(size=10, seed=42)
        patches = grid.get_all_patches()

        for patch in patches:
            assert FAILURE_RISK_MIN <= patch.failure_risk <= FAILURE_RISK_MAX

    def test_custom_profit_range(self):
        """Test custom profit range."""
        custom_min, custom_max = 500.0, 2000.0
        grid = BusinessGrid(
            size=5,
            profit_min=custom_min,
            profit_max=custom_max,
            seed=42
        )
        patches = grid.get_all_patches()

        for patch in patches:
            assert custom_min <= patch.profit <= custom_max

    def test_custom_risk_range(self):
        """Test custom risk range."""
        custom_min, custom_max = 0.05, 0.15
        grid = BusinessGrid(
            size=5,
            risk_min=custom_min,
            risk_max=custom_max,
            seed=42
        )
        patches = grid.get_all_patches()

        for patch in patches:
            assert custom_min <= patch.failure_risk <= custom_max

    def test_reproducibility_with_seed(self):
        """Test that same seed produces identical grids."""
        grid1 = BusinessGrid(size=5, seed=123)
        grid2 = BusinessGrid(size=5, seed=123)

        for x in range(5):
            for y in range(5):
                patch1 = grid1.get_patch(x, y)
                patch2 = grid2.get_patch(x, y)

                assert patch1.profit == patch2.profit
                assert patch1.failure_risk == patch2.failure_risk

    def test_different_seeds_produce_different_grids(self):
        """Test that different seeds produce different grids."""
        grid1 = BusinessGrid(size=5, seed=123)
        grid2 = BusinessGrid(size=5, seed=456)

        # At least one patch should differ
        differences = 0
        for x in range(5):
            for y in range(5):
                patch1 = grid1.get_patch(x, y)
                patch2 = grid2.get_patch(x, y)

                if patch1.profit != patch2.profit:
                    differences += 1

        assert differences > 0

    def test_get_patch(self):
        """Test getting patch at specific coordinates."""
        grid = BusinessGrid(size=5, seed=42)
        patch = grid.get_patch(2, 3)

        assert patch.x == 2
        assert patch.y == 3

    def test_get_random_empty_patch_all_empty(self):
        """Test getting random empty patch when all are empty."""
        grid = BusinessGrid(size=5, seed=42)
        patch = grid.get_random_empty_patch()

        assert patch is not None
        assert isinstance(patch, BusinessPatch)
        assert not patch.is_occupied()

    def test_get_random_empty_patch_all_occupied(self):
        """Test getting random empty patch when all are occupied."""
        grid = BusinessGrid(size=3, seed=42)

        # Occupy all patches
        for x in range(3):
            for y in range(3):
                grid.patches[x, y].occupant = f"Investor_{x}_{y}"

        patch = grid.get_random_empty_patch()
        assert patch is None

    def test_get_random_empty_patch_partially_occupied(self):
        """Test getting random empty patch with some occupied."""
        grid = BusinessGrid(size=5, seed=42)

        # Occupy some patches
        grid.get_patch(0, 0).occupant = "Investor_1"
        grid.get_patch(2, 2).occupant = "Investor_2"

        # Should still find empty patches
        empty_patch = grid.get_random_empty_patch()
        assert empty_patch is not None
        assert not empty_patch.is_occupied()

    def test_get_all_patches(self):
        """Test getting all patches as flat list."""
        grid = BusinessGrid(size=5, seed=42)
        all_patches = grid.get_all_patches()

        assert len(all_patches) == 25
        assert all(isinstance(p, BusinessPatch) for p in all_patches)

    def test_get_patch_stats_empty_grid(self):
        """Test patch statistics for empty grid."""
        grid = BusinessGrid(size=5, seed=42)
        stats = grid.get_patch_stats()

        assert 'mean_profit' in stats
        assert 'mean_risk' in stats
        assert stats['num_occupied'] == 0
        assert stats['num_empty'] == 25

    def test_get_patch_stats_occupied_grid(self):
        """Test patch statistics with some occupied patches."""
        grid = BusinessGrid(size=5, seed=42)

        # Occupy some patches
        grid.get_patch(0, 0).occupant = "Investor_1"
        grid.get_patch(1, 1).occupant = "Investor_2"

        stats = grid.get_patch_stats()

        assert stats['num_occupied'] == 2
        assert stats['num_empty'] == 23

    def test_reset_occupancy(self):
        """Test resetting all occupants."""
        grid = BusinessGrid(size=5, seed=42)

        # Occupy several patches
        for i in range(5):
            grid.get_patch(i, i).occupant = f"Investor_{i}"

        # Verify occupied
        assert grid.get_patch_stats()['num_occupied'] == 5

        # Reset
        grid.reset_occupancy()

        # Verify all empty
        assert grid.get_patch_stats()['num_occupied'] == 0
        for x in range(5):
            for y in range(5):
                assert grid.get_patch(x, y).occupant is None

    def test_grid_repr(self):
        """Test string representation of grid."""
        grid = BusinessGrid(size=5, seed=42)
        repr_str = repr(grid)

        assert "BusinessGrid" in repr_str
        assert "5x5" in repr_str
        assert "0 occupied" in repr_str