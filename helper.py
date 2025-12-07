"""
Business Investor Model - Helper Functions

Utility functions for simulation, analysis, and visualization.
"""

import numpy as np
import random
from typing import Optional, List, Tuple
from environment.environment import BusinessGrid, BusinessPatch
from agent.agent import Agent
from agent.strategies.optimizer import OptimizerStrategy
from agent.strategies.bayesian import BayesianStrategy
from config import (
    GRID_SIZE, INITIAL_INVESTORS, PROFIT_MIN, PROFIT_MAX,
    FAILURE_RISK_MIN, FAILURE_RISK_MAX, MAX_STEPS
)


def initialize_simulation(
    num_investors: int = INITIAL_INVESTORS,
    grid_size: int = GRID_SIZE,
    strategy_class=OptimizerStrategy,
    seed: Optional[int] = None
) -> Tuple[BusinessGrid, List[Agent]]:
    """
    Initialize a new simulation.

    Args:
        num_investors: Number of investor agents
        grid_size: Size of business grid
        strategy_class: Decision strategy class to use
        seed: Random seed for reproducibility

    Returns:
        Tuple of (BusinessGrid, list of Investors)
    """
    # Reset investor ID counter
    Agent.reset_id_counter()

    # Create business grid
    grid = BusinessGrid(size=grid_size, seed=seed)

    # Create investors
    investors = []
    strategy = strategy_class()

    for _ in range(num_investors):
        # Find empty patch
        patch = grid.get_random_empty_patch()

        if patch is None:
            # Grid full - stop creating investors
            print(f"Warning: Only created {len(investors)} investors (grid full)")
            break

        # Create investor at this patch
        investor = Agent(patch=patch, strategy=strategy)
        investors.append(investor)

    return grid, investors


def run_simulation_step(
    grid: BusinessGrid,
    investors: List[Agent]
) -> dict:
    """
    Execute one simulation step (1 year).

    Process:
    1. Investors reposition (in random order)
    2. Update wealth (earn profit, check failure)
    3. Record statistics

    Args:
        grid: BusinessGrid environment
        investors: List of Investor agents

    Returns:
        Dictionary of step statistics
    """
    # 1. Repositioning (random order)
    shuffled_investors = investors.copy()
    np.random.shuffle(shuffled_investors)

    for investor in shuffled_investors:
        investor.reposition(grid)

    # 2. Accounting (update wealth)
    for investor in investors:
        investor.update_wealth()

    # 3. Record statistics
    stats = calculate_step_statistics(investors)

    return stats


def run_full_simulation(
    num_investors: int = INITIAL_INVESTORS,
    max_steps: int = MAX_STEPS,
    seed: Optional[int] = None,
    strategy_class=OptimizerStrategy
) -> Tuple[BusinessGrid, List[Agent], List[dict]]:
    """
    Run complete simulation from start to finish.

    Args:
        num_investors: Number of investors
        max_steps: Number of years to simulate
        seed: Random seed
        strategy_class: Decision strategy to use

    Returns:
        Tuple of (grid, investors, history)
        where history is list of step statistics
    """
    # Initialize
    grid, investors = initialize_simulation(
        num_investors=num_investors,
        strategy_class=strategy_class,
        seed=seed
    )

    # Run simulation
    history = []

    for step in range(max_steps):
        stats = run_simulation_step(grid, investors)
        stats['step'] = step
        history.append(stats)

    return grid, investors, history


def calculate_step_statistics(investors: List[Agent]) -> dict:
    """
    Calculate summary statistics for current step.

    Args:
        investors: List of Investor agents

    Returns:
        Dictionary of statistics
    """
    if not investors:
        return {
            'mean_wealth': 0,
            'median_wealth': 0,
            'total_wealth': 0,
            'mean_profit': 0,
            'mean_risk': 0,
            'num_failures': 0,
            'num_failed_this_step': 0,
            'wealth_gini': 0
        }

    wealths = [inv.wealth for inv in investors]
    profits = [inv.patch.profit for inv in investors]
    risks = [inv.patch.failure_risk for inv in investors]

    return {
        'mean_wealth': np.mean(wealths),
        'median_wealth': np.median(wealths),
        'std_wealth': np.std(wealths),
        'min_wealth': np.min(wealths),
        'max_wealth': np.max(wealths),
        'total_wealth': np.sum(wealths),
        'mean_profit': np.mean(profits),
        'mean_risk': np.mean(risks),
        'num_failures': sum(inv.total_failures for inv in investors),
        'num_failed_this_step': sum(1 for inv in investors if inv.failed),
        'wealth_gini': calculate_gini(wealths)
    }


def calculate_gini(values: List[float]) -> float:
    """
    Calculate Gini coefficient for wealth inequality.

    Args:
        values: List of wealth values

    Returns:
        Gini coefficient (0 = perfect equality, 1 = perfect inequality)
    """
    if not values or sum(values) == 0:
        return 0.0

    # Sort values
    sorted_values = sorted(values)
    n = len(sorted_values)

    # Calculate Gini
    cumsum = np.cumsum(sorted_values)

    # Formula: G = (2 * sum(i * x_i)) / (n * sum(x_i)) - (n + 1) / n
    gini = (2 * np.sum((np.arange(n) + 1) * sorted_values)) / (n * np.sum(sorted_values)) - (n + 1) / n

    return gini


def get_summary_statistics(history: List[dict]) -> dict:
    """
    Calculate summary statistics over entire simulation.

    Args:
        history: List of step statistics

    Returns:
        Dictionary of summary statistics
    """
    if not history:
        return {}

    final_step = history[-1]

    mean_wealths = [step['mean_wealth'] for step in history]
    mean_profits = [step['mean_profit'] for step in history]
    mean_risks = [step['mean_risk'] for step in history]

    return {
        'final_mean_wealth': final_step['mean_wealth'],
        'final_median_wealth': final_step['median_wealth'],
        'final_total_wealth': final_step['total_wealth'],
        'final_wealth_gini': final_step['wealth_gini'],
        'mean_wealth_over_time': np.mean(mean_wealths),
        'mean_profit_chosen': np.mean(mean_profits),
        'mean_risk_chosen': np.mean(mean_risks),
        'total_failures': final_step['num_failures'],
        'steps': len(history)
    }


def place_investors_random(
    investors: List[Agent],
    grid: BusinessGrid
):
    """
    Place investors at random empty patches.

    Args:
        investors: List of Investor agents
        grid: BusinessGrid to place them on
    """
    for investor in investors:
        # Vacate current patch
        if investor.patch:
            investor.patch.occupant = None

        # Find new random empty patch
        patch = grid.get_random_empty_patch()

        if patch:
            investor.patch = patch
            patch.occupant = investor