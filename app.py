"""
Business Investor Model - Streamlit Application

Interactive visualization of business investment decisions with
profit/risk trade-offs.

Based on Railsback & Grimm Chapter 10.
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from environment.environment import BusinessGrid
from agent.agent import Agent
from agent.strategies.optimizer import OptimizerStrategy
from agent.strategies.bayesian import BayesianStrategy
from helper import (
    initialize_simulation, run_simulation_step,
    calculate_step_statistics, get_summary_statistics
)
from config import *

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    layout="wide",
    page_title="Business Investor ABM",
    page_icon="💼"
)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if 'initialized' not in st.session_state:
    st.session_state.initialized = False
    st.session_state.running = False
    st.session_state.step = 0
    st.session_state.history = []
    st.session_state.grid = None
    st.session_state.investors = []

# ============================================================================
# TITLE
# ============================================================================

st.title("💼 Business Investor Model")
st.markdown("Agent-Based Model of Investment Decisions with Profit/Risk Trade-offs")

# ============================================================================
# SIDEBAR CONTROLS
# ============================================================================

with st.sidebar:
    st.header("⚙️ Model Parameters")

    st.subheader("Population")
    num_investors = st.slider(
        "Number of Investors",
        10, 200, INITIAL_INVESTORS, 10,
        help="Number of investor agents"
    )

    st.subheader("Business Landscape")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Profit Range ($)**")
        profit_min = st.number_input(
            "Min Profit",
            100, 5000, int(PROFIT_MIN), 100
        )
        profit_max = st.number_input(
            "Max Profit",
            5000, 20000, int(PROFIT_MAX), 500
        )

    with col2:
        st.markdown("**Failure Risk (%)**")
        risk_min = st.slider(
            "Min Risk",
            0.0, 5.0, FAILURE_RISK_MIN * 100, 0.5
        ) / 100
        risk_max = st.slider(
            "Max Risk",
            5.0, 20.0, FAILURE_RISK_MAX * 100, 0.5
        ) / 100

    st.subheader("Decision Parameters")
    time_horizon = st.slider(
        "Time Horizon (years)",
        1, 10, TIME_HORIZON, 1,
        help="Years into future for utility calculation"
    )
    strategy_type = st.selectbox(
        "Strategy",
        ["Utility Optimizer", "Bayesian Learning"],
        help="How investors make decisions"
    )

    # Control buttons
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🎬 Start", use_container_width=True):
            if not st.session_state.initialized:
                # Initialize simulation
                strategy = OptimizerStrategy(time_horizon=time_horizon)

                # Create grid with custom parameters
                st.session_state.grid = BusinessGrid(
                    size=GRID_SIZE,
                    profit_min=profit_min,
                    profit_max=profit_max,
                    risk_min=risk_min,
                    risk_max=risk_max
                )

                # Create investors
                st.session_state.investors = []
                for _ in range(num_investors):
                    patch = st.session_state.grid.get_random_empty_patch()
                    if patch:
                        investor = Agent(patch=patch, strategy=strategy)
                        st.session_state.investors.append(investor)

                st.session_state.history = []
                st.session_state.step = 0
                st.session_state.initialized = True

            st.session_state.running = True
            st.rerun()

    with col2:
        if st.button("⏸️ Pause", use_container_width=True):
            st.session_state.running = False
            st.rerun()

    with col3:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.initialized = False
            st.session_state.running = False
            st.session_state.step = 0
            st.session_state.history = []
            Agent.reset_id_counter()
            st.rerun()

    steps_per_update = st.slider("Steps per Update", 1, 10, 1, 1)

# ============================================================================
# TABS
# ============================================================================

tab1, tab2, tab3, tab4 = st.tabs(["🎮 Simulation", "📊 Analysis", "🔬 Sensitivity", "🎯 Calibration"])

# ============================================================================
# TAB 1: SIMULATION
# ============================================================================

with tab1:
    if not st.session_state.initialized:
        st.info("👈 Configure parameters and click **Start** to begin simulation")
    else:
        # Display metrics
        if st.session_state.history:
            current_stats = st.session_state.history[-1]
        else:
            current_stats = calculate_step_statistics(st.session_state.investors)

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Year", st.session_state.step)

        with col2:
            st.metric("Mean Wealth", f"${current_stats['mean_wealth']:,.0f}")

        with col3:
            st.metric("Mean Profit", f"${current_stats['mean_profit']:,.0f}")

        with col4:
            st.metric("Failures", current_stats['num_failures'])

        # Visualizations
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("💼 Business Landscape")

            # Plot grid colored by profit
            fig, ax = plt.subplots(figsize=FIGURE_SIZE_GRID, dpi=FIGURE_DPI)

            # Create profit grid for coloring
            profit_grid = np.zeros((GRID_SIZE, GRID_SIZE))
            for x in range(GRID_SIZE):
                for y in range(GRID_SIZE):
                    patch = st.session_state.grid.patches[x, y]
                    profit_grid[x, y] = patch.profit

            # Plot with colormap
            norm = Normalize(vmin=profit_min, vmax=profit_max)
            im = ax.imshow(
                profit_grid.T,
                origin='lower',
                cmap='Reds',
                norm=norm,
                interpolation='nearest'
            )

            # Add investors as markers
            for investor in st.session_state.investors:
                color = COLOR_POOR if investor.wealth < 50000 else COLOR_WEALTHY
                if investor.failed:
                    color = COLOR_FAILED

                ax.plot(
                    investor.patch.x,
                    investor.patch.y,
                    'o',
                    color=color,
                    markersize=8,
                    markeredgecolor='white',
                    markeredgewidth=1
                )

            plt.colorbar(im, ax=ax, label='Annual Profit ($)')
            ax.set_xlabel("X Position")
            ax.set_ylabel("Y Position")
            ax.set_title("Business Landscape (darker = higher profit)")
            ax.grid(False)

            st.pyplot(fig)
            plt.close()

        with col2:
            st.subheader("📈 Wealth Over Time")

            if len(st.session_state.history) > 1:
                fig, axes = plt.subplots(2, 1, figsize=(8, 8), dpi=FIGURE_DPI)

                steps = [h['step'] for h in st.session_state.history]
                mean_wealth = [h['mean_wealth'] for h in st.session_state.history]
                mean_profit = [h['mean_profit'] for h in st.session_state.history]
                mean_risk = [h['mean_risk'] for h in st.session_state.history]

                # Wealth over time
                axes[0].plot(steps, mean_wealth, linewidth=2, color=COLOR_WEALTHY)
                axes[0].set_xlabel("Year")
                axes[0].set_ylabel("Mean Wealth ($)")
                axes[0].set_title("Mean Investor Wealth Over Time")
                axes[0].grid(alpha=0.3)

                # Profit and risk over time
                ax2 = axes[1]
                ax2_risk = ax2.twinx()

                ax2.plot(steps, mean_profit, linewidth=2, color='#3498db', label='Mean Profit')
                ax2_risk.plot(steps, mean_risk, linewidth=2, color='#e74c3c', label='Mean Risk')

                ax2.set_xlabel("Year")
                ax2.set_ylabel("Mean Annual Profit ($)", color='#3498db')
                ax2_risk.set_ylabel("Mean Failure Risk", color='#e74c3c')
                ax2.set_title("Profit and Risk Chosen by Investors")
                ax2.grid(alpha=0.3)

                ax2.tick_params(axis='y', labelcolor='#3498db')
                ax2_risk.tick_params(axis='y', labelcolor='#e74c3c')

                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            else:
                st.info("Run simulation to see time series")

        # Information panel
        with st.expander("ℹ️ About This Model"):
            st.markdown("""
            ### Business Investor Model (Chapter 10)
            
            **Purpose:** Explore how investors make trade-offs between profit and risk.
            
            **Agents (Investors):**
            - Choose between business opportunities (patches)
            - Each year: evaluate neighbors, move to best opportunity
            - Utility function: U = (W + T×P) × (1 - F)^T
              - W = current wealth
              - P = annual profit
              - F = failure probability
              - T = time horizon
            
            **Environment (Businesses):**
            - Grid of 19×19 business alternatives
            - Each has random profit and failure risk
            - **Not spatial** - position only determines neighbors
            
            **Dynamics:**
            1. Investors evaluate neighbors + current patch
            2. Move to patch with highest utility
            3. Earn profit from current business
            4. Random chance of business failure (lose all wealth)
            
            **Key Insight:** Investors must balance high profit vs low risk!
            """)

# Auto-run logic
if st.session_state.running and st.session_state.initialized:
    for _ in range(steps_per_update):
        if st.session_state.step < MAX_STEPS:
            stats = run_simulation_step(
                st.session_state.grid,
                st.session_state.investors
            )
            stats['step'] = st.session_state.step
            st.session_state.history.append(stats)
            st.session_state.step += 1
        else:
            st.session_state.running = False
            break
    st.rerun()

# ============================================================================
# TAB 2: ANALYSIS
# ============================================================================

with tab2:
    st.header("📊 Investment Analysis")

    if not st.session_state.initialized or len(st.session_state.history) < 2:
        st.info("⚠️ Run simulation first to see analysis")
    else:
        summary = get_summary_statistics(st.session_state.history)

        st.subheader("📈 Summary Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Final Mean Wealth", f"${summary['final_mean_wealth']:,.0f}")
            st.metric("Wealth Inequality (Gini)", f"{summary['final_wealth_gini']:.3f}")

        with col2:
            st.metric("Mean Profit Chosen", f"${summary['mean_profit_chosen']:,.0f}")
            st.metric("Mean Risk Chosen", f"{summary['mean_risk_chosen']:.3f}")

        with col3:
            st.metric("Total Failures", summary['total_failures'])
            st.metric("Simulation Length", f"{summary['steps']} years")

        with col4:
            # Calculate R0-like measure: expected profit/risk ratio
            if summary['mean_risk_chosen'] > 0:
                profit_risk_ratio = summary['mean_profit_chosen'] / (summary['mean_risk_chosen'] * 10000)
                st.metric("Profit/Risk Ratio", f"{profit_risk_ratio:.2f}")

            st.metric("Final Total Wealth", f"${summary['final_total_wealth']:,.0f}")

        # Wealth distribution
        st.subheader("💰 Wealth Distribution")

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Histogram
        wealths = [inv.wealth for inv in st.session_state.investors]
        axes[0].hist(wealths, bins=15, edgecolor='black', alpha=0.7, color=COLOR_WEALTHY)
        axes[0].axvline(np.mean(wealths), color='red', linestyle='--', linewidth=2, label='Mean')
        axes[0].axvline(np.median(wealths), color='blue', linestyle='--', linewidth=2, label='Median')
        axes[0].set_xlabel("Wealth ($)")
        axes[0].set_ylabel("Number of Investors")
        axes[0].set_title("Wealth Distribution")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Gini development over time
        if len(st.session_state.history) > 1:
            steps = [h['step'] for h in st.session_state.history]
            gini_values = [h['wealth_gini'] for h in st.session_state.history]

            axes[1].plot(steps, gini_values, linewidth=2, color='#e74c3c', marker='o', markersize=4)
            axes[1].set_xlabel("Year")
            axes[1].set_ylabel("Gini Coefficient")
            axes[1].set_title("Wealth Inequality Over Time")
            axes[1].set_ylim(0, 1)
            axes[1].axhline(y=0, color='green', linestyle='--', alpha=0.5, label='Perfect Equality')
            axes[1].axhline(y=1, color='red', linestyle='--', alpha=0.5, label='Perfect Inequality')
            axes[1].legend()
            axes[1].grid(alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, 'Run simulation\nto see Gini over time',
                         ha='center', va='center', transform=axes[1].transAxes)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ============================================================================
# TAB 3: SENSITIVITY ANALYSIS
# ============================================================================

with tab3:
    st.header("Sensitivity Analysis")

    col1, col2 = st.columns([1, 2])

    with col1:
        c1, c2 = st.columns(2)
        analysis_type = c1.selectbox(
            "Select Analysis",
            ["Profit Range", "Risk Range", "Time Horizon"],
            help="Choose which parameter to vary"
        )
        compare_strategies = c2.checkbox(
            "Compare Optimizer vs Bayesian",
            value=False,
            help="Run both strategies and plot comparison"
        )

        st.subheader("⚙️ Settings")
        c1, c2 = st.columns(2)

        num_replicates = c1.slider("Replicates per scenario", 1, 20, 5)
        num_inv_sens = c2.slider("Investors", 50, 150, 100, 10)

        if analysis_type == "Profit Range":
            param_min = c1.slider("Min Profit Multiplier", 0.3, 1.0, 0.5, 0.1)
            param_max = c2.slider("Max Profit Multiplier", 1.0, 2.0, 1.0, 0.1)
            param_steps = c1.slider("Steps", 3, 10, 6)
            max_steps_sens = c2.slider("Years", 10, 50, 25, 5)
            param_name = "Profit Multiplier"
            param_values = np.linspace(param_min, param_max, param_steps)

        elif analysis_type == "Risk Range":
            param_min = c1.slider("Min Risk Multiplier", 0.5, 1.0, 1.0, 0.1)
            param_max = c2.slider("Max Risk Multiplier", 1.0, 3.0, 2.0, 0.1)
            param_steps = c1.slider("Steps", 3, 10, 6)
            max_steps_sens = c2.slider("Years", 10, 50, 25, 5)
            param_name = "Risk Multiplier"
            param_values = np.linspace(param_min, param_max, param_steps)

        else:  # Time Horizon
            param_min = c1.slider("Min Time Horizon", 1, 5, 1)
            param_max = c2.slider("Max Time Horizon", 5, 25, 10)
            param_steps = c1.slider("Steps", 3, 10, 5)
            max_steps_sens = c2.slider("Years", 10, 50, 25, 5)
            param_name = "Time Horizon"
            param_values = np.linspace(param_min, param_max, param_steps, dtype=int)
        run_analysis = st.button("▶️ Run Analysis", use_container_width=True)

    with col2:
        if run_analysis:
            st.subheader("📈 Results")

            progress_bar = st.progress(0)
            status_text = st.empty()

            results_optimizer = []
            results_bayesian = []

            strategies_to_run = ["Optimizer", "Bayesian"] if compare_strategies else ["Optimizer"]
            total_runs = len(param_values) * num_replicates * len(strategies_to_run)
            current_run = 0

            for param_val in param_values:
                for strategy_name in strategies_to_run:
                    replicate_results = []

                    for rep in range(num_replicates):
                        status_text.text(
                            f"Running {strategy_name} - {param_name}={param_val:.2f}, replicate {rep + 1}/{num_replicates}")

                        # Create strategy
                        if strategy_name == "Bayesian":
                            if analysis_type == "Time Horizon":
                                strategy = BayesianStrategy(time_horizon=int(param_val))
                            else:
                                strategy = BayesianStrategy(time_horizon=TIME_HORIZON)
                        else:
                            if analysis_type == "Time Horizon":
                                strategy = OptimizerStrategy(time_horizon=int(param_val))
                            else:
                                strategy = OptimizerStrategy(time_horizon=TIME_HORIZON)

                        # Adjust parameters based on analysis type
                        if analysis_type == "Profit Range":
                            grid_temp = BusinessGrid(
                                size=GRID_SIZE,
                                profit_min=PROFIT_MIN * param_val,
                                profit_max=PROFIT_MAX * param_val,
                                risk_min=FAILURE_RISK_MIN,
                                risk_max=FAILURE_RISK_MAX
                            )

                        elif analysis_type == "Risk Range":
                            grid_temp = BusinessGrid(
                                size=GRID_SIZE,
                                profit_min=PROFIT_MIN,
                                profit_max=PROFIT_MAX,
                                risk_min=FAILURE_RISK_MIN * param_val,
                                risk_max=FAILURE_RISK_MAX * param_val
                            )

                        else:  # Time Horizon
                            grid_temp = BusinessGrid(size=GRID_SIZE)

                        # Create investors
                        Agent.reset_id_counter()
                        investors_temp = []
                        for _ in range(num_inv_sens):
                            patch = grid_temp.get_random_empty_patch()
                            if patch:
                                inv = Agent(patch=patch, strategy=strategy)
                                investors_temp.append(inv)

                        # Run simulation
                        history_temp = []
                        for step in range(max_steps_sens):
                            stats = run_simulation_step(grid_temp, investors_temp)
                            stats['step'] = step
                            history_temp.append(stats)

                        summary = get_summary_statistics(history_temp)
                        replicate_results.append({
                            'final_wealth': summary['final_mean_wealth'],
                            'mean_profit': summary['mean_profit_chosen'],
                            'mean_risk': summary['mean_risk_chosen'],
                            'failures': summary['total_failures']
                        })

                        current_run += 1
                        progress_bar.progress(current_run / total_runs)

                    # Aggregate replicates for this strategy
                    result_dict = {
                        'param': param_val,
                        'mean_wealth': np.mean([r['final_wealth'] for r in replicate_results]),
                        'std_wealth': np.std([r['final_wealth'] for r in replicate_results]),
                        'mean_profit': np.mean([r['mean_profit'] for r in replicate_results]),
                        'mean_risk': np.mean([r['mean_risk'] for r in replicate_results]),
                        'total_failures': np.mean([r['failures'] for r in replicate_results])
                    }

                    if strategy_name == "Bayesian":
                        results_bayesian.append(result_dict)
                    else:
                        results_optimizer.append(result_dict)

            status_text.text("✅ Analysis complete!")
            progress_bar.empty()

            # Plot results (Figure 11.1 or 11.2 style)
            fig, axes = plt.subplots(2, 1, figsize=(10, 6), dpi=100)

            # Extract optimizer data
            params_opt = [r['param'] for r in results_optimizer]
            mean_wealth_opt = [r['mean_wealth'] for r in results_optimizer]
            std_wealth_opt = [r['std_wealth'] for r in results_optimizer]
            mean_profit_opt = [r['mean_profit'] for r in results_optimizer]
            mean_risk_opt = [r['mean_risk'] for r in results_optimizer]
            total_failures_opt = [r['total_failures'] for r in results_optimizer]

            # Top panel: Mean final wealth + Mean profit (twin)
            ax1 = axes[0]
            ax1_profit = ax1.twinx()

            # Optimizer - solid lines
            ax1.errorbar(params_opt, mean_wealth_opt, yerr=std_wealth_opt,
                         marker='o', capsize=5, linewidth=2, markersize=8, color='#2ecc71',
                         label='Wealth (Optimizer)')
            ax1_profit.plot(params_opt, mean_profit_opt, 's-', linewidth=2, color='#3498db',
                            markersize=8, label='Profit (Optimizer)')

            # Bayesian - dashed lines (if comparing)
            if compare_strategies:
                params_bay = [r['param'] for r in results_bayesian]
                mean_wealth_bay = [r['mean_wealth'] for r in results_bayesian]
                std_wealth_bay = [r['std_wealth'] for r in results_bayesian]
                mean_profit_bay = [r['mean_profit'] for r in results_bayesian]

                ax1.errorbar(params_bay, mean_wealth_bay, yerr=std_wealth_bay,
                             marker='o', capsize=5, linewidth=2, markersize=8, color='#27ae60',
                             linestyle='--', label='Wealth (Bayesian)')
                ax1_profit.plot(params_bay, mean_profit_bay, 's--', linewidth=2, color='#2980b9',
                                markersize=8, label='Profit (Bayesian)')

                # Add legend
                lines1, labels1 = ax1.get_legend_handles_labels()
                lines2, labels2 = ax1_profit.get_legend_handles_labels()
                ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=9)

            ax1.set_xlabel(param_name)
            ax1.set_ylabel("Mean Final Wealth ($)", color='#2ecc71')
            ax1_profit.set_ylabel("Mean Annual Profit ($)", color='#3498db')
            ax1.set_title(f"Wealth and Profit vs {param_name}")
            ax1.grid(alpha=0.3)
            ax1.tick_params(axis='y', labelcolor='#2ecc71')
            ax1_profit.tick_params(axis='y', labelcolor='#3498db')

            # Bottom panel: Mean risk + Total failures (twin)
            ax2 = axes[1]
            ax2_failures = ax2.twinx()

            # Optimizer - solid lines
            ax2.plot(params_opt, mean_risk_opt, 'o-', linewidth=2, color='#e74c3c',
                     markersize=8, label='Risk (Optimizer)')
            ax2_failures.plot(params_opt, total_failures_opt, 's-', linewidth=2, color='#9b59b6',
                              markersize=8, label='Failures (Optimizer)')

            # Bayesian - dashed lines (if comparing)
            if compare_strategies:
                mean_risk_bay = [r['mean_risk'] for r in results_bayesian]
                total_failures_bay = [r['total_failures'] for r in results_bayesian]

                ax2.plot(params_bay, mean_risk_bay, 'o--', linewidth=2, color='#c0392b',
                         markersize=8, label='Risk (Bayesian)')
                ax2_failures.plot(params_bay, total_failures_bay, 's--', linewidth=2, color='#8e44ad',
                                  markersize=8, label='Failures (Bayesian)')

                # Add legend
                lines1, labels1 = ax2.get_legend_handles_labels()
                lines2, labels2 = ax2_failures.get_legend_handles_labels()
                ax2.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=9)

            ax2.set_xlabel(param_name)
            ax2.set_ylabel("Mean Failure Risk", color='#e74c3c')
            ax2_failures.set_ylabel("Total Business Failures", color='#9b59b6')
            ax2.set_title(f"Risk and Failures vs {param_name}")
            ax2.grid(alpha=0.3)
            ax2.tick_params(axis='y', labelcolor='#e74c3c')
            ax2_failures.tick_params(axis='y', labelcolor='#9b59b6')

            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            # Summary table
            st.subheader("📊 Summary Table")

            if compare_strategies:
                # Show both strategies side by side
                col_opt, col_bay = st.columns(2)

                with col_opt:
                    st.markdown("**Optimizer Strategy**")
                    df_opt = pd.DataFrame(results_optimizer)
                    df_opt.columns = [param_name, 'Mean Wealth ($)', 'Std Wealth ($)',
                                      'Mean Profit ($)', 'Mean Risk', 'Total Failures']
                    st.dataframe(df_opt.style.format({
                        'Mean Wealth ($)': '{:.0f}',
                        'Std Wealth ($)': '{:.0f}',
                        'Mean Profit ($)': '{:.0f}',
                        'Mean Risk': '{:.3f}',
                        'Total Failures': '{:.0f}'
                    }), use_container_width=True)

                with col_bay:
                    st.markdown("**Bayesian Strategy**")
                    df_bay = pd.DataFrame(results_bayesian)
                    df_bay.columns = [param_name, 'Mean Wealth ($)', 'Std Wealth ($)',
                                      'Mean Profit ($)', 'Mean Risk', 'Total Failures']
                    st.dataframe(df_bay.style.format({
                        'Mean Wealth ($)': '{:.0f}',
                        'Std Wealth ($)': '{:.0f}',
                        'Mean Profit ($)': '{:.0f}',
                        'Mean Risk': '{:.3f}',
                        'Total Failures': '{:.0f}'
                    }), use_container_width=True)
            else:
                # Show only optimizer
                df_results = pd.DataFrame(results_optimizer)
                df_results.columns = [param_name, 'Mean Wealth ($)', 'Std Wealth ($)',
                                      'Mean Profit ($)', 'Mean Risk', 'Total Failures']
                st.dataframe(df_results.style.format({
                    'Mean Wealth ($)': '{:.0f}',
                    'Std Wealth ($)': '{:.0f}',
                    'Mean Profit ($)': '{:.0f}',
                    'Mean Risk': '{:.3f}',
                    'Total Failures': '{:.0f}'
                }), use_container_width=True)

        else:
            st.info("👈 Configure settings and click **Run Analysis**")

# ============================================================================
# TAB 4: CALIBRATION (Placeholder)
# ============================================================================

with tab4:
    st.header("🎯 Model Calibration")
    st.info("🚧 Calibration features coming soon! Will follow ABC framework from SIR model.")

    st.markdown("""
    ### Planned Features:
    - Generate synthetic investor data
    - ABC parameter estimation
    - Posterior visualization
    - Model validation
    
    **Calibratable Parameters:**
    - Time horizon (T)
    - Decision thresholds
    - Risk aversion levels
    """)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("Built with Streamlit | Business Investor ABM from Railsback & Grimm")