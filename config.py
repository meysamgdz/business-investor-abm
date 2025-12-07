"""
Business Investor Model - Configuration

All model parameters and constants.
From Railsback & Grimm Chapter 10.
"""

# ============================================================================
# Grid Parameters
# ============================================================================

GRID_SIZE = 19  # 19x19 grid of business patches
WRAP = False  # No wrapping at edges

# ============================================================================
# Population Parameters
# ============================================================================

INITIAL_INVESTORS = 100  # Number of investor agents
INITIAL_WEALTH = 0.0  # Starting wealth for all investors

# ============================================================================
# Business Parameters (Patches)
# ============================================================================

# Profit range (annual net profit in dollars/year)
PROFIT_MIN = 1000.0
PROFIT_MAX = 10000.0

# Failure risk range (probability per year, 0-1)
FAILURE_RISK_MIN = 0.01  # 1%
FAILURE_RISK_MAX = 0.10  # 10%

# ============================================================================
# Decision Parameters
# ============================================================================

TIME_HORIZON = 5  # Years into future for utility calculation

# ============================================================================
# Temporal Parameters
# ============================================================================

MAX_STEPS = 50  # Simulation length in years

# ============================================================================
# Colors for Visualization
# ============================================================================

# Patch colors (based on profit level)
COLOR_LOW_PROFIT = '#fee5d9'      # Light red
COLOR_MED_PROFIT = '#fcae91'      # Medium red
COLOR_HIGH_PROFIT = '#fb6a4a'     # Dark red

# Investor colors (based on wealth)
COLOR_POOR = '#3498db'            # Blue
COLOR_WEALTHY = '#2ecc71'         # Green
COLOR_FAILED = '#e74c3c'          # Red

# Background
COLOR_EMPTY = '#f0f0f0'           # Light gray

# ============================================================================
# Display Settings
# ============================================================================

FIGURE_DPI = 100
FIGURE_SIZE_GRID = (8, 8)
FIGURE_SIZE_PLOT = (10, 5)

# ============================================================================
# Output Settings
# ============================================================================

OUTPUT_DIR = '/mnt/user-data/outputs/business_investor'
OUTPUT_FILE = 'investor_results.csv'

# ============================================================================
# Extension Parameters (for future use)
# ============================================================================

# Sensing
DEFAULT_SENSING_RADIUS = 1  # neighbors only (Moore neighborhood)

# Network
DEFAULT_NUM_LINKS = 0  # No links initially

# Satisficing
DEFAULT_SATISFICING_THRESHOLD = 0.05  # 5% annual wealth increase