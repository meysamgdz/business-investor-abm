# 💼 Business Investor Agent-Based Model

Interactive simulation of investment decisions with profit/risk trade-offs.

Based on **Railsback & Grimm (2012) Chapter 10: Sensing**

---

## 📖 Model Description

### **Purpose**
Explore how investors make trade-offs between profit and risk when choosing business opportunities.

### **Agents: Investors**
- **State**: Wealth (W), current business location
- **Decision**: Each year, evaluate neighbors and move to best opportunity
- **Utility Function**: `U = (W + T×P) × (1 - F)^T`
  - W = current wealth
  - P = annual profit of business
  - F = annual failure probability
  - T = time horizon (default 5 years)

### **Environment: Business Opportunities**
- **19×19 grid** of business alternatives
- Each patch has:
  - Annual profit P ~ Uniform(1000, 10000)
  - Failure risk F ~ Uniform(0.01, 0.10)
- **Not spatial** - position only determines neighbors

### **Dynamics**
Each year:
1. **Repositioning**: Investors evaluate 8 neighbors + current patch, move to highest utility
2. **Accounting**: Earn profit, stochastic business failure (if fail: W = 0)
3. **Output**: Record wealth, profit, risk, failures

---

## 🏗️ Project Structure
```
business_investor/
├── agent/
│   ├── agent.py                # Investor agent class
│   └── strategies/
│       ├── base.py             # Abstract strategy
│       ├── bayesian.py         # Bayesian learning strategy
│       └── optimizer.py        # Utility optimization 
├── environment/
│   └── environment.py          # Business patch grid
├── tests/
│   ├── unit/ 
│   │   ├── test_agent.py       
│   │   ├── test_environment.py
│   │   ├── test_strategies.py
│   │   └── test_helper.py        
│   ├── integration/            
│   │   └── test_integration.py
│   ├── pytest.ini              # Test configuration
│   ├── requirements-test.txt   # Test dependencies
│   └── TEST_README.md          # Testing guide
├── config.py                   # All parameters
├── helper.py                   # Simulation utilities
├── app.py                      # Streamlit interface
└── README.md
```

---

## 🚀 Usage

### **Run Streamlit App:**
```bash
cd business_investor
streamlit run app.py
```

### **Python API:**
```python
from helper import run_full_simulation
from agent.strategies.optimizer import OptimizerStrategy

# Run simulation
grid, investors, history = run_full_simulation(
    num_investors=100,
    max_steps=25,
    seed=42,
    strategy_class=OptimizerStrategy
)

# Analyze results
from helper import get_summary_statistics
summary = get_summary_statistics(history)
print(f"Final mean wealth: ${summary['final_mean_wealth']:,.0f}")
```

### **Run Tests:**
```bash
# Install test dependencies
pip install -r tests/requirements-test.txt

# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# See tests/TEST_README.md for detailed testing guide
```

---

## 📊 Tabs

### **Tab 1: Simulation** 🎮
- Interactive business landscape visualization
- Real-time wealth tracking
- Profit/risk trade-off plots
- Control: Start/Pause/Reset

### **Tab 2: Analysis** 📊
- Summary statistics
- Wealth distribution
- Lorenz curve & Gini coefficient
- Profit/risk patterns

### **Tab 3: Calibration** 🎯
- (Coming soon: ABC calibration framework)

---

## 🎛️ Parameters

### **Population:**
- Number of investors (10-200, default 100)

### **Business Landscape:**
- Profit range ($1,000 - $10,000)
- Failure risk range (1% - 10%)

### **Decision:**
- Time horizon (1-10 years, default 5)

---

## 🧪 Extensions

### **Chapter 11: Adaptive Behavior**
- Satisficing strategy (move only if utility < threshold)
- Parameter sensitivity experiments

### **Chapter 12: Prediction**
- Bayesian learning from experience
- Imperfect predictions

### **Future:**
- Variable sensing radius
- Network-based sensing (links)
- Multiple decision strategies
- ABC calibration

---

## 📐 Key Equations

### **Utility Function:**
```
U = (W + T×P) × (1 - F)^T

Where:
- W = current wealth
- T = time horizon (5 years)
- P = patch annual profit
- F = patch failure probability

Components:
- (W + T×P) = Expected wealth if no failures
- (1 - F)^T = Probability of surviving T years
```

### **Gini Coefficient:**
```
G = (2 × Σ(i × x_i)) / (n × Σ(x_i)) - (n + 1) / n

Where:
- x_i = sorted wealth values
- n = number of investors
- G ∈ [0, 1]: 0 = perfect equality, 1 = perfect inequality
```

---

## 🎓 Learning Objectives

This model teaches:
1. **Trade-off decisions**: Balancing multiple objectives
2. **Utility optimization**: Microeconomic decision theory
3. **Emergence**: System patterns from individual choices
4. **Strategy pattern**: Extensible decision-making
5. **Agent-based modeling**: Non-spatial grid usage

---

## 📚 Reference

Railsback, S.F. & Grimm, V. (2012). *Agent-Based and Individual-Based Modeling: A Practical Introduction*. Princeton University Press. Chapter 10: Sensing, pp. 127-141.

---

## 🔧 Dependencies
```bash
pip install streamlit numpy matplotlib pandas
```

---

## ✅ Testing & Validation

**Test Suite:** 100+ unit and integration tests
- Run: `pytest` (see `tests/TEST_README.md`)
- Coverage: >90% of core modules

**From Chapter 10 expected results:**
- Sensing radius = 1: Mean final wealth ~$80,000-$100,000
- Investors choose mean risk ~0.038 (3.8%)
- Wealth increases approximately linearly with time
- Higher sensing radius → higher wealth (diminishing returns)

---

## 🎯 Research Questions

1. How does sensing range affect investor success?
2. What profit/risk combinations do investors choose?
3. How does competition affect outcomes?
4. When do investors prefer low-risk vs high-profit businesses?

---

## 📝 Notes

### **Non-Spatial Grid:**
- Patches represent discrete business alternatives
- Location matters ONLY for determining neighbors
- No geographic interpretation!

### **Competition:**
- Only one investor per patch
- Random order execution (fair competition)
- No wealth-based advantages

### **Failure Recovery:**
- Wealth resets to $0 on failure
- Investor stays in model (can recover)
- No death or exit

---

## 🚧 Development Roadmap

- [x] Phase 1: Core model (Chapter 10 base)
- [x] Phase 2: Streamlit interface
- [x] Phase 3: Comprehensive test suite
- [ ] Phase 4: Satisficing strategy (Chapter 11)
- [ ] Phase 5: ABC calibration
- [ ] Phase 6: Network sensing
- [ ] Phase 7: Learning behaviors (Chapter 12)

---

**Status:** ✅ Phase 3 Complete - Tested and validated!

**Next:** Add satisficing strategy extensions from Chapter 11.