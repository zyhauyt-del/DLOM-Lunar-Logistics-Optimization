# DLOM — Dynamic Logistics Optimization & Risk Assessment Model

**Lunar Colony Material Transportation System Optimization**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![MCM/ICM](https://img.shields.io/badge/MCM%2FICM-2026%20Problem%20B-orange.svg)]()

2026 MCM/ICM Problem B | Team #2611337

---

## 📖 Project Overview

This repository contains the complete implementation of the **Dynamic Logistics Optimization and Risk Assessment Model (DLOM)** — a comprehensive mathematical modeling framework for optimizing the transportation of 100 million tons of construction materials for a 100,000-person lunar colony starting in 2050.

### Research Problem

How should the Lunar Colony Management (LCM) Authority combine a revolutionary **Space Elevator** system with **Traditional Heavy-Lift Rockets** to minimize cost, reduce construction time, ensure system reliability, and limit environmental impact?

### Four Core Research Questions

| Question | Topic | Key Methods | Key Result |
|----------|-------|-------------|------------|
| **Q1** | Multi-Scheme Transport Optimization | MILP + NSGA-II | Optimal α = 8.71%, NPV = $0.59T, T = 175 years |
| **Q2** | System Reliability & Risk | Markov Chain MCMC | Failure risk 0.8%, Reliability 99.2% |
| **Q3** | Water Resource Supply | MBR+RO Recycling Model | $3.04B/yr, 96.3% cost reduction |
| **Q4** | Environmental Impact | CO₂ & Ozone Models | 0.088 Gt CO₂, 91.3% emission reduction |

### Core Algorithms

- **MILP** — Mixed-Integer Linear Programming for NPV minimization
- **NSGA-II** — Non-dominated Sorting Genetic Algorithm II for Pareto multi-objective optimization
- **MCMC** — Markov Chain Monte Carlo with Sequential Importance Resampling (10,000 particles)
- **VaR** — Value at Risk at 95% confidence level for project duration

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/DLOM-Lunar-Logistics-Optimization.git
cd DLOM-Lunar-Logistics-Optimization

# Install dependencies (one command)
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

This single command executes all four model questions in sequence:

1. **Q1**: Solves MILP transport optimization and generates the Pareto front
2. **Q2**: Runs 10,000-particle MCMC risk simulation
3. **Q3**: Computes water demand, recycling balance, and transport costs
4. **Q4**: Evaluates carbon emissions and environmental impact
5. Generates all 10 paper figures in the `output/` directory

### Expected Output

```
======================================================================
  Q1 — Transport Optimization:
    Scheme A (Pure Elevator):  186.2 yr, $50.0T
    Scheme B (Pure Rocket):    1538.5 yr, $44.0T
    Scheme C (Hybrid α=8.71%): 175 yr,   $0.59T

  Q2 — System Reliability & Risk:
    Expected completion: 199.4 years
    VaR (95%):           213.0 years
    System reliability:  99.2%

  Q3 — Water Resource Supply:
    External replenishment: 188,000 tons/year
    Elevator cost: $3.04B/year
    Cost reduction vs Rocket: 96.3%

  Q4 — Environmental Impact:
    Scheme C emissions: 0.088 Gt CO₂
    Reduction vs B: 91.3%
```

---

## 📁 Repository Structure

```
DLOM-Lunar-Logistics-Optimization/
├── README.md                          # Project overview & quick start
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── main.py                            # Unified entry point
├── config/
│   ├── __init__.py
│   └── params.py                      # All global parameters & constants
├── utils/
│   ├── __init__.py
│   ├── finance.py                     # NPV calculation, learning curves
│   ├── markov_mcmc.py                 # Markov chain & MCMC simulation
│   ├── risk_metrics.py               # VaR, CVaR, reliability metrics
│   └── plotting_utils.py             # Common plotting helpers
├── models/
│   ├── __init__.py
│   ├── q1_transport_opt.py           # Q1: MILP + NSGA-II optimization
│   ├── q2_risk_simulation.py         # Q2: MCMC risk analysis
│   ├── q3_water_supply.py            # Q3: Water resource model
│   └── q4_environment_emission.py    # Q4: Carbon emission & ozone model
├── visualize/
│   ├── __init__.py
│   └── draw_all_figures.py           # Batch generation of all paper figures
├── output/                            # Generated figures (created at runtime)
│   └── .gitkeep
└── docs/
    └── reproduce_guide.md             # Detailed reproduction guide
```

---

## 📊 Generated Figures

All figures are saved to the `output/` directory as high-resolution PNG files:

| Figure | Description | Paper Section |
|--------|-------------|---------------|
| `fig1_pareto_front.png` | Pareto Front: Cost vs. Time Trade-off | 5.1.4 |
| `fig2_completion_time_pdf.png` | Project Completion Time Probability Density | 5.2.2 |
| `fig3_cost_comparison.png` | Scheme Cost Comparison Bar Chart | 5.1 |
| `fig4_water_sensitivity.png` | Water Recycling Efficiency Sensitivity | 5.3.4 |
| `fig5_water_cost_comparison.png` | Annual Water Transport Cost Comparison | 5.3.3 |
| `fig6_water_mc_distribution.png` | Monte Carlo Water Demand Distribution | 5.3.4 |
| `fig7_grid_emission_sensitivity.png` | Grid Emission Factor Sensitivity | 5.4.2 |
| `fig8_emission_comparison.png` | Emission Scenario Comparison | 5.4.2 |
| `fig9_radar_multidimensional.png` | Five-Dimensional Pareto Radar Chart | 5.4.2 |
| `fig10_sensitivity_heatmap.png` | Parameter Sensitivity Heatmap | 6.2 |

---

## 🔧 Configuration

All model parameters are defined in `config/params.py`. Modify values there to explore alternative scenarios:

```python
# Key adjustable parameters
M_TOTAL = 100_000_000        # Total construction materials [tons]
DISCOUNT_RATE_R = 0.03       # Financial discount rate (3%)
LEARNING_RATE_LAMBDA = 0.01  # Rocket technology learning rate (1%)
ALPHA_OPTIMAL = 0.0871       # Optimal rocket allocation ratio
ETA_WATER_RECYCLE = 0.95     # Water recycling efficiency
```

---

## 📚 Mathematical Models

### Q1: Transport Optimization
- **Objective**: Minimize NPV = Σ_t (C_e·x_e[t] + C_r(t)·x_r[t]) / (1+r)^t
- **Constraints**: Total mass delivery, annual capacity limits, phased rocket introduction
- **Method**: MILP exact solution + NSGA-II Pareto front exploration

### Q2: Risk Simulation
- **States**: S0 (Normal), S1 (Oscillation/Degraded), S2 (Failure/Repair)
- **Method**: 3-state Markov Chain → MCMC with 10,000 SIR particles
- **Metrics**: VaR_95, System Reliability, CVaR

### Q3: Water Supply
- **Demand**: 4 categories (Domestic, Agricultural, Industrial, Emergency)
- **Recycling**: MBR+RO system with η = 95% baseline efficiency
- **Cost**: Transport cost comparison across all three schemes

### Q4: Environmental Impact
- **Rocket**: RP-1 stoichiometric combustion → 1.26×10⁶ kg CO₂/launch
- **Elevator**: Electricity-based indirect emissions, ω_se = 24.6 kWh/kg
- **Scenarios**: Traditional grid (0.5 kgCO₂/kWh) vs Clean energy (0.05 kgCO₂/kWh)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@misc{DLOM2026,
  title     = {Optimization Modeling and Multi-Scheme Analysis of the
               Lunar Colony Material Transportation System},
  author    = {Team 2611337},
  note      = {2026 MCM/ICM Problem B Finalist},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/yourusername/DLOM-Lunar-Logistics-Optimization}
}
```

## 🙏 Acknowledgments

- MCM/ICM 2026 Problem B organizing committee
- NASA-STD-3001 for space habitat water standards
- Edwards, B.C. (2000) for space elevator concept foundation
- The open-source scientific Python ecosystem

---

*Team 2611337 — 2026 MCM/ICM*
