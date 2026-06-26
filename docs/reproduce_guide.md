# DLOM 复现指南 / Reproduction Guide

**2026 MCM/ICM Problem B — Team #2611337**

本文档提供完整代码复现指南，包括参数释义、模型与论文章节对应关系、结果校验标准。

---

## 1. 环境搭建 / Environment Setup

### 系统要求
- Python 3.10 及以上
- 操作系统：Windows / macOS / Linux 均支持
- 内存：建议 ≥ 8GB（MCMC 10000次仿真需要）

### 安装步骤

```bash
# 1. 创建虚拟环境（推荐）
python -m venv dlom_env
source dlom_env/bin/activate  # Linux/macOS
# 或 dlom_env\Scripts\activate  # Windows

# 2. 安装依赖
pip install -r requirements.txt

# 3. 验证安装
python -c "import numpy, scipy, pulp, pymoo, matplotlib, pandas; print('OK')"
```

---

## 2. 模块与论文章节对应 / Module-Paper Mapping

| 代码模块 | 论文章节 | 核心内容 |
|---------|---------|---------|
| `config/params.py` | Section IV (Symbols), III (Assumptions) | 全部固定参数和符号定义 |
| `utils/finance.py` | Section 5.1.4, Eq. (5) | NPV计算、技术学习曲线 |
| `utils/markov_mcmc.py` | Section 5.2.2 | 三状态马尔可夫链、SIR粒子滤波 |
| `utils/risk_metrics.py` | Section 5.2.2, Eq. (10) | VaR、CVaR、系统可靠性 |
| `models/q1_transport_opt.py` | Section 5.1.1–5.1.4 | 方案A/B/C、MILP、Pareto前沿 |
| `models/q2_risk_simulation.py` | Section 5.2 | MCMC风险仿真、方案鲁棒性对比 |
| `models/q3_water_supply.py` | Section 5.3 | 水资源需求、MBR+RO循环、敏感性 |
| `models/q4_environment_emission.py` | Section 5.4 | 碳排放、臭氧损耗、环境税 |

---

## 3. 可调参数位置 / Adjustable Parameters

所有参数集中在 `config/params.py`，按论文章节分组注释。

### 核心可调参数

| 参数 | 变量名 | 默认值 | 论文章节 |
|------|-------|--------|---------|
| 总建材量 | `M_TOTAL` | 100,000,000 tons | Section III, Assumption 4 |
| 电梯年运力 | `C_E_ANNUAL` | 537,000 tons/yr | Section 5.1.1, Eq. (2) |
| 火箭单次载荷 | `ROCKET_PAYLOAD_MEAN` | 125 tons | Section 5.1.2, Assumption 2 |
| 火箭单次发射成本 | `ROCKET_COST_PER_LAUNCH_M` | 55 million USD | Section 5.1.2, Eq. (4) |
| 电梯单位成本 | `ELEVATOR_UNIT_COST_PER_KG` | 500 USD/kg | Section 5.1.1 |
| 折现率 | `DISCOUNT_RATE_R` | 0.03 (3%) | Section 5.1.4 |
| 技术学习率 | `LEARNING_RATE_LAMBDA` | 0.01 (1%) | Section 5.1.4, Eq. (5) |
| 最优火箭分配率 | `ALPHA_OPTIMAL` | 0.0871 (8.71%) | Section 5.1.4 |
| 振荡发生概率 | `PROB_OSCILLATION` | 0.15 (15%) | Section 5.2.2 |
| 故障概率 | `PROB_FAILURE` | 0.005 (0.5%) | Section 5.2.2 |
| 维修周期 | `REPAIR_DURATION_YEARS` | 5 years | Section 5.2.2 |
| 水循环效率 | `ETA_WATER_RECYCLE` | 0.95 (95%) | Section 5.3.2 |
| 殖民人口 | `COLONY_POPULATION` | 100,000 | Section 5.3.2 |
| CO₂每发排放 | `CO2_PER_LAUNCH_KG` | 1.26×10⁶ kg | Section 5.4.2, Eq. (11) |
| 电网排放因子(传统) | `GRID_EMISSION_FACTOR_TRADITIONAL` | 0.5 kgCO₂/kWh | Section 5.4.2 |
| 电网排放因子(清洁) | `GRID_EMISSION_FACTOR_CLEAN` | 0.05 kgCO₂/kWh | Section 5.4.2 |
| MCMC粒子数 | `NUM_MCMC_PARTICLES` | 10,000 | Section 5.2.2 |
| 随机种子 | `RANDOM_SEED` | 2611337 | 全论文 |

---

## 4. 结果校验标准 / Verification Standards

运行 `python main.py` 后，控制台应输出以下关键数值。将您的输出与论文原文对照：

### Q1：运输方案优化（Section 5.1）

| 指标 | 论文值 | 代码变量 | 容差 |
|------|-------|---------|------|
| 方案A工期 | 186.2 年 | `scheme_a['time_years']` | ±0.5 |
| 方案B工期 | 1,538.5 年 | `scheme_b['time_years']` | ±1.0 |
| 混合方案工期 | 175 年 | `scheme_c['time_years']` | ±5 |
| 方案A NPV | ≈$50 万亿 | `scheme_a['npv_trillions']` | ±5% |
| 方案B NPV | ≈$44 万亿 | `scheme_b['npv_trillions']` | ±5% |
| 混合方案 NPV | $0.59 万亿 | `scheme_c['npv_trillions']` | ±10% |
| 最优 α | 8.71% | Pareto elbow α | ±1% |
| 成本降低(vs B) | 98.7% | 计算值 | ±1% |

### Q2：系统可靠性（Section 5.2）

| 指标 | 论文值 | 代码变量 | 容差 |
|------|-------|---------|------|
| 期望工期 | ~199.4 年 | `risk_summary['Expected completion time']` | ±15 |
| VaR (95%) | ~213.0 年 | `var_95` | ±20 |
| 系统失效风险 | 0.8% | `failure_prob * 100` | ±0.5% |
| 系统可靠性 | 99.2% | `reliability * 100` | ±0.5% |
| 建议时间缓冲 | 12% | `TIME_BUFFER_RATIO` | — |

### Q3：水资源供应（Section 5.3）

| 指标 | 论文值 | 代码变量 | 容差 |
|------|-------|---------|------|
| 年外部补水需求 | 188,000 吨/年 | `balance['external_replenishment_tons']` | ±10% |
| 电梯年运输成本 | $3.04B/年 | `costs['scheme_a_elevator_cost_billions']` | ±10% |
| 火箭年运输成本 | $82.7B/年 | `costs['scheme_b_rocket_cost_billions']` | ±10% |
| 成本降低(vs 火箭) | 96.3% | `costs['reduction_a_vs_b_pct']` | ±2% |

### Q4：环境影响（Section 5.4）

| 指标 | 论文值 | 代码变量 | 容差 |
|------|-------|---------|------|
| 方案C总排放 | 0.088 Gt CO₂ | `scheme_c_co2_Gt` | ±20% |
| 减排率(vs B) | 91.3% | `reduction_c_vs_b_pct` | ±5% |
| 碳税节约 | $46.1B | `carbon_tax_savings_billions` | ±20% |
| Pareto阈值 EF | ≤0.4 kgCO₂/kWh | `GRID_EMISSION_THRESHOLD` | — |

---

## 5. 常见问题 / FAQ

### Q: 运行时出现 `ModuleNotFoundError`？
**A:** 确保已安装所有依赖：`pip install -r requirements.txt`

### Q: MCMC 仿真运行太慢？
**A:** 在 `config/params.py` 中减少 `NUM_MCMC_PARTICLES`（如改为 2000），测试通过后再改回 10000。

### Q: 结果与论文不完全一致？
**A:** 
1. MCMC 结果含随机性，使用相同的 `RANDOM_SEED=2611337` 可保证可复现
2. NPV 精确值对折现率和成本参数的选取敏感，相对关系和优化趋势应保持稳定
3. 检查 `config/params.py` 确认参数未被意外修改

### Q: 如何单独运行某个问题？
**A:** 可以直接导入对应模型：
```python
from models.q1_transport_opt import solve_scheme_c_milp, generate_pareto_front
result = solve_scheme_c_milp(alpha=0.0871)
print(result)
```

### Q: 图表中文字体显示异常？
**A:** `draw_all_figures.py` 已设置为英文标签，兼容所有系统字体。如需中文，请安装中文字体并修改 `matplotlib.rcParams['font.sans-serif']`。

---

## 6. 代码规范 / Code Standards

- **语言**：所有代码注释使用英文
- **命名**：变量名与论文学术符号一一对应（如 `ALPHA_OPTIMAL` = α* = 8.71%）
- **文档字符串**：每个公开函数包含英文 docstring，注明论文页码和公式编号
- **类型注解**：关键函数使用 Python type hints
- **模块化**：严格按 `config` → `utils` → `models` → `visualize` → `main` 分层调用

---

## 7. 联系与引用 / Contact & Citation

- 论文题目：*Optimization Modeling and Multi-Scheme Analysis of the Lunar Colony Material Transportation System*
- 队伍编号：2611337
- 比赛：2026 MCM/ICM Problem B
- 许可证：MIT

如有问题或建议，欢迎提交 GitHub Issue。
