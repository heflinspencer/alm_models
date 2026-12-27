# 🏛️️ Quantitative Architecture Summary

[![Tests](https://github.com/heflinspencer/alm_models/actions/workflows/python-app.yml/badge.svg)](https://github.com/heflinspencer/alm_models/actions/workflows/python-app.yml)

This repository is a portfolio project: an Asset Liability Management (ALM) engine that evaluates Interest Rate Risk in the Banking Book (IRRBB) through the lens of Economic Value of Equity (EVE). All loan and deposit data is simulated. See [Limitations](#limitations) for what it does not do.

The flagship feature of this engine is the dual behavioral modeling framework, which bridges the gap between traditional deterministic risk frameworks and modern statistical methods to capture both asset-side prepayment convexity and liability-side deposit margin compression.

```mermaid
flowchart LR
    %% Styling Definitions
    classDef data fill:#e1f5fe,stroke:#0277bd,stroke-width:2px;
    classDef model fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;
    classDef engine fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    classDef output fill:#fff3e0,stroke:#e65100,stroke-width:3px;

    %% 1. Data Pipeline
    subgraph ETL [1. Data & ETL Pipeline]
        direction TB
        Tape[(Raw Servicing Tape)]:::data --> Calc[BaseCPRCalculator]
        Calc --> SMM[Empirical SMM / CPR]:::data
        Calc --> Cov[Covariates: FICO, Burnout]:::data
        Hist[(Historical Rate Cycles)]:::data --> OLS[OLS Attenuation Cleaner]:::data
    end

    %% 2. Behavioral Calibration
    subgraph ML [2. Behavioral Calibration]
        direction TB
        SMM --> SCurve[SciPy: S-Curve Anchor]:::model
        SCurve --> Res[Extract Residual Errors]
        SMM --> Res
        Res & Cov --> RF[Scikit-Learn: Random Forest]:::model
        SCurve & RF --> Hybrid((Hybrid Prepayment Model)):::model
        OLS --> NMDB[Asymmetric NMD Betas]:::model
    end

    %% 3. ALM Pricing Engine
    subgraph ALM [3. ALM Engine & Stress Testing]
        direction TB
        YC[Regulatory Rate Shocks]:::data --> Mort[RetailMortgage]:::engine
        Hybrid -. "Passes ML CPR" .-> Mort
        YC --> Liab[NonMaturingDeposit]:::engine
        NMDB -. "Passes ZLB Deposit Rate" .-> Liab
        Mort & Liab --> AE[ALMEngine]:::engine
        AE --> EVE(((EVE Dashboard))):::output
    end
```

### 1. The Asset Anchor (Structural S-Curve)

Pure Machine Learning models (like raw XGBoost) extrapolate unpredictably under extreme regulatory stress shocks (e.g., +400 bps parallel shifts), often violating Model Risk Management (MRM) standards. To limit this, the pipeline uses a two-step calibrator for mortgage prepayments:
* **Empirical Extraction:** Derives Single Monthly Mortality (SMM) and baseline Conditional Prepayment Rates (CPR) from simulated, loan-level servicing tapes.
* **Non-Linear Optimization:** Uses `scipy.optimize.curve_fit` to regress In-The-Money (ITM) cohorts into a Sigmoid S-Curve. This estimates the asymptotes and slope (Base CPR, Max CPR, and Steepness) driven purely by the macroeconomic interest rate incentive.

### 2. The Machine Learning Modifier (Behavioral Residuals)

While the S-Curve provides the macro-anchor, different borrower profiles react to the exact same rate incentive with vastly different efficiencies.
* **Residual Training:** A Scikit-Learn `RandomForestRegressor` is trained exclusively on the residual errors of the S-Curve, measured as monthly speeds (SMM).
* **Loan-Level Covariates:** The model ingests behavioral features such as FICO scores (borrower rationality/efficiency) and Burnout indicators (historical path dependency).
* **Hybrid Evaluation:** Monthly Speed = S-Curve SMM + ML Residual Prediction, then annualised to a CPR and bounded between 0% and 99%. A borrower group can prepay faster than the S-Curve maximum, which is an average across borrowers.

### 3. Asymmetric Non-Maturing Deposit (NMD) Betas

Assuming static deposit pricing hides interest rate risk. This engine models retail deposits as dynamic liabilities:
* **Asymmetric Pass-Through:** Calibrates distinct "Up-Cycle" and "Down-Cycle" betas using Ordinary Least Squares (OLS) regression to capture the bank's margin-protection behavior.
* **Attenuation Bias Correction:** Cleans noisy independent variables prior to OLS regression to prevent beta suppression.
* **Zero Lower Bound (ZLB) Enforcement:** Floors deposit rates at zero, which limits how far deposit costs can fall when rates are cut.

### 4. Dynamic Pricing Context & Convexity

When the `ALMEngine` applies a rate shock, it passes the shocked curve to every instrument:
* **Mortgages** compare their rate with the 10-year rate plus a mortgage spread, which sets the prepayment speed.
* **Non-maturing deposits** apply the betas to the change in the 3-month rate.
* **Floating rate notes and swaps** keep the coupon already fixed, then reset to the shocked forward rates.

Customer rates include a margin over the curve, so each customer product is discounted at the curve plus its own margin. `calibrate_margin` sets that margin so the product is worth its balance today, and it stays the same under every shock.

---

## ⚙️ Technical Setup & Quickstart

### Prerequisites
* Python 3.10+ (tested on 3.10, 3.13 and 3.14)
* `pip` and `virtualenv`

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/heflinspencer/alm_models.git
cd alm_models
```

2. **Create and activate a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

3. **Install the package and its dependencies:**
```bash
pip install -r requirements.txt
```

### Repository Structure
```text
alm_models/
├── .github/workflows/                # Runs the tests on every push
├── notebooks/
│   └── executive_summary.ipynb       # EVE stress-testing dashboards & S-Curve visualizations
├── src/
│   ├── alm_engine/
│   │   ├── engine.py                 # Core cash flow discounting & EVE aggregation
│   │   ├── instruments.py            # Financial products (Mortgages, Deposits, Swaps)
│   │   └── yield_curve.py            # Zero rates and discount factors
│   └── behavioral_models/
│       ├── base_cpr_calculator.py    # ETL pipeline for empirical loan-level SMM
│       ├── nmd_beta_model.py         # Asymmetric pass-through logic with ZLB enforcement
│       ├── nmd_calibrator.py         # OLS regression for asymmetric deposit betas
│       ├── prepayment_calibrator.py  # SciPy/Scikit-Learn two-step calibrator
│       └── prepayment_model.py       # Stateless Hybrid ML evaluation logic
├── tests/                            # Unit and integration tests
├── .gitignore
├── README.md
├── pyproject.toml                    # Package definition
└── requirements.txt                  # This package plus notebook and development tools
```

### Quickstart Execution
To run the full end-to-end pipeline—from generating synthetic loan-level servicing tapes to calculating the Economic Value of Equity (EVE) under stress—you can use the following snippet:

```python
from behavioral_models.base_cpr_calculator import BaseCPRCalculator
from behavioral_models.prepayment_calibrator import HybridPrepaymentCalibrator
from alm_engine.yield_curve import YieldCurve
from alm_engine.instruments import RetailMortgage
from alm_engine.engine import ALMEngine

# 1. Train the Hybrid Machine Learning Model
calculator = BaseCPRCalculator(random_seed=42)
tape = calculator.simulate_servicing_tape(num_records=25000)
tape_with_smm = calculator.calculate_loan_level_smm(tape)

base_cpr = calculator.extract_base_cpr(tape_with_smm)
hybrid_model = HybridPrepaymentCalibrator(base_cpr).fit_model(tape_with_smm)

# 2. Configure the Market Environment
baseline_curve = YieldCurve(tenors=[0.25, 1.0, 10.0, 30.0], rates=[0.04, 0.04, 0.04, 0.04])

# 3. Initialize Portfolio & Evaluate EVE
portfolio = [
    RetailMortgage(notional=100_000_000, rate=0.05, maturity=30.0, 
                   prepayment_model=hybrid_model, fico=800, burnout=0,
                   mortgage_spread=0.01)  # new mortgages cost 1% more than the 10-year rate
]

# The margin in the loan rate goes in the discounting too, so the loan starts at its balance
for product in portfolio:
    product.calibrate_margin(baseline_curve)

engine = ALMEngine(portfolio=portfolio, baseline_curve=baseline_curve)
eve = engine.calculate_eve(baseline_curve)
print(f"Baseline Economic Value of Equity: ${eve:,.2f}")

shock = engine.calculate_eve_sensitivity(bps_shock=200)
print(f"Change at +200 bps: ${shock['delta_eve']:,.2f}")
```

### Testing
The tests compare results with known answers worked out separately, for example:
* A mortgage discounted at its own rate is worth par at any prepayment speed.
* A floating rate note between resets matches its closed-form value before and after a shock.
* The hybrid prepayment model recovers the monthly speeds written into the simulator.

To run them:
```bash
python -m pytest
```

### Limitations
* **Simulated data.** The prepayment and deposit models are fitted to data this repository generates. The results show that the method recovers known inputs, not that it predicts real customers.
* **One rate path.** Mortgage values leave out the time value of the borrower's option to refinance. In a test on a new 30-year loan, this overstated the loss at +200 bps by about a quarter.
* **Constant refinancing rate.** The prepayment speed is set by the 10-year rate on the valuation date and held for the life of the loan.
* **Extreme shocks.** At -300 bps the simulated tape has few loans, so the Random Forest is least reliable there.
* **Deposits.** Rates move by the full beta at once, and any balance left at the modeling horizon runs off on that date.
* **`RevolvingCredit`** still uses annual steps and rounds its maturity down to whole years.
* **EVE only.** There is no Net Interest Income (NII) calculation.
