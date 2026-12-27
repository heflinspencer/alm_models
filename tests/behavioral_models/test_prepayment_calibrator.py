import pytest
import numpy as np
from src.behavioral_models.base_cpr_calculator import BaseCPRCalculator
from src.behavioral_models.prepayment_calibrator import HybridPrepaymentCalibrator
from src.behavioral_models.prepayment_model import (
    MortgagePrepaymentModel, cpr_to_smm, smm_to_cpr
)
from src.alm_engine.instruments import RetailMortgage
from src.alm_engine.yield_curve import YieldCurve

def test_hybrid_model_calibration_and_ml_effects():
    # 1. Generate tape and calculate SMM
    calculator = BaseCPRCalculator(random_seed=42)
    raw_tape = calculator.simulate_servicing_tape(num_records=10000)
    tape_with_smm = calculator.calculate_loan_level_smm(raw_tape)

    # 2. Get Base CPR and run Two-Step Calibrator
    base_cpr = calculator.extract_base_cpr(tape_with_smm)
    calibrator = HybridPrepaymentCalibrator(base_cpr=base_cpr)
    model = calibrator.fit_model(tape_with_smm)

    # 3. Test that the S-Curve anchor anchored correctly
    assert model.max_cpr > 0.40
    assert model.steepness > 100.0

    # 4. Prove the Machine Learning Residuals learned the behavioral nuances
    # Both loans have the exact same 200 bps refi incentive.
    # Without ML, their CPRs would be identical.

    # High FICO, No Burnout (Hyper-rational, highly efficient borrower)
    cpr_prime = model.calculate_cpr(contractual_rate=0.05, market_rate=0.03, fico=800, burnout=0)

    # Low FICO, Burned Out (cannot refinance easily, ignored past opportunities)
    cpr_subprime = model.calculate_cpr(contractual_rate=0.05, market_rate=0.03, fico=620, burnout=1)

    # The Prime borrower should prepay significantly faster than the Subprime borrower
    assert cpr_prime > cpr_subprime

class FixedResidual:
    """Stands in for the Random Forest: always predicts the same monthly residual."""
    def __init__(self, residual):
        self.residual = residual

    def predict(self, features):
        return np.array([self.residual])

class FlatSpeed:
    """Prepays at 10% a year whatever rates do."""
    def calculate_cpr(self, **kwargs):
        return 0.10

@pytest.fixture(scope="module")
def hybrid_model():
    calculator = BaseCPRCalculator(random_seed=42)
    tape = calculator.calculate_loan_level_smm(calculator.simulate_servicing_tape(25000))
    return HybridPrepaymentCalibrator(calculator.extract_base_cpr(tape)).fit_model(tape)

def test_monthly_and_annual_speeds_convert_both_ways():
    # 5% a month leaves 0.95^12 = 54.04% of the balance after a year
    assert np.isclose(smm_to_cpr(0.05), 0.459640, atol=1e-6)
    assert np.isclose(cpr_to_smm(0.459640), 0.05, atol=1e-6)

@pytest.mark.parametrize("residual, expected_smm", [
    (-0.01, 0.04),  # 5% a month, less 1%
    (0.02, 0.07),   # 5% a month, plus 2%
    (-0.10, 0.0),   # cannot fall below zero
])
def test_residual_is_applied_to_the_monthly_speed(residual, expected_smm):
    # Base and max are equal, so the S-Curve is flat at 5% a month
    anchor = smm_to_cpr(0.05)
    model = MortgagePrepaymentModel(base_cpr=anchor, max_cpr=anchor, steepness=400.0,
                                    shift_bps=0.01, ml_residual_model=FixedResidual(residual))

    cpr = model.calculate_cpr(contractual_rate=0.05, market_rate=0.03)

    assert np.isclose(cpr, 1.0 - (1.0 - expected_smm)**12)

def test_monthly_speed_cannot_exceed_100_percent():
    # An absurd residual means everyone prepays, not a nonsense annual speed
    model = MortgagePrepaymentModel(base_cpr=0.05, max_cpr=0.45, steepness=400.0,
                                    shift_bps=0.01, ml_residual_model=FixedResidual(2.0))

    assert model.calculate_cpr(contractual_rate=0.05, market_rate=0.03) == 0.99

@pytest.mark.parametrize("market_rate, fico, burnout, true_smm, tolerance", [
    (0.06, 700, 0, 0.004, 0.02),  # no incentive: turnover only
    (0.03, 700, 0, 0.054, 0.10),  # turnover + 5% refinancing
    (0.03, 800, 0, 0.084, 0.10),  # + 3% for a high FICO
    (0.03, 700, 1, 0.014, 0.10),  # - 4% for burnout
    (0.03, 800, 1, 0.044, 0.10),  # both
])
def test_hybrid_model_recovers_the_simulated_speeds(hybrid_model, market_rate, fico, burnout,
                                                    true_smm, tolerance):
    # The true monthly rates are the ones written into simulate_servicing_tape.
    # The tolerances allow for sampling noise in 25,000 loans.
    cpr = hybrid_model.calculate_cpr(0.05, market_rate, fico=fico, burnout=burnout)

    assert np.isclose(cpr, 1.0 - (1.0 - true_smm)**12, atol=tolerance)

def test_refinancing_limits_the_gain_when_rates_fall(hybrid_model):
    # Negative convexity: borrowers refinance, so the bank keeps less of the gain
    def gain(prepayment_model):
        def value(rate):
            mortgage = RetailMortgage(notional=100.0, rate=0.05, maturity=10.0,
                                      prepayment_model=prepayment_model, fico=750,
                                      mortgage_spread=0.0)
            curve = YieldCurve(tenors=[0.0, 30.0], rates=[rate, rate])
            return sum(cf * np.exp(-rate * t) for t, cf in mortgage.get_cash_flows(curve).items())
        return value(0.03) - value(0.05)

    assert gain(hybrid_model) < 0.6 * gain(FlatSpeed())
