import pytest
import numpy as np
from src.alm_engine.yield_curve import YieldCurve
from src.alm_engine.instruments import (
    TermDeposit, FixedRateBond, RetailMortgage, FloatingRateNote,
    NonMaturingDeposit, InterestRateSwap, RepurchaseAgreement, RevolvingCredit
)
from src.alm_engine.engine import ALMEngine

def test_alm_engine_eve_calculation():
    # Flat 3% curve
    curve = YieldCurve(tenors=[0.0, 5.0], rates=[0.03, 0.03])

    # Simple Portfolio: 1M Bond Assets (3%), 800k Deposit Liability (2%)
    bond = FixedRateBond(notional=1000000.0, rate=0.03, maturity=2.0)
    deposit = TermDeposit(notional=-800000.0, rate=0.02, maturity=1.0)

    engine = ALMEngine(portfolio=[bond, deposit], baseline_curve=curve)

    # 1. Test Baseline EVE
    eve = engine.calculate_eve()

    # Manual PV calculation for validation
    bond_cfs = bond.get_cash_flows()
    dep_cfs = deposit.get_cash_flows()

    expected_eve = 0.0
    for t, cf in bond_cfs.items():
        expected_eve += cf * np.exp(-0.03 * t)
    for t, cf in dep_cfs.items():
        expected_eve += cf * np.exp(-0.03 * t)

    assert np.isclose(eve, expected_eve)

    # 2. Test + 200 bps Shock
    results = engine.calculate_eve_sensitivity(bps_shock=200)

    assert np.isclose(results["baseline_eve"], expected_eve)

    # Because my asset maturity (2y) is longer than my liability maturity (1y),
    # a rate increase should hurt the asset PV more than it heps the liability PV.
    # Therefore, Delta EVE should be strictly negative.
    assert results["delta_eve"] < 0.0

def test_alm_engine_non_parallel_flattener():
    # Baseline Curve: Flat 5% continuous rate
    baseline_curve = YieldCurve(
        tenors=[1.0, 2.0],
        rates=[0.05, 0.05]
    )

    # Precise Portfolio:
    # Asset: 1,000 bullet at Year 2 (0% interest, CF = +1000)
    # Liability: 1,000 bullet at Year 1 (0% interest, CF = -1000)
    asset = TermDeposit(notional=1000.0, rate=0.0, maturity=2.0)
    liability = TermDeposit(notional=-1000.0, rate=0.0, maturity=1.0)

    engine = ALMEngine(portfolio=[asset, liability], baseline_curve=baseline_curve)

    # Apply a Flattener: Short rate (1Y) UP 100 bps, Long rate DOWN 100 bps
    flattener_shifts = [100.0, -100.0]

    results = engine.calculate_eve_non_parallel_shock(bps_shifts=flattener_shifts)

    # 1. Baseline EVE
    # Asset PV: 1000 * exp(-0.05 * 2) = 1000 * exp(-0.10) = 904.837418
    # Liab PV: -1000 * exp(-0.05 * 1) = -1000 * exp(-0.05) = -951.229424
    expected_base_eve = 1000.0 * np.exp(-0.10) - 1000.0 * np.exp(-0.05)

    # 2. Shocked EVE
    # New 1Y Rate = 5% + 1% = 6%. New 2y Rate = 5% - 1% = 4%.
    # Asset PV: 1000 * exp(-0.04 * 2) = 1000 * exp(-0.08) = 923.116346
    # Liab PV: -1000 * exp(-0.06 * 1) = -1000 * exp(-0.06) = -941.764533
    expected_shock_eve = 1000.0 * np.exp(-0.08) - 1000 * np.exp(-0.06)

    # 3. Delta EVE
    expected_delta_eve = expected_shock_eve - expected_base_eve

    # Assertions
    assert np.isclose(results["baseline_eve"], expected_base_eve)
    assert np.isclose(results["shocked_eve"], expected_shock_eve)
    assert np.isclose(results["delta_eve"], expected_delta_eve)

FLAT_5 = YieldCurve(tenors=[0.0, 30.0], rates=[0.05, 0.05])

ALL_INSTRUMENTS = [
    TermDeposit(notional=-100.0, rate=0.03, maturity=2.0),
    RetailMortgage(notional=100.0, rate=0.05, maturity=25.0),
    FixedRateBond(notional=100.0, rate=0.05, maturity=5.0),
    FloatingRateNote(notional=100.0, spread=0.01, maturity=5.0, curve=FLAT_5),
    NonMaturingDeposit(notional=-100.0, rate=0.01, max_maturity=5.0, decay_rate=0.2),
    InterestRateSwap(notional=100.0, fixed_rate=0.05, float_spread=0.0,
                     maturity=5.0, curve=FLAT_5),
    RepurchaseAgreement(notional=-100.0, rate=0.045, maturity=0.1),
    RevolvingCredit(drawn_amount=50.0, limit=100.0, rate=0.15, max_maturity=3.0,
                    repayment_rate=0.3, drawdown_rate=0.1),
]

@pytest.mark.parametrize(
    "instrument", ALL_INSTRUMENTS, ids=lambda i: type(i).__name__
)
def test_every_instrument_prices_through_the_engine(instrument):
    engine = ALMEngine(portfolio=[instrument], baseline_curve=FLAT_5)

    # Flat 5% continuous curve, so each cash flow is worth cf * exp(-0.05 * t)
    expected = sum(
        cf * np.exp(-0.05 * t)
        for t, cf in instrument.get_cash_flows(FLAT_5).items()
    )

    assert np.isclose(engine.calculate_eve(), expected)

@pytest.mark.parametrize("bps_shock, shocked_rate", [(200, 0.07), (-200, 0.03)])
def test_floating_rate_note_keeps_its_current_coupon_under_a_shock(bps_shock, shocked_rate):
    # The next coupon was fixed at 5% before the shock; every later one resets.
    # At the next reset (t = 0.25) the note is worth par, so today it is worth
    # par plus the fixed coupon, discounted for one quarter at the shocked rate.
    frn = FloatingRateNote(notional=100.0, spread=0.0, maturity=5.0, curve=FLAT_5)
    engine = ALMEngine(portfolio=[frn], baseline_curve=FLAT_5)

    results = engine.calculate_eve_sensitivity(bps_shock=bps_shock)

    expected = 100.0 * np.exp(0.05 * 0.25) * np.exp(-shocked_rate * 0.25)
    assert np.isclose(results["baseline_eve"], 100.0)
    assert np.isclose(results["shocked_eve"], expected)

def test_payer_swap_gains_when_rates_rise():
    swap = InterestRateSwap(notional=100.0, fixed_rate=0.05, float_spread=0.0,
                            maturity=5.0, curve=FLAT_5, is_payer=True)
    engine = ALMEngine(portfolio=[swap], baseline_curve=FLAT_5)

    # Closed form. The floating leg is the note above without its principal:
    # par plus the fixed coupon at t = 0.25, less principal at t = 5.
    # The fixed leg pays 2.5 every half year.
    def swap_value(rate):
        floating_leg = 100.0 * (np.exp(0.05 * 0.25) * np.exp(-rate * 0.25)
                                - np.exp(-rate * 5.0))
        fixed_leg = sum(2.5 * np.exp(-rate * 0.5 * k) for k in range(1, 11))
        return floating_leg - fixed_leg

    results = engine.calculate_eve_sensitivity(bps_shock=200)

    assert np.isclose(results["baseline_eve"], swap_value(0.05))
    assert np.isclose(results["shocked_eve"], swap_value(0.07))
    assert results["delta_eve"] > 0.0

def test_engine_discounts_with_each_products_margin():
    # Assets of 100 funded by 90 of deposits: equity is worth 10 today
    loan = TermDeposit(notional=100.0, rate=0.07, maturity=5.0)
    deposit = TermDeposit(notional=-90.0, rate=0.02, maturity=1.0)
    for product in (loan, deposit):
        product.calibrate_margin(FLAT_5)
    engine = ALMEngine(portfolio=[loan, deposit], baseline_curve=FLAT_5)

    results = engine.calculate_eve_sensitivity(bps_shock=200)

    assert np.isclose(results["baseline_eve"], 10.0)
    assert np.isclose(results["shocked_eve"], 100.0 * np.exp(-0.10) - 90.0 * np.exp(-0.02))
