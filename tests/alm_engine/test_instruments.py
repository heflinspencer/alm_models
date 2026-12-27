import pytest
import numpy as np
from src.alm_engine.instruments import TermDeposit, RetailMortgage
from src.alm_engine.yield_curve import YieldCurve
from src.alm_engine.instruments import FixedRateBond, FloatingRateNote
from src.alm_engine.instruments import NonMaturingDeposit
from src.alm_engine.instruments import InterestRateSwap
from src.alm_engine.instruments import RepurchaseAgreement
from src.alm_engine.instruments import RevolvingCredit
from src.alm_engine.instruments import payment_times
from src.behavioral_models.nmd_beta_model import NMDBetaModel

def test_term_deposit_cash_flows():
    # A 100k deposit at 5% for 2 years
    # Expected bullet payoff: 100,000 * (1.05)^2 = 110,250
    deposit = TermDeposit(notional=-100000.0, rate=0.05, maturity=2.0)
    cfs = deposit.get_cash_flows()

    assert len(cfs) == 1
    assert 2.0 in cfs
    assert np.isclose(cfs[2.0], -110250.0)

def test_retail_mortgage_cash_flows():
    # A 500k mortgage at 4% for 30 years
    mortgage = RetailMortgage(notional=500000, rate=0.04, maturity=30.0)
    cfs = mortgage.get_cash_flows()

    # One payment a month
    assert len(cfs) == 360

    # Calculate the sum of all payments over 30 years
    total_paid = sum(cfs.values())

    # The total amount paid over the life of a mortgage must exceed the principal
    assert total_paid > 500000.0

    # Check the monthly payment against the known formula result
    # For 500k at 4% over 30 years, the monthly payment is approximately 2,387.08
    assert np.isclose(cfs[1.0], 2387.0765, atol=0.001)
    assert np.isclose(cfs[30.0], 2387.0765, atol=0.001)

class FlatSpeed:
    """Prepays at the same annual speed whatever rates do."""
    def __init__(self, cpr):
        self.cpr = cpr

    def calculate_cpr(self, **kwargs):
        return self.cpr

def test_mortgage_prepayments_leave_a_smaller_pool_on_the_same_schedule():
    # At 10% CPR, a share S = 0.90^(1/12) of the pool survives each month.
    # Survivors keep to the original schedule, so in month k the pool pays
    #   S^(k-1) * (payment + (1 - S) * scheduled balance after month k)
    mortgage = RetailMortgage(notional=100.0, rate=0.06, maturity=25.0,
                              prepayment_model=FlatSpeed(0.10), mortgage_spread=0.02)
    cfs = mortgage.get_cash_flows()

    survival = 0.90 ** (1.0 / 12.0)
    payment = 100.0 * 0.005 / (1.0 - 1.005 ** -300)

    assert len(cfs) == 300
    for k in (1, 12, 120, 299, 300):
        scheduled_balance = payment * (1.0 - 1.005 ** -(300 - k)) / 0.005
        expected = survival ** (k - 1) * (payment + (1.0 - survival) * scheduled_balance)
        assert np.isclose(cfs[k / 12], expected), f"month {k}"

@pytest.mark.parametrize("cpr", [0.0, 0.10, 0.45, 0.99])
def test_mortgage_is_worth_par_at_its_own_rate(cpr):
    # Discounted at the coupon, a mortgage is worth par at any prepayment speed
    mortgage = RetailMortgage(notional=100.0, rate=0.06, maturity=25.0,
                              prepayment_model=FlatSpeed(cpr), mortgage_spread=0.02)

    value = sum(cf / 1.005 ** (t * 12) for t, cf in mortgage.get_cash_flows().items())

    assert np.isclose(value, 100.0)

def test_mortgage_runs_to_its_true_maturity():
    # 2.9 years is 34.8 months, so 35 payments, not 2 years
    cfs = RetailMortgage(notional=100.0, rate=0.05, maturity=2.9).get_cash_flows()

    assert len(cfs) == 35
    assert np.isclose(max(cfs), 35 / 12)

def test_interest_free_mortgage_still_amortises():
    cfs = RetailMortgage(notional=120.0, rate=0.0, maturity=1.0).get_cash_flows()

    assert len(cfs) == 12
    assert np.allclose(list(cfs.values()), 10.0)

def test_fixed_rate_bond_cash_flows():
    # 1M bond at 3% for 5 years (Semi-annual)
    bond = FixedRateBond(notional=1000000, rate=0.03, maturity=5.0)
    cfs = bond.get_cash_flows()

    # 5 years * 2 = 10 periods
    assert len(cfs) == 10

    # Semi-annual coupon shoudl be (1,000,000 * 0.03) / 2 = 15,000
    assert np.isclose(cfs[0.5], 15000.0)
    assert np.isclose(cfs[4.5], 15000.0)

    # Final payment at year 5.0 should be principal + last coupon
    assert np.isclose(cfs[5.0], 1015000.0)

def test_floating_rate_note_cash_flows():
    # Flat continuous yield curve at 5%
    curve = YieldCurve(tenors=[0.0, 5.0], rates=[0.05, 0.05])

    # 1M FRN, paying reference rate + 100 bps (0.01 spread) for 3 years
    frn = FloatingRateNote(notional=1000000.0, spread=0.01, maturity=3.0, curve=curve)
    cfs = frn.get_cash_flows()

    assert len(cfs) == 12

    # The discrete forward rate for a flat 5% continuous curve is exp(0.05) - 1
    expected_fwd_qtr = np.exp(0.05 * 0.25) - 1.0
    quarterly_spread = 0.01 / 4.0
    expected_coupon = 1000000.0 * (expected_fwd_qtr + quarterly_spread)

    assert np.isclose(cfs[0.25], expected_coupon)
    assert np.isclose(cfs[3.0], expected_coupon +1000000.0)

def test_non_maturing_deposit_cash_flows():
    #100k checking account paying 1% interest
    # Modeled with a 20% annual decay rate over a 3-year horizon
    nmd = NonMaturingDeposit(notional=-100000.0, rate=0.01, max_maturity=3.0, decay_rate=0.20)
    cfs = nmd.get_cash_flows()

    # One payment a month
    assert len(cfs) == 36

    # A share S = 0.80^(1/12) stays each month, so 80% is left after a year.
    # Month k pays the runoff plus a month's interest on the opening balance.
    survival = 0.80 ** (1.0 / 12.0)
    for k in (1, 12, 35):
        opening_balance = -100000.0 * survival ** (k - 1)
        expected = opening_balance * ((1.0 - survival) + 0.01 / 12)
        assert np.isclose(cfs[k / 12], expected), f"month {k}"

    # Month 36 (Final): everything left runs off, with its last month of interest
    assert np.isclose(cfs[3.0], -100000.0 * survival ** 35 * (1.0 + 0.01 / 12))

def test_deposit_is_worth_par_at_its_own_rate():
    # Discounted at the rate it pays, a deposit is worth its balance, whatever the decay
    nmd = NonMaturingDeposit(notional=-100.0, rate=0.06, max_maturity=10.0, decay_rate=0.35)

    value = sum(cf / 1.005 ** (t * 12) for t, cf in nmd.get_cash_flows().items())

    assert np.isclose(value, -100.0)

def test_deposit_runs_to_its_true_horizon():
    # 2.5 years is 30 months, not 2 years
    nmd = NonMaturingDeposit(notional=-100.0, rate=0.01, max_maturity=2.5, decay_rate=0.2)
    cfs = nmd.get_cash_flows()

    assert len(cfs) == 30
    assert np.isclose(max(cfs), 2.5)

def test_interest_rate_swap_cash_flows():
    # Flat continuous yield curve at 5%
    curve = YieldCurve(tenors=[0.0, 5.0], rates=[0.05, 0.05])

    # Payer Swap: Pay 5% fixed (Semi-Annual), Rec Float + 0 spread (Quarterly), 2 years, 1M notional
    irs = InterestRateSwap(
        notional=1000000.0,
        fixed_rate=0.05,
        float_spread=0.0,
        maturity=2.0,
        curve=curve,
        is_payer=True
    )

    cfs = irs.get_cash_flows()

    # 2 years * 4 quarters = 8 cash flow dates
    assert len(cfs) == 8

    expected_fwd_qtr = np.exp(0.05 * 0.25) - 1.0
    expected_float_cf = 1000000.0 * expected_fwd_qtr
    expected_fixed_semi_cf = 1000000.0 * (0.05 / 2.0)

    # Quarter 1 (0.25): Float only. (Bank receives float, pays no fixed)
    assert np.isclose(cfs[0.25], expected_float_cf)

    # Quarter 2 (0.50): Net cash flow. (Bank receives float, pays semi-annual fixed)
    assert np.isclose(cfs[0.5], expected_float_cf - expected_fixed_semi_cf)

    # Prove there is no 1M principal exchange at maturity
    assert cfs[2.0] < 100000.0

def test_repurchase_agreement_cash_flows():
    # A 50M 7-day Repo at 4.5%
    # Maturity in years = 7 / 365 = 0.019178...
    repo_maturity = 7.0 / 365.0
    repo = RepurchaseAgreement(
        notional=-50000000.0,
        rate=0.045,
        maturity=repo_maturity,
        collateral_id="UK_GILT_10Y" 
    )

    cfs = repo.get_cash_flows()

    assert len(cfs) == 1
    assert repo_maturity in cfs

    # Expected simple interest payoff: -50,000,000 * (1 + 0.045 * (7/365))
    expected_payoff = -50000000.0 * (1.0 + (0.045 * repo_maturity))
    
    assert np.isclose(cfs[repo_maturity], expected_payoff)

def test_revolving_credit_cash_flows():
    # 10k limit, 5k drawn initially, 15% APR.
    # Customers pay down 30% of their balance annually, and draw 10% of their open limit.
    # Modeled over a 3-year horizon
    rev = RevolvingCredit(
        drawn_amount=5000.0,
        limit=10000.0,
        rate=0.15,
        max_maturity=3.0,
        repayment_rate=0.30,
        drawdown_rate=0.10
    )
    cfs = rev.get_cash_flows()

    assert len(cfs) == 3

    # Year 1 Math:
    # Interest = 5000 * 0.15 = 750
    # Principal Repaid = 5000 * 0.30 = 1500
    # Undrawn = 10000 - 5000 = 5000. New Draw = 5000 * 0.10 = 500 (Outflow)
    # Net CF = 750 + 1500 -500 = 1750
    # End Balance = 5000 -1500 + 500 = 4000
    assert np.isclose(cfs[1.0], 1750.0)

    # Year 2 Math:
    # Interest = 4000 * 0.15 = 600
    # Principal Repaid = 4000 * 0.30 = 1200
    # Undrawn = 10000 - 4000 = 6000. New Draw = 6000 * 0.10 = 600 (Outflow)
    # Net CF = 600 + 1200 - 600 = 1200
    # End Balance = 4000 - 1200 + 600 = 3400
    assert np.isclose(cfs[2.0], 1200.0)

    # Year 3 (Final) Math:
    # Interest = 3400 * 0.15 = 510
    # Principal Repaid = 3400
    # New Draw = 0 (horizon ends)
    # Net CF = 510 +3400 = 3910
    assert np.isclose(cfs[3.0], 3910.0)

# The 3-month point starts at 4% and the long end stays at 5%
BASE_CURVE = YieldCurve(tenors=[0.25, 10.0], rates=[0.04, 0.05])

def make_beta_deposit(curve=BASE_CURVE):
    return NonMaturingDeposit(notional=-100.0, rate=0.01, max_maturity=3.0,
                              decay_rate=0.2, curve=curve,
                              beta_model=NMDBetaModel(up_beta=0.30, down_beta=0.70))

def test_nmd_with_beta_model_needs_a_curve():
    # The betas apply to the change from today's 3-month rate, which comes
    # from the curve, so the deposit cannot be built without one
    with pytest.raises(ValueError, match="curve"):
        make_beta_deposit(curve=None)

@pytest.mark.parametrize("level", [0.02, 0.04, 0.06])
def test_nmd_does_not_reprice_without_a_shock(level):
    # With no shock the betas do nothing, whatever the level of rates
    curve = YieldCurve(tenors=[0.25, 10.0], rates=[level, level])
    plain = NonMaturingDeposit(notional=-100.0, rate=0.01, max_maturity=3.0, decay_rate=0.2)

    assert make_beta_deposit(curve).get_cash_flows(curve) == plain.get_cash_flows()
    assert make_beta_deposit(curve).get_cash_flows() == plain.get_cash_flows()

@pytest.mark.parametrize("shocked_3m, expected_rate", [
    (0.05, 0.013),  # +100 bps: 1.00% + 30% of 1.00% = 1.30%
    (0.03, 0.003),  # -100 bps: 1.00% - 70% of 1.00% = 0.30%
    (0.01, 0.0),    # -300 bps: 1.00% - 70% of 3.00% is below zero, so 0.00%
])
def test_nmd_reprices_by_the_beta_under_a_shock(shocked_3m, expected_rate):
    shocked = YieldCurve(tenors=[0.25, 10.0], rates=[shocked_3m, 0.05])
    cfs = make_beta_deposit().get_cash_flows(shocked)

    # Month 1: a month of runoff plus a month's interest on 100
    runoff = 100.0 * (1.0 - 0.80 ** (1.0 / 12.0))
    assert np.isclose(cfs[1 / 12], -(runoff + 100.0 * expected_rate / 12))

def flat_curve(rate):
    return YieldCurve(tenors=[0.0, 30.0], rates=[rate, rate])

def present_value(cash_flows, rate):
    return sum(cf * np.exp(-rate * t) for t, cf in cash_flows.items())

def test_bond_between_coupon_dates_pays_on_its_true_dates():
    # 2.4 years left: coupons every half year, counted back from maturity.
    # The next coupon is paid in full, including the part already accrued.
    bond = FixedRateBond(notional=100.0, rate=0.05, maturity=2.4)
    cfs = bond.get_cash_flows()

    assert np.allclose(list(cfs.keys()), [0.4, 0.9, 1.4, 1.9, 2.4])
    assert np.allclose(list(cfs.values()), [2.5, 2.5, 2.5, 2.5, 102.5])

def test_bond_in_its_last_period_still_pays_its_coupon():
    cfs = FixedRateBond(notional=100.0, rate=0.05, maturity=0.3).get_cash_flows()

    assert np.allclose(list(cfs.keys()), [0.3])
    assert np.allclose(list(cfs.values()), [102.5])

@pytest.mark.parametrize("rate", [0.05, 0.07, 0.03])
def test_floater_between_resets_pays_its_current_rate_then_resets(rate):
    # 2.4 years left: next payment in 0.15 years, already fixed at 4.40%.
    # After it the note is worth par, so today it is worth par plus that
    # coupon (1.10), discounted for 0.15 years at whatever rates now are.
    frn = FloatingRateNote(notional=100.0, spread=0.0, maturity=2.4,
                           curve=flat_curve(0.05), current_rate=0.044)
    cfs = frn.get_cash_flows(flat_curve(rate))

    assert len(cfs) == 10
    assert np.isclose(min(cfs), 0.15)
    assert np.isclose(present_value(cfs, rate), 101.10 * np.exp(-rate * 0.15))

def test_floater_uses_a_known_current_rate_on_a_reset_date():
    frn = FloatingRateNote(notional=100.0, spread=0.01, maturity=2.0,
                           curve=flat_curve(0.05), current_rate=0.044)

    # A quarter of 4.40% plus the 1.00% spread
    assert np.isclose(frn.get_cash_flows()[0.25], 1.35)

@pytest.mark.parametrize("rate", [0.05, 0.07, 0.03])
@pytest.mark.parametrize("is_payer, sign", [(True, 1.0), (False, -1.0)])
def test_swap_between_resets(rate, is_payer, sign):
    # Floating leg: the floater above less its principal at 2.4 years.
    # Fixed leg: 2.5 every half year, counted back from maturity.
    swap = InterestRateSwap(notional=100.0, fixed_rate=0.05, float_spread=0.0, maturity=2.4,
                            curve=flat_curve(0.05), is_payer=is_payer, current_rate=0.044)

    floating_leg = 101.10 * np.exp(-rate * 0.15) - 100.0 * np.exp(-rate * 2.4)
    fixed_leg = sum(2.5 * np.exp(-rate * t) for t in (0.4, 0.9, 1.4, 1.9, 2.4))

    value = present_value(swap.get_cash_flows(flat_curve(rate)), rate)
    assert np.isclose(value, sign * (floating_leg - fixed_leg))

def test_swap_with_an_odd_number_of_quarters_pays_fixed_at_maturity():
    # 2.25 years left: fixed payments fall at 0.25, 0.75, ... 2.25, not 0.5 ... 2.0
    swap = InterestRateSwap(notional=100.0, fixed_rate=0.05, float_spread=0.0, maturity=2.25,
                            curve=flat_curve(0.05), is_payer=True)

    # On a reset date the floating leg is worth par less the principal
    floating_leg = 100.0 - 100.0 * np.exp(-0.05 * 2.25)
    fixed_leg = sum(2.5 * np.exp(-0.05 * t) for t in (0.25, 0.75, 1.25, 1.75, 2.25))

    assert np.isclose(present_value(swap.get_cash_flows(), 0.05), floating_leg - fixed_leg)

@pytest.mark.parametrize("maturity", [2.0, 2.0 + 1e-10, 2.0 - 1e-10])
def test_rounding_error_in_a_maturity_does_not_add_a_payment(maturity):
    times = payment_times(maturity, per_year=2)

    assert len(times) == 4
    assert np.allclose(times, [0.5, 1.0, 1.5, 2.0])

@pytest.mark.parametrize("build", [
    lambda: FloatingRateNote(notional=100.0, spread=0.0, maturity=2.4, curve=flat_curve(0.05)),
    lambda: InterestRateSwap(notional=100.0, fixed_rate=0.05, float_spread=0.0,
                             maturity=2.4, curve=flat_curve(0.05)),
], ids=["floater", "swap"])
def test_between_resets_the_current_rate_is_required(build):
    # It was fixed in the past, so today's curve cannot supply it
    with pytest.raises(ValueError, match="current_rate"):
        build()

class RecordingSpeed:
    """Remembers the market rate it was asked about."""
    def calculate_cpr(self, contractual_rate, market_rate, fico, burnout):
        self.market_rate = market_rate
        return 0.10

def test_mortgage_market_rate_is_the_10_year_rate_plus_the_spread():
    speed = RecordingSpeed()
    mortgage = RetailMortgage(notional=100.0, rate=0.07, maturity=30.0,
                              prepayment_model=speed, mortgage_spread=0.0225)

    mortgage.get_cash_flows(YieldCurve(tenors=[1.0, 10.0, 30.0], rates=[0.045, 0.049, 0.053]))

    # 4.90% + 2.25%
    assert np.isclose(speed.market_rate, 0.0715)

def test_mortgage_with_a_prepayment_model_needs_a_spread():
    # Without it, borrowers would seem able to refinance at the 10-year curve rate
    with pytest.raises(ValueError, match="mortgage_spread"):
        RetailMortgage(notional=100.0, rate=0.07, maturity=30.0,
                       prepayment_model=FlatSpeed(0.10))

# On a flat curve the margin is the product's own rate, continuously
# compounded, less the curve rate, whatever its cash flows look like
@pytest.mark.parametrize("instrument, expected_margin", [
    (TermDeposit(notional=-100.0, rate=0.03, maturity=2.0), np.log(1.03) - 0.05),
    (FixedRateBond(notional=100.0, rate=0.06, maturity=5.0), 2 * np.log(1.03) - 0.05),
    (NonMaturingDeposit(notional=-100.0, rate=0.01, max_maturity=5.0, decay_rate=0.2),
     12 * np.log(1 + 0.01 / 12) - 0.05),
    (RetailMortgage(notional=100.0, rate=0.07, maturity=30.0,
                    prepayment_model=FlatSpeed(0.10), mortgage_spread=0.02),
     12 * np.log(1 + 0.07 / 12) - 0.05),
    (FloatingRateNote(notional=100.0, spread=0.01, maturity=5.0, curve=flat_curve(0.05)),
     4 * np.log(np.exp(0.05 / 4) + 0.01 / 4) - 0.05),
], ids=lambda value: type(value).__name__)
def test_margin_makes_a_product_worth_its_balance_today(instrument, expected_margin):
    curve = flat_curve(0.05)

    margin = instrument.calibrate_margin(curve)

    assert np.isclose(margin, expected_margin)
    assert np.isclose(instrument.present_value(curve), instrument.notional)

def test_margin_does_not_change_under_a_shock():
    deposit = TermDeposit(notional=-100.0, rate=0.03, maturity=2.0)
    deposit.calibrate_margin(flat_curve(0.05))

    # Worth 100 today, so a 2% rise for 2 years leaves 100 * exp(-0.04)
    assert np.isclose(deposit.present_value(flat_curve(0.07)), -100.0 * np.exp(-0.04))

def test_without_a_margin_a_product_is_discounted_on_the_curve():
    bond = FixedRateBond(notional=100.0, rate=0.05, maturity=2.0)
    expected = present_value(bond.get_cash_flows(), 0.05)

    assert np.isclose(bond.present_value(flat_curve(0.05)), expected)

def test_a_swap_has_no_margin():
    # A swap has no balance to be worth: it stays at market value
    swap = InterestRateSwap(notional=100.0, fixed_rate=0.05, float_spread=0.0,
                            maturity=5.0, curve=flat_curve(0.05))

    with pytest.raises(ValueError, match="swap"):
        swap.calibrate_margin(flat_curve(0.05))
