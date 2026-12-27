from abc import ABC, abstractmethod
import numpy as np
from scipy.optimize import brentq
from src.alm_engine.yield_curve import YieldCurve
from src.behavioral_models.prepayment_model import MortgagePrepaymentModel, cpr_to_smm

def payment_times(maturity: float, per_year: int) -> list[float]:
    """
    Payment times in years, counted back from maturity, so that a payment always
    falls on the maturity date and any short period comes first.
    """
    periods = maturity * per_year
    whole = round(periods)
    if abs(periods - whole) < 1e-6:
        return [k / per_year for k in range(1, whole + 1)]
    count = int(np.ceil(periods))
    return [maturity - (count - k) / per_year for k in range(1, count + 1)]

def check_current_rate(maturity: float, per_year: int, current_rate: float):
    """Between reset dates the current rate was fixed in the past, so it must be given."""
    times = payment_times(maturity, per_year)
    if times and current_rate is None and abs(times[0] - 1.0 / per_year) > 1e-6:
        raise ValueError("Between reset dates, current_rate is required: it was fixed "
                         "in the past, so today's curve cannot supply it.")

def quarterly_floating_rates(times: list[float], own_curve: YieldCurve,
                             active_curve: YieldCurve, current_rate: float) -> list[float]:
    """
    The rate earned over each quarter (not annualised), before any spread.

    The first was fixed before any shock: it is the rate given, or else comes from the
    curve the instrument was built with. The rest are forwards on the active curve.
    """
    rates = []
    for p, t in enumerate(times):
        if p == 0 and current_rate is not None:
            rates.append(current_rate / 4.0)
            continue
        projection_curve = own_curve if p == 0 else active_curve
        t_prev = 0.0 if p == 0 else times[p - 1]
        rates.append(projection_curve.get_discount_factor(t_prev)
                     / projection_curve.get_discount_factor(t) - 1.0)
    return rates

class Instrument(ABC):
    """
    Abstract base class for all balance sheet instruments.
    Forces all subclasses to implement the get_cash_flows method.
    """
    def __init__(self, notional: float, rate: float, maturity: float):
        """
        :param notional: The principal amount (positive for assets, negative for liabilities.)
        :param rate: The fixed annual interest rate (e.g., 0.04 for 4%).
        :param maturity: Time to maturity in years.
        """
        self.notional = notional
        self.rate = rate
        self.maturity = maturity
        # Continuous annual margin over the curve. Zero means valued on the curve itself.
        self.discount_margin = 0.0

    @abstractmethod
    def get_cash_flows(self, curve: YieldCurve = None) -> dict[float, float]:
        """
        Returns a dictionary mapping time t (in years) to its respective cash flow amount.

        :param curve: The active (possibly shocked) curve, passed in by ALMEngine.
        Fixed instruments ignore it. Rate-sensitive ones use it to project cash flows.
        """
        pass

    def present_value(self, curve: YieldCurve) -> float:
        """Values the cash flows on the curve plus this product's discount margin."""
        return sum(
            cf * curve.get_discount_factor(t) * np.exp(-self.discount_margin * t)
            for t, cf in self.get_cash_flows(curve).items()
        )

    def calibrate_margin(self, curve: YieldCurve) -> float:
        """
        Sets the discount margin so that the product is worth its balance on this curve.

        Customer rates include a margin over the curve. It is in the cash flows, so it
        must be in the discounting too. Calibrate once, on the curve before any shock:
        the margin then stays the same in every scenario.
        """
        on_curve = {t: cf * curve.get_discount_factor(t)
                    for t, cf in self.get_cash_flows(curve).items()}

        def difference_from_balance(margin):
            value = sum(pv * np.exp(-margin * t) for t, pv in on_curve.items())
            return value / self.notional - 1.0

        self.discount_margin = float(brentq(difference_from_balance, -1.0, 1.0, xtol=1e-14))
        return self.discount_margin

class TermDeposit(Instrument):
    """
    A liability product that pays principal and compounded interest
    in a single bullet payment at maturity.
    """
    def get_cash_flows(self, curve: YieldCurve = None) -> dict[float, float]:
        if self.maturity <= 0:
            return {0.0: self.notional}
        
        # Total payoff at maturity using annual compounding
        payoff = self.notional * ((1 + self.rate) ** self.maturity)
        return {self.maturity: payoff}
    
class RetailMortgage(Instrument):
    """
    An asset product that pays monthly installments, amortising the principal
    down to zero over the maturity of the loan. Prepayments are full redemptions:
    they shrink the pool, and the surviving loans keep to their original schedule.
    """
    def __init__(self, notional: float, rate: float, maturity: float,
                 prepayment_model: MortgagePrepaymentModel = None,
                 fico: int = 700, burnout: int = 0, mortgage_spread: float = None):
        """
        :param fico: The borrower's credit score (affects refinancing efficiency).
        :param burnout: 1 if the borrower has missed previous refi opportunities, 0 otherwise.
        :param mortgage_spread: New mortgage rates less the 10-year curve rate (e.g., 0.02 for 2%).
        Required with a prepayment model: borrowers refinance at mortgage rates, not at the curve.
        """
        if prepayment_model is not None and mortgage_spread is None:
            raise ValueError("A mortgage with a prepayment model needs a mortgage_spread.")
        super().__init__(notional=notional, rate=rate, maturity=maturity)
        self.prepayment_model = prepayment_model
        self.fico = fico
        self.burnout = burnout
        self.mortgage_spread = mortgage_spread

    def get_cash_flows(self, curve: YieldCurve = None) -> dict[float, float]:
        periods = int(round(self.maturity * 12))

        if periods <= 0:
            return {max(self.maturity, 0.0): self.notional}

        # The market rate is the same in every period, so one speed covers them all
        smm = 0.0
        if self.prepayment_model:
            # The rate a borrower could refinance at today
            if curve is not None:
                current_market_rate = curve.get_rate(10.0) + self.mortgage_spread
            else:
                current_market_rate = self.rate

            # ML Injection: Pass the borrower's behavioral profile to the hybrid model
            smm = cpr_to_smm(self.prepayment_model.calculate_cpr(
                contractual_rate=self.rate,
                market_rate=current_market_rate,
                fico=self.fico,
                burnout=self.burnout
            ))

        monthly_rate = self.rate / 12.0
        cash_flows = {}
        remaining_balance = self.notional

        for m in range(1, periods + 1):
            months_left = periods - m + 1
            interest = remaining_balance * monthly_rate

            # Level payment on the loans still in the pool, over the months left
            if monthly_rate == 0.0:
                contractual_principal = remaining_balance / months_left
            else:
                payment = remaining_balance * monthly_rate / (1 - (1 + monthly_rate)**-months_left)
                contractual_principal = payment - interest

            prepayment = (remaining_balance - contractual_principal) * smm

            cash_flows[m / 12] = interest + contractual_principal + prepayment
            remaining_balance -= contractual_principal + prepayment

        return cash_flows
    
class FixedRateBond(Instrument):
    """
    A fixed income instrument paying semi-annual coupons and returning principal at maturity.
    Between coupon dates the next coupon is paid in full, so values include accrued interest.
    """
    def get_cash_flows(self, curve: YieldCurve = None) -> dict[float, float]:
        times = payment_times(self.maturity, per_year=2)
        if not times:
            return {max(self.maturity, 0.0): self.notional}
            
        coupon_payment = self.notional * (self.rate / 2.0)

        cash_flows = {t: coupon_payment for t in times}

        # Final period pays the last coupon plus the principal
        cash_flows[times[-1]] += self.notional

        return cash_flows
        
class FloatingRateNote(Instrument):
    """
    A floating rate note paying a coupon linked to implied forward rate plus a spread.
    """
    def __init__(self, notional: float, spread: float, maturity: float, curve: YieldCurve,
                 current_rate: float = None):
        """
        :param current_rate: The annual rate already fixed for the current quarter, before
        the spread. Required between reset dates. On a reset date it defaults to my curve.
        """
        check_current_rate(maturity, 4, current_rate)
        # I store the spread in the 'rate' attribute of the base class
        super().__init__(notional, spread, maturity)
        self.curve = curve
        self.current_rate = current_rate

    def get_cash_flows(self, curve: YieldCurve = None) -> dict[float, float]:
        # Later coupons reset to the active curve, so they move under a shock
        active_curve = curve if curve is not None else self.curve
        times = payment_times(self.maturity, per_year=4)
        cash_flows = {}
        if not times:
            return {max(self.maturity, 0.0): self.notional}
        
        rates = quarterly_floating_rates(times, self.curve, active_curve, self.current_rate)
        for t, forward_rate_qtr in zip(times, rates):
            # Divide the annualised spread by 4 for the quarterly payment
            quarterly_spread = self.rate / 4.0

            # Quarterly Coupon = Notional * (Quarterly Forward Rate + Quarterly Spread)
            coupon = self.notional * (forward_rate_qtr + quarterly_spread)

            if t == times[-1]:
                cash_flows[t] = coupon + self.notional
            else:
                cash_flows[t] = coupon

        return cash_flows
    
class NonMaturingDeposit(Instrument):
    """
    A liability product with no contractual maturity (e.g. Checking Account).
    Cash flows are monthly, using a behavioural assumption of annual runoff (decay rate)
    up to a maximum modeling horizon.
    """
    def __init__(self, notional: float, rate: float, max_maturity: float, decay_rate: float,
                 beta_model=None, curve: YieldCurve = None):
        """
        :param beta_model: Moves the deposit rate when the 3-month rate moves.
        :param curve: The curve before any shock. Required with a beta model, because
        the betas apply to the change from this curve's 3-month rate.
        """
        if beta_model is not None and curve is None:
            raise ValueError("A deposit with a beta model needs a curve.")
        # Interpret max_maturity as the modeling horizon (e.g., cut off after 10 years)
        super().__init__(notional, rate, max_maturity)
        self.decay_rate = decay_rate
        self.beta_model = beta_model
        self.curve = curve
    
    def get_cash_flows(self, curve: YieldCurve = None) -> dict[float, float]:
        periods = int(round(self.maturity * 12))
        cash_flows = {}

        if self.beta_model is not None:
            # The betas apply to the move from my own curve to the active one,
            # so with no shock the deposit rate does not change
            active_curve = curve if curve is not None else self.curve
            active_rate = self.beta_model.calculate_deposit_rate(
                base_deposit_rate=self.rate,
                base_market_rate=self.curve.get_rate(0.25),
                current_market_rate=active_curve.get_rate(0.25)
            )
        else:
            active_rate = self.rate

        if periods <= 0:
            return {max(self.maturity, 0.0): self.notional}

        # The monthly runoff that compounds to the annual decay rate
        monthly_decay = cpr_to_smm(self.decay_rate)
        remaining_balance = self.notional

        for m in range(1, periods + 1):
            # Calculate interest paid on the remaining balance
            interest_payment = remaining_balance * active_rate / 12.0

            # Calculate the principal runoff for this period
            if m == periods:
                # At the end of the modeling horizon, all remaining balances run off
                principal_runoff = remaining_balance
            else:
                principal_runoff = remaining_balance * monthly_decay

            # Total cash flow is the runoff plus interest
            cash_flows[m / 12] = principal_runoff + interest_payment

            # Reduce the balance for the next period
            remaining_balance -= principal_runoff
        
        return cash_flows
    
class InterestRateSwap(Instrument):
    """
    An Interest Rate Swap (IRS) exchanging fixed rate payments for floating rate payments.
    Crucially, standard IRS do NOT exchange principal at maturity.
    """
    def __init__(self, notional: float, fixed_rate: float, float_spread: float,
                 maturity: float, curve: YieldCurve, is_payer: bool = True,
                 current_rate: float = None):
        """
        :param current_rate: The annual floating rate already fixed for the current quarter,
        before the spread. Required between reset dates. On a reset date it defaults to my curve.
        """
        check_current_rate(maturity, 4, current_rate)
        # I store the fixed rate in the base class 'rate' attribute
        super().__init__(notional, fixed_rate, maturity)
        self.float_spread = float_spread
        self.curve = curve
        self.current_rate = current_rate
        self.is_payer = is_payer # True = Pay Fixed/Rec Float. False = Rec Fixed/Pay Float

    def calibrate_margin(self, curve: YieldCurve) -> float:
        raise ValueError("A swap has no balance, so it has no margin: value it on the curve.")

    def get_cash_flows(self, curve: YieldCurve = None) -> dict[float, float]:
        # Later floating payments reset to the active curve, so they move under a shock
        active_curve = curve if curve is not None else self.curve
        # Step through time in quarters (the highest frequency leg)
        times = payment_times(self.maturity, per_year=4)
        cash_flows = {}

        rates = quarterly_floating_rates(times, self.curve, active_curve, self.current_rate)
        for p, (t, forward_rate_qtr) in enumerate(zip(times, rates)):
            # 1. Floating Leg (Quarterly)
            quarterly_spread = self.float_spread / 4.0
            float_cf = self.notional * (forward_rate_qtr + quarterly_spread)

            # 2. Fixed Leg (Semi-annual - every second quarter, counted back from maturity)
            fixed_cf = 0.0
            is_semi_annual_date = ((len(times) - 1 - p) % 2 == 0)
            if is_semi_annual_date:
                fixed_cf = self.notional * (self.rate / 2.0)

            # 3. Netting
            if self.is_payer:
                # Pay Fixed(negative), Receive Float(positive)
                net_cf = float_cf - fixed_cf
            else:
                # Receive Fixed (positive), Pay Float (negative)
                net_cf = fixed_cf - float_cf
            
            cash_flows[t] = net_cf
        
        return cash_flows
    
class RepurchaseAgreement(Instrument):
    """
    A short-term secured borrowing/lending instrument (Repo / Reverse Repo).
    Utilises simple money-market interest rather than compounded interest.
    """
    def __init__(self, notional: float, rate: float, maturity: float, collateral_id: str = "GENERIC_BOND"):
        super().__init__(notional, rate, maturity)
        self.collateral_id = collateral_id

    def get_cash_flows(self, curve: YieldCurve = None) -> dict[float, float]:
        if self.maturity <= 0:
            return {0.0: self.notional}
        
        # Money market simple interest formulation
        # e.g., Notional * (1 + rate * (days/365))
        payoff = self.notional * (1.0 + (self.rate * self.maturity))

        return {self.maturity: payoff}
    
class RevolvingCredit(Instrument):
    """
    A retail or corporate revolving credit facility (e.g Credit Card) with 
    behavioural repayment and drawdown assumptions over a modeling horizon.
    """
    def __init__(self, drawn_amount: float, limit: float, rate: float,
                 max_maturity: float, repayment_rate: float, drawdown_rate: float):
        # The drawn amount acts as the initial notional for the base class
        super().__init__(drawn_amount, rate, max_maturity)
        self.limit = limit
        self.repayment_rate = repayment_rate
        self.drawdown_rate = drawdown_rate
    
    def get_cash_flows(self, curve: YieldCurve = None) -> dict[float, float]:
        periods = int(np.floor(self.maturity))
        cash_flows = {}

        if periods <= 0:
            return {self.maturity: self.notional}
        
        current_drawn = self.notional

        for t in range(1, periods +1):
            # 1. Interest paid by the customer on the drawn balance
            interest_cf = current_drawn * self.rate

            if t == periods:
                # At the end of the modeling horizon, I assume the remaining balance is paid off
                principal_cf = current_drawn
                new_drawdowns = 0.0
            else:
                # 2. Principal repaid behaviourally
                principal_cf = current_drawn * self.repayment_rate

                # 3. New drawdowns on the undrawn portion
                undrawn = max(self.limit - current_drawn, 0.0)
                new_drawdowns = undrawn * self.drawdown_rate

            # Net Cash Flow = Interest Received + Principal Repaid - New Money Lent
            cash_flows[float(t)] = interest_cf + principal_cf - new_drawdowns

            # Update the drawn balance for the new period
            current_drawn = current_drawn - principal_cf + new_drawdowns

        return cash_flows 
     
