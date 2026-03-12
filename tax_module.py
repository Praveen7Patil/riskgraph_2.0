"""
╔══════════════════════════════════════════════════════════════════════╗
║  RiskGraph 2.0 — Indian Tax Calculator Engine FY 2025-26            ║
║  Capital Gains & Slab Rate Computations                             ║
║                                                                     ║
║  Author: RiskGraph Research Team                                    ║
║  License: MIT                                                       ║
╚══════════════════════════════════════════════════════════════════════╝
"""

# NEW REGIME SLABS FY 2025-26
NEW_REGIME = [
    (0, 400000, 0.00),
    (400000, 800000, 0.05),
    (800000, 1200000, 0.10),
    (1200000, 1600000, 0.15),
    (1600000, 2000000, 0.20),
    (2000000, 2400000, 0.25),
    (2400000, float('inf'), 0.30),
]
STANDARD_DEDUCTION_NEW = 75000
REBATE_87A_NEW_LIMIT = 1200000  # Full rebate if taxable income <= 12L
REBATE_87A_NEW_AMOUNT = "full"  # Entire tax is rebated

# OLD REGIME SLABS
OLD_REGIME = [
    (0, 250000, 0.00),          # Assuming < 60 years old for simplicity
    (250000, 500000, 0.05),
    (500000, 1000000, 0.20),
    (1000000, float('inf'), 0.30),
]
STANDARD_DEDUCTION_OLD = 50000
REBATE_87A_OLD_LIMIT = 500000
REBATE_87A_OLD_AMOUNT = 12500

# CAPITAL GAINS
STCG_EQUITY_RATE = 0.20       # Post Budget 2024
LTCG_EQUITY_RATE = 0.125      # Post Budget 2024
LTCG_EQUITY_EXEMPTION = 125000

# SURCHARGE on income tax
def get_surcharge(income, tax):
    if income > 50000000:   return tax * 0.25   # > 5 Cr
    elif income > 20000000: return tax * 0.25   # > 2 Cr (use 25% for new regime)
    elif income > 10000000: return tax * 0.15   # > 1 Cr
    elif income > 5000000:  return tax * 0.10   # > 50L
    return 0

CESS_RATE = 0.04  # Health & Education Cess on (tax + surcharge)


def compute_tax(income_dict, regime, age, deductions_dict, capital_gains_dict):
    """
    Returns dict with detailed tax breakdown.
    """
    # 1. Gross Income (Slab part)
    # Savings account interest up to 10k is exempt in Old Regime under 80TTA
    interest_income = income_dict.get("interest", 0)
    if regime == "Old Regime" and interest_income > 0:
        exemption = min(10000, interest_income)
        deductions_dict["80TTA"] = exemption  # Implicitly add to deductions

    # Rental standard deduction 30%
    gross_rent = income_dict.get("rental", 0)
    rental_income = gross_rent * 0.70

    gross_income_slab = (
        income_dict.get("salary", 0) + 
        income_dict.get("freelance", 0) + 
        interest_income + 
        rental_income
    )

    # Capital Gains specific incomes
    stcg_eq = capital_gains_dict.get("stcg_equity", 0)
    ltcg_eq = capital_gains_dict.get("ltcg_equity", 0)
    
    stcg_gold_re = capital_gains_dict.get("stcg_gold_re", 0)
    ltcg_gold_re = capital_gains_dict.get("ltcg_gold_re", 0)

    # STCG on gold/property is taxed at slab rates
    gross_income_slab += stcg_gold_re

    total_gross_income = gross_income_slab + stcg_eq + ltcg_eq + ltcg_gold_re

    # 2. Deductions
    std_deduction = STANDARD_DEDUCTION_NEW if regime == "New Regime" else STANDARD_DEDUCTION_OLD
    
    total_deductions = 0
    if regime == "Old Regime":
        # HRA
        total_deductions += deductions_dict.get("hra", 0)
        # 80C
        total_deductions += min(150000, deductions_dict.get("80c", 0))
        # 80D
        total_deductions += deductions_dict.get("80d", 0)
        # 80CCD(1B)
        total_deductions += min(50000, deductions_dict.get("nps", 0))
        # Section 24b (Home Loan Interest)
        total_deductions += min(200000, deductions_dict.get("home_loan_interest", 0))
        # 80TTA
        total_deductions += deductions_dict.get("80TTA", 0)

    # 3. Taxable Slab Income
    taxable_income = max(0, gross_income_slab - std_deduction - total_deductions)

    # Adjust Old Regime slabs for seniors
    slabs = OLD_REGIME.copy()
    if regime == "Old Regime":
        if age >= 80:
            slabs[0] = (0, 500000, 0.0)
            slabs[1] = (500000, 500000, 0.0) # Effectively skipping
        elif age >= 60:
            slabs[0] = (0, 300000, 0.0)
            slabs[1] = (300000, 500000, 0.05)
    else:
        slabs = NEW_REGIME

    # 4. Compute Slab Tax
    income_tax = 0.0
    for lower, upper, rate in slabs:
        if taxable_income > lower:
            taxable_amount = min(taxable_income, upper) - lower
            income_tax += taxable_amount * rate

    # 5. Compute Capital Gains Tax
    stcg_tax = stcg_eq * STCG_EQUITY_RATE

    ltcg_eq_taxable = max(0, ltcg_eq - LTCG_EQUITY_EXEMPTION)
    ltcg_tax = ltcg_eq_taxable * LTCG_EQUITY_RATE

    other_cg_tax = ltcg_gold_re * LTCG_EQUITY_RATE  # typically 12.5% now for long term gold/RE

    cg_tax = stcg_tax + ltcg_tax + other_cg_tax

    # 6. Rebate 87A
    # Rebate applies to slab + STCG + LTCG depending on total income
    total_taxable_for_rebate = taxable_income + stcg_eq + ltcg_eq + ltcg_gold_re
    base_tax = income_tax + cg_tax
    rebate = 0.0

    if regime == "New Regime" and total_taxable_for_rebate <= REBATE_87A_NEW_LIMIT:
        rebate = base_tax
    elif regime == "Old Regime" and total_taxable_for_rebate <= REBATE_87A_OLD_LIMIT:
        rebate = min(base_tax, REBATE_87A_OLD_AMOUNT)

    tax_after_rebate = max(0, base_tax - rebate)

    # 7. Surcharge & Cess
    surcharge = get_surcharge(total_gross_income, tax_after_rebate)
    cess = (tax_after_rebate + surcharge) * CESS_RATE

    total_tax = tax_after_rebate + surcharge + cess
    
    effective_rate = (total_tax / total_gross_income * 100) if total_gross_income > 0 else 0.0

    return {
        "gross_income": total_gross_income,
        "standard_deduction": std_deduction,
        "total_deductions": total_deductions,
        "taxable_income": taxable_income,
        "income_tax": income_tax,
        "stcg_tax": stcg_tax,
        "ltcg_tax": ltcg_tax,
        "other_cg_tax": other_cg_tax,
        "cg_tax": cg_tax,
        "surcharge": surcharge,
        "cess": cess,
        "total_tax": total_tax,
        "effective_rate": effective_rate,
        "rebate_87a": rebate
    }
