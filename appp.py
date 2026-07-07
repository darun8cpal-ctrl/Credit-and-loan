import streamlit as st
import pandas as pd
import numpy as np

REQUIRED_COLS = ['borrower_id', 'loan_amount', 'pd']
OPTIONAL_COLS = ['lgd'] 
DEFAULT_LGD = 0.45       


class DataValidationError(Exception):
    """Raised when the uploaded portfolio can't be safely processed."""
    pass


class RiskGovernanceEngine:
    def __init__(self, portfolio_df: pd.DataFrame, default_lgd: float = DEFAULT_LGD):
        df = portfolio_df.copy()
        df.columns = [str(c).strip().lower() for c in df.columns]

        
        if not set(REQUIRED_COLS).issubset(df.columns):
            df.columns = df.iloc[0]
            df = df[1:].reset_index(drop=True)
            df.columns = [str(c).strip().lower() for c in df.columns]

        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise DataValidationError(
                f"Missing required column(s): {', '.join(missing)}. "
                f"Expected at least: {', '.join(REQUIRED_COLS)}."
            )

        cols_to_keep = REQUIRED_COLS + [c for c in OPTIONAL_COLS if c in df.columns]
        self.portfolio = df[cols_to_keep].copy()

        # Add LGD if the file didn't supply it, and flag that assumption.
        self.lgd_defaulted = 'lgd' not in self.portfolio.columns
        if self.lgd_defaulted:
            self.portfolio['lgd'] = default_lgd

        # Convert numeric fields; track which rows fail to parse rather than
        # silently zeroing them out.
        numeric_cols = ['loan_amount', 'pd', 'lgd']
        pre_na = self.portfolio[numeric_cols].isna()
        for col in numeric_cols:
            self.portfolio[col] = pd.to_numeric(self.portfolio[col], errors='coerce')
        post_na = self.portfolio[numeric_cols].isna()

        # Rows that became NaN only because of the conversion (i.e. malformed,
        # not originally blank) are "corrupted" data, not missing data.
        newly_bad = (post_na & ~pre_na).any(axis=1)
        originally_blank = pre_na.any(axis=1)

        self.bad_rows = self.portfolio[newly_bad].copy()
        self.blank_rows = self.portfolio[originally_blank & ~newly_bad].copy()

        # Drop any row we can't compute on (bad or blank) instead of treating
        # it as zero-risk/zero-exposure.
        self.dropped_rows = pd.concat([self.bad_rows, self.blank_rows])
        self.portfolio = self.portfolio.dropna(subset=numeric_cols).reset_index(drop=True)

        # Sanity-check ranges. PD/LGD should be decimals in [0, 1]; loan_amount
        # should be non-negative. Flag rather than silently clip on load,
        # since e.g. a PD of "5" probably means 5% entered wrong, not 500%.
        self.out_of_range_rows = self.portfolio[
            (self.portfolio['pd'] < 0) | (self.portfolio['pd'] > 1) |
            (self.portfolio['lgd'] < 0) | (self.portfolio['lgd'] > 1) |
            (self.portfolio['loan_amount'] < 0)
        ].copy()
        self.portfolio = self.portfolio.drop(self.out_of_range_rows.index).reset_index(drop=True)

        if self.portfolio.empty:
            raise DataValidationError(
                "No valid rows remained after validation. Check that pd and lgd "
                "are decimals between 0 and 1, and loan_amount is non-negative."
            )

    def apply_shock(self, vector_name: str, intensity_pct: float):
        """
        intensity_pct is a single, consistently-scaled stress input in [0, 100],
        representing 'percent additional stress' regardless of scenario:

        - market_contraction: multiplicative PD shock -> pd *= (1 + intensity/100)
        - liquidity_crunch:   multiplicative PD shock, applied to LGD instead
                              (funding stress mainly hurts recovery, not default
                              probability directly) -> lgd *= (1 + intensity/100)
        - credit_downgrade:   additive PD shock, scaled by intensity
                              -> pd += (intensity/100) * 0.10  (up to +10 points
                              of PD at full 100% intensity)
        """
        pd_col = self.portfolio['pd']
        lgd_col = self.portfolio['lgd']

        if vector_name == 'market_contraction':
            self.portfolio['pd'] = pd_col * (1 + intensity_pct / 100)
        elif vector_name == 'liquidity_crunch':
            self.portfolio['lgd'] = lgd_col * (1 + intensity_pct / 100)
        elif vector_name == 'credit_downgrade':
            self.portfolio['pd'] = pd_col + (intensity_pct / 100) * 0.10
        else:
            raise ValueError(f"Unknown shock vector: {vector_name}")

        self.portfolio['pd'] = self.portfolio['pd'].clip(upper=1.0)
        self.portfolio['lgd'] = self.portfolio['lgd'].clip(upper=1.0)
        return self.portfolio

    def calculate_expected_loss(self):
        """EL = EAD * PD * LGD. This is Expected Loss, not regulatory RWA
        (Basel RWA uses a supervisory risk-weight function, not a flat
        PD*LGD multiply) — labeled accordingly in the UI."""
        self.portfolio['expected_loss'] = (
            self.portfolio['loan_amount'] * self.portfolio['pd'] * self.portfolio['lgd']
        )
        return self.portfolio['expected_loss'].sum()

    def calculate_risk_adjusted_rate(self, base_rate=0.08, risk_premium_factor=0.5):
        self.portfolio['interest_rate'] = base_rate + (self.portfolio['pd'] * risk_premium_factor)
        return self.portfolio[['borrower_id', 'interest_rate']]


st.set_page_config(page_title="Bank Governance Engine", layout="wide")
st.title("Bank Risk Governance Engine")
st.write(
    "Upload your MSME portfolio data (CSV) to analyze expected loss and "
    "risk-adjusted pricing under stress scenarios."
)

st.sidebar.header("Stress Test Controls")
uploaded_file = st.sidebar.file_uploader("Upload your Portfolio CSV", type="csv")

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Couldn't read this file as CSV: {e}")
        st.stop()

    try:
        engine = RiskGovernanceEngine(df)
    except DataValidationError as e:
        st.error(str(e))
        st.stop()

    st.subheader("Portfolio Data Preview")
    st.write(df.head())

    if engine.lgd_defaulted:
        st.warning(
            f"No 'lgd' column found in the upload — defaulted every row to "
            f"{DEFAULT_LGD:.0%} LGD. Add an 'lgd' column to your CSV to use "
            f"borrower-specific recovery assumptions instead."
        )

    n_dropped = len(engine.dropped_rows) + len(engine.out_of_range_rows)
    if n_dropped:
        st.warning(
            f"{n_dropped} row(s) were excluded from the analysis: "
            f"{len(engine.dropped_rows)} had missing/unparseable numeric fields, "
            f"{len(engine.out_of_range_rows)} had pd/lgd outside [0,1] or a "
            f"negative loan_amount. These are shown below rather than silently "
            f"treated as zero-risk."
        )
        with st.expander("View excluded rows"):
            if not engine.dropped_rows.empty:
                st.write("Missing / unparseable:")
                st.write(engine.dropped_rows)
            if not engine.out_of_range_rows.empty:
                st.write("Out of valid range:")
                st.write(engine.out_of_range_rows)

    shock_type = st.sidebar.selectbox(
        "Select Scenario",
        ['market_contraction', 'liquidity_crunch', 'credit_downgrade'],
    )
    intensity = st.sidebar.slider(
        "Stress Intensity (%)", min_value=0, max_value=100, value=20,
        help=(
            "0 = no added stress, 100 = maximum stress for the selected "
            "scenario. Meaning is consistent across scenarios: market_contraction "
            "and liquidity_crunch scale PD/LGD multiplicatively by this percentage; "
            "credit_downgrade adds up to 10 PD points at 100%."
        ),
    )

    if st.sidebar.button("Run Simulation"):
        engine.apply_shock(shock_type, intensity)
        expected_loss = engine.calculate_expected_loss()
        rates = engine.calculate_risk_adjusted_rate()

        st.success(f"Simulation Complete: {shock_type.replace('_', ' ').title()} at {intensity}% intensity")
        st.metric("Total Expected Loss (EAD x PD x LGD)", f"₹{expected_loss:,.2f}")
        st.caption(
            "This is Expected Loss, not regulatory RWA. Basel RWA requires the "
            "supervisory risk-weight formula, not a flat PD×LGD multiply."
        )

        st.subheader("Risk-Adjusted Pricing Results")
        st.write(rates)
else:
    st.info(
        "Please upload a CSV file containing at minimum: borrower_id, loan_amount, "
        "and pd (as a decimal, e.g. 0.05 for 5%). An optional lgd column (also as "
        f"a decimal) can be included; if omitted, {DEFAULT_LGD:.0%} is assumed for all rows."
    )