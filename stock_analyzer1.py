# Stock Market Analyzer Dashboard (Stable Version)
# Run: streamlit run stock_dashboard.py

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

st.set_page_config(page_title="Stock Market Analyzer", page_icon="📈", layout="wide")

# -------- Helpers --------
@st.cache_data(show_spinner=False, ttl=3600)
def load_data(ticker: str, period: str) -> pd.DataFrame:
    """Download daily adjusted OHLCV from Yahoo Finance."""
    try:
        df = yf.download(
            tickers=ticker,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        # Keep standard columns only if present
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[cols].dropna()
        return df
    except Exception:
        return pd.DataFrame()

def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = (delta.where(delta > 0, 0.0)).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(period).mean()
    rs = gain / (loss + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))

def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    macd_hist = macd - macd_signal
    return macd, macd_signal, macd_hist

def cagr_from_equity(equity: pd.Series) -> float:
    if equity.empty:
        return np.nan
    days = len(equity)  # trading days
    years = max(days / 252.0, 1e-9)
    ending = float(equity.iloc[-1])
    return ending ** (1.0 / years) - 1.0

def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return np.nan
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    return float(dd.min())

# -------- Sidebar --------
st.sidebar.header("Settings")
ticker = st.sidebar.text_input("Stock ticker", value="AAPL").upper().strip()
period = st.sidebar.selectbox("History period (daily)", ["1y", "2y", "5y", "10y", "max"], index=1)
threshold = st.sidebar.slider("Prob. threshold (go long ≥)", 0.50, 0.70, 0.55, 0.01)
test_size = st.sidebar.slider("Test split (last % of data)", 20, 40, 30, 1)
min_rows_needed = 200  # to ensure enough data after rolling windows

st.title("📈 Stock Market Analyzer (AI + Backtest)")

# -------- Data --------
with st.spinner("Downloading data..."):
    df = load_data(ticker, period)

if df.empty:
    st.error("No data returned. Try a different ticker or period.")
    st.stop()

st.caption(f"Rows: {len(df)}")
st.dataframe(df.tail(10), use_container_width=True)

# -------- Features --------
feat = df.copy()
feat["ret"] = feat["Close"].pct_change()
feat["sma_10"] = feat["Close"].rolling(10).mean()
feat["sma_50"] = feat["Close"].rolling(50).mean()
feat["sma_ratio"] = feat["sma_10"] / (feat["sma_50"] + 1e-12)
feat["rsi_14"] = compute_rsi(feat["Close"], 14)
macd, macd_sig, macd_hist = compute_macd(feat["Close"])
feat["macd"] = macd
feat["macd_signal"] = macd_sig
feat["macd_hist"] = macd_hist

# Target: next-day up (classification)
feat["ret_fwd_1"] = feat["Close"].pct_change().shift(-1)
feat["target_up"] = (feat["ret_fwd_1"] > 0).astype(int)

feat = feat.dropna().copy()

if len(feat) < min_rows_needed:
    st.warning(
        f"Not enough rows after feature creation (got {len(feat)}, need ≥ {min_rows_needed}). "
        "Pick a longer period (e.g., 5y or 10y)."
    )
    st.stop()

FEATURES = ["ret", "sma_ratio", "rsi_14", "macd", "macd_signal", "macd_hist"]
X = feat[FEATURES].values
y = feat["target_up"].values

# -------- Time-based split --------
split_idx = int(len(feat) * (1 - test_size / 100.0))
if split_idx <= 50 or split_idx >= len(feat) - 10:
    st.error("Invalid split. Adjust the test split percentage.")
    st.stop()

X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]
dates_train, dates_test = feat.index[:split_idx], feat.index[split_idx:]
ret_test = feat["ret"].iloc[split_idx:]

# -------- Scale + Model --------
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

clf = RandomForestClassifier(
    n_estimators=400,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
clf.fit(X_train_s, y_train)

proba_test = clf.predict_proba(X_test_s)[:, 1]
pred_test = (proba_test >= 0.50).astype(int)  # for classification metrics we use 0.5

# -------- Metrics --------
acc = accuracy_score(y_test, pred_test)
prec = precision_score(y_test, pred_test, zero_division=0)
rec = recall_score(y_test, pred_test, zero_division=0)
try:
    auc = roc_auc_score(y_test, proba_test)
except Exception:
    auc = float("nan")

st.subheader("Model performance")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{acc*100:.2f}%")
col2.metric("Precision", f"{prec*100:.2f}%")
col3.metric("Recall", f"{rec*100:.2f}%")
col4.metric("ROC-AUC", f"{auc:.3f}" if np.isfinite(auc) else "N/A")

# -------- Probabilities + Signal --------
pred_df = pd.DataFrame({
    "Date": dates_test,
    "Prob_Up": proba_test,
    "Pred_Up@0.50": pred_test,
    "Actual_Up": y_test
}).set_index("Date")

st.subheader("Predicted probability of next-day UP")
st.line_chart(pred_df["Prob_Up"])

st.subheader("Recent predictions")
st.dataframe(pred_df.tail(20), use_container_width=True)

# -------- Strategy Backtest (long-or-cash) --------
st.subheader("Backtest: AI Strategy vs Buy & Hold")

# use user threshold to form trading signal
signal = (proba_test >= threshold).astype(int)
# enter next day (shift by 1)
strategy_ret = pd.Series(signal, index=dates_test).shift(1).fillna(0).values * ret_test.values

eq_ai = pd.Series((1 + pd.Series(strategy_ret, index=dates_test)).cumprod(), index=dates_test, name="AI Strategy")
eq_bh = pd.Series((1 + ret_test).cumprod(), index=dates_test, name="Buy & Hold")

equity_df = pd.concat([eq_ai, eq_bh], axis=1)
st.line_chart(equity_df)

cagr_ai = cagr_from_equity(eq_ai)
cagr_bh = cagr_from_equity(eq_bh)
mdd_ai = max_drawdown(eq_ai)
mdd_bh = max_drawdown(eq_bh)

colA, colB = st.columns(2)
with colA:
    st.metric("AI Strategy CAGR", f"{cagr_ai:.2%}" if np.isfinite(cagr_ai) else "N/A")
    st.metric("AI Strategy Max Drawdown", f"{mdd_ai:.2%}" if np.isfinite(mdd_ai) else "N/A")
with colB:
    st.metric("Buy & Hold CAGR", f"{cagr_bh:.2%}" if np.isfinite(cagr_bh) else "N/A")
    st.metric("Buy & Hold Max Drawdown", f"{mdd_bh:.2%}" if np.isfinite(mdd_bh) else "N/A")

# -------- Simple next-day suggestion (using threshold) --------
try:
    last_prob = float(pred_df["Prob_Up"].iloc[-1])
    if last_prob >= threshold:
        st.success(f"AI Suggestion: BUY (Prob up {last_prob:.2f} ≥ threshold {threshold:.2f})")
    else:
        st.error(f"AI Suggestion: SELL/CASH (Prob up {last_prob:.2f} < threshold {threshold:.2f})")
except Exception:
    st.info("Suggestion unavailable for the selected range.")
