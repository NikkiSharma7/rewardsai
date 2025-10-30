# -*- coding: utf-8 -*-
"""
AI Spending Insights Assistant — Clean Fixed Build
- Catalog-driven offers (reads offers_catalog.txt/.csv; auto-detect delimiter)
- Eligibility via catalog fields/expressions
- Schema auto-map, merchant normalization, forecasting (optional SARIMAX),
  probability & projected spend, cumulative analytics, card/merchant scoping.
"""
from __future__ import annotations
import os, re, difflib, warnings, math, unicodedata
from datetime import date, datetime, timedelta
from calendar import monthrange
from typing import Optional, Tuple, Literal, List, Dict

import numpy as np
import pandas as pd
from pandas.api.types import is_categorical_dtype
import streamlit as st
from dotenv import load_dotenv

# Optional viz
try:
    import altair as alt
except Exception:
    alt = None

# Optional forecasting
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except Exception:
        SARIMAX = None

load_dotenv(override=True)

TODAY = date.today()
FORECAST_SEASONAL_PERIOD = 7
BACKTEST_DAYS = 28

st.set_page_config(page_title="AI Assistant", page_icon="💳")

st.markdown(
    """
## 💳 Welcome to Citibank Rewards and Loyalty Chatbot
    """,
    unsafe_allow_html=True
)
st.markdown("""""", unsafe_allow_html=True)

# Sidebar toggles
try:
    simple_mode = st.sidebar.toggle("Simple forecast response", value=True)
    debug_mode = st.sidebar.toggle("Show debug info", value=False)
except Exception:
    simple_mode = True
    debug_mode = False

st.session_state["simple_forecast_ui"] = simple_mode

if "messages" not in st.session_state:
    st.session_state["messages"] = [{"role": "assistant", "type": "text", "content": "How can I help you ?"}]

def add_assistant_text(text: str) -> None:
    st.session_state["messages"].append({"role": "assistant", "type": "text", "content": text})

def add_assistant_df(df: pd.DataFrame, caption: Optional[str] = None) -> None:
    df = df.copy()
    df.index = range(1, len(df) + 1)
    st.session_state["messages"].append({
        "role": "assistant", "type": "dataframe",
        "columns": list(df.columns), "data": df.to_dict("records"),
        "caption": caption
    })

def add_assistant_chart(df: pd.DataFrame, chart_type="bar", caption=None):
    st.session_state["messages"].append({
        "role": "assistant", "type": "chart", "chart_type": chart_type,
        "columns": list(df.columns), "data": df.to_dict("records"),
        "caption": caption
    })

# === Minimal intent helpers & NA responder (non-breaking) ===
import re
def is_list_intent(ql: str) -> bool:
    return bool(re.search(
        r"\b(?:transaction\s+list\|list\s+of\s+transactions\|show\s+transactions\|display\s+transactions)\b".replace("|","|"),
        ql
    ))

def is_count_intent(ql: str) -> bool:
    return bool(re.search(r"\b(?:how many|count|number of)\b.*\btransactions?\b", ql))

def respond_not_available(entity: str | None = None, what: str = "data") -> None:
    msg = f"{(entity or 'requested')} {what} not available"
    st.write(msg)
    add_assistant_text(msg)

# ---------- Data ingest (UNIVERSAL) ----------
file = st.file_uploader(
    "Upload CSV/XLS/XLSX/XLSM/XLSB — we’ll auto-detect the key columns (account, date, merchant, amount, MCC if any)",
    type=["csv", "xls", "xlsx", "xlsm", "xlsb"]
)

def _read_any(source):
    name = getattr(source, "name", str(source))
    ext = os.path.splitext(name)[1][1:].lower()
    if ext == "csv":
        return pd.read_csv(source)
    if ext in {"xls", "xlsx", "xlsm", "xlsb"}:
        return pd.read_excel(source)
    raise ValueError(f"Unsupported file: {ext}")

# ---------- Schema inference helpers ----------
_CANON = ["account_number","transaction_date","mcc_code","merchant_name","transaction_amount"]
_SYN = {
    "account_number": [
        "account_number","accountno","account_no","acct","acct_id","accountid","account_id","acc_no",
        "customer_id","cust_id","custid","user_id","userid","subscriber_id","subscriberid",
        "account","card_id","cardid","card_number","card_number_masked","cardnumber","wallet_id","walletid"
    ],
    "transaction_date": [
        "transaction_date","transaction_datetime","txn_date","txn_datetime","date","datetime",
        "timestamp","posted_date","posting_date","event_time","purchase_date","created_at","time","order_date"
    ],
    "merchant_name": ["merchant_name","merchant","merchantname","vendor","store","brand","payee","biller","partner","counterparty"],
    "mcc_code": ["mcc","mcc_code","merchant_category","merchant_category_code","mcccode"],
    "transaction_amount": [
        "transaction_amount","txn_amount","txn_amount_in_inr","amount_in_inr","amount","amt","value",
        "sale_amount","gross_amount","net_amount","total_amount","price","fare","charge","bill_amount","paid_amount"
    ],
    "card_name": ["card_name","card","cardname","product","product_name"],
    # for synthesis if amount missing
    "debit": ["debit","debit_amount","withdrawal","dr","spent","purchase_amount"],
    "credit": ["credit","credit_amount","deposit","cr","received_amount","refund_amount"]
}

def _norm_colname(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).strip().lower())

def _best_match(cols: List[str], candidates: List[str]) -> Optional[str]:
    """Try exact normalized matches, startswith/contains, then fuzzy."""
    norm_map = {c: _norm_colname(c) for c in cols}
    norms = list(norm_map.values())
    cand_norm = [_norm_colname(c) for c in candidates]
    # Exact normalized
    for cn in cand_norm:
        if cn in norms:
            return cols[norms.index(cn)]
    # Startswith/contains heuristic
    for cn in cand_norm:
        for i, nm in enumerate(norms):
            if nm.startswith(cn) or cn.startswith(nm):
                return cols[i]
    for cn in cand_norm:
        for i, nm in enumerate(norms):
            if cn in nm or nm in cn:
                return cols[i]
    # Fuzzy on tokens
    for cn in cand_norm:
        m = difflib.get_close_matches(cn, norms, n=1, cutoff=0.86)
        if m:
            return cols[norms.index(m[0])]
    return None

def infer_schema(frame: pd.DataFrame) -> Dict[str, Optional[str]]:
    cols = list(frame.columns)
    mapping = {
        "account_number": _best_match(cols, _SYN["account_number"]),
        "transaction_date": _best_match(cols, _SYN["transaction_date"]),
        "merchant_name": _best_match(cols, _SYN["merchant_name"]),
        "mcc_code": _best_match(cols, _SYN["mcc_code"]),
        "transaction_amount": _best_match(cols, _SYN["transaction_amount"]),
        "_status": _best_match(cols, ["status","txn_status","state","result"])
    }
    # If amount not found, try synthesize from debit/credit
    if mapping["transaction_amount"] is None:
        debit_col = _best_match(cols, _SYN["debit"])
        credit_col = _best_match(cols, _SYN["credit"])
        if debit_col or credit_col:
            mapping["_debit"] = debit_col
            mapping["_credit"] = credit_col
        else:
            mapping["_debit"] = None
            mapping["_credit"] = None
    return mapping

def _synthesize_amount(df: pd.DataFrame, debit_col: Optional[str], credit_col: Optional[str]) -> pd.Series:
    if debit_col is None and credit_col is None:
        return pd.Series([np.nan]*len(df), index=df.index, dtype="float64")
    deb = pd.to_numeric(df[debit_col], errors="coerce") if debit_col in df.columns else 0.0
    cre = pd.to_numeric(df[credit_col], errors="coerce") if credit_col in df.columns else 0.0
    # Conventional: outflow positive -> debit minus credit
    amt = pd.Series(deb, index=df.index).fillna(0.0) - pd.Series(cre, index=df.index).fillna(0.0)
    return amt

def _apply_mapping(raw: pd.DataFrame, map_choice: Dict[str, Optional[str]], status_filter: Optional[str] = None) -> pd.DataFrame:
    df = raw.copy()
    # Optional status filter
    status_col = map_choice.get("_status")
    if status_col and status_filter and status_filter != "":
        try:
            df = df[df[status_col].astype(str).str.upper() == status_filter.upper()]
        except Exception:
            pass
    # Build canonical columns
    out = pd.DataFrame(index=df.index)
    # Account
    acct_col = map_choice.get("account_number")
    if acct_col is None:
        # Last resort, try to use customer_id or a single unique column
        fallback = _best_match(list(df.columns), ["customer_id","cust_id","user_id","userid","account_id"])
        acct_col = fallback
    if acct_col is None:
        raise ValueError("Could not determine 'account' column. Please choose it in the sidebar.")
    out["account_number"] = df[acct_col].astype(str)
    # Date
    dt_col = map_choice.get("transaction_date")
    if dt_col is None:
        raise ValueError("Could not determine 'date/datetime' column. Please choose it in the sidebar.")
    # Parse to datetime (be tolerant)
    out["transaction_date"] = pd.to_datetime(df[dt_col], errors="coerce", infer_datetime_format=True)
    # Merchant
    merch_col = map_choice.get("merchant_name")
    out["merchant_name"] = "unknown" if merch_col is None else df[merch_col].astype(str)
    # MCC
    mcc_col = map_choice.get("mcc_code")
    if mcc_col is None:
        out["mcc_code"] = pd.Series([np.nan]*len(df), index=df.index, dtype="float64")
    else:
        try:
            out["mcc_code"] = pd.to_numeric(df[mcc_col], errors="coerce").astype("Int32")
        except Exception:
            out["mcc_code"] = pd.Series([pd.NA]*len(df), index=df.index, dtype="Int32")
    # Amount
    amt_col = map_choice.get("transaction_amount")
    if amt_col:
        out["transaction_amount"] = pd.to_numeric(df[amt_col], errors="coerce")
    else:
        out["transaction_amount"] = _synthesize_amount(df, map_choice.get("_debit"), map_choice.get("_credit"))
    # Type cleanups
    out["transaction_amount"] = out["transaction_amount"].fillna(0.0)
    # Card/Product
    card_col = map_choice.get("card_name")
    if card_col is None:
        out["card_name"] = "unknown"
    else:
        try:
            out["card_name"] = df[card_col].astype(str)
        except Exception:
            out["card_name"] = df[card_col].astype("string")
    try:
        out["account_number"] = out["account_number"].astype("category")
        out["merchant_name"] = out["merchant_name"].astype("category")
        out["card_name"] = out["card_name"].astype("category")
    except Exception:
        pass
    # Normalize merchant for matching
    out["merchant_name_norm"] = out["merchant_name"].apply(lambda s: _norm_brand(s))
    # Sort & return
    return out.sort_values(
        ["account_number","transaction_date","merchant_name","transaction_amount"],
        kind="mergesort"
    ).reset_index(drop=True)

# ---------- Merchant normalization & aliases ----------
ALIAS_MAP: Dict[str, str] = {
    # KFC
    "kentucky fried chicken": "kfc",
    "k f c": "kfc",
    "k.f.c": "kfc",
    "kfc india": "kfc",
    # Domino's
    "domino s": "dominos",
    "domino": "dominos",
    "dominos pizza": "dominos",
    # Pizza Hut
    "pizzahut": "pizza hut",
    "pizza-hut": "pizza hut",
    # Flipkart/Myntra/Amazon
    "flipkart.com": "flipkart",
    "myntra.com": "myntra",
    "amazon.in": "amazon",
    "amazon com": "amazon",
    # McDonald's
    "mcdonalds": "mcdonald's",
    "mc donalds": "mcdonald's",
}

_CORP_SUFFIXES = r"\b(?:pvt|private|ltd|limited|llp|llc|inc|plc|co|company|india|stores|retail)\b"

def _norm_brand(s: str) -> str:
    """Normalize brand names: accents, punctuation, domains, corporate suffixes; apply alias map."""
    s = str(s or "").lower().strip()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = s.replace("&", " and ")
    s = re.sub(r"[\`'’]", "", s)
    s = re.sub(r"\.(com|in|co|org|net)\b", " ", s)
    s = re.sub(_CORP_SUFFIXES, " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return ALIAS_MAP.get(s, s)

@st.cache_data(show_spinner=False)
def load_alias_map(path: str = "data/merchant_aliases.csv") -> dict:
    """Optional alias map loader from CSV: columns alias,canonical (lower-cased)."""
    try:
        if not os.path.exists(path):
            return {}
        m = pd.read_csv(path)
        m["alias"] = m["alias"].astype(str).str.strip().str.lower()
        m["canonical"] = m["canonical"].astype(str).str.strip().str.lower()
        return dict(zip(m["alias"], m["canonical"]))
    except Exception:
        return {}

# Merge optional file aliases into in-code map at startup
ALIAS_MAP.update(load_alias_map())

# Extra safety aliases for common typos
ALIAS_MAP.update({"mintra": "myntra", "singapore airlnes": "singapore airlines"})

# ---------- Interactive schema mapping UI (auto) ----------
def sidebar_schema_controls(raw_df):
    """Return (mapping, status_filter) without rendering sidebar controls."""
    auto = infer_schema(raw_df)
    cols = list(raw_df.columns)
    card_guess = _best_match(cols, _SYN.get('card_name', []))
    mapping = {
        'account_number': auto.get('account_number'),
        'transaction_date': auto.get('transaction_date'),
        'merchant_name': auto.get('merchant_name'),
        'mcc_code': auto.get('mcc_code'),
        'transaction_amount': auto.get('transaction_amount'),
        'card_name': card_guess,
        '_debit': auto.get('_debit'),
        '_credit': auto.get('_credit'),
        '_status': None  # status filter disabled
    }
    status_filter = None
    return mapping, status_filter

# ---------- Date helpers & intent parsing ----------
def month_begin(d: date) -> date: return d.replace(day=1)
def add_months(d: date, months: int) -> date:
    y = d.year + (d.month - 1 + months)//12
    m = (d.month - 1 + months)%12 + 1
    return date(y, m, 1)

def prev_month_window(today: date = TODAY):
    first_this = month_begin(today)
    last_prev = first_this - timedelta(days=1)
    return last_prev.replace(day=1), last_prev

def last_3_complete_months(today: date = TODAY):
    first_this = month_begin(today)
    return add_months(first_this, -3), first_this - timedelta(days=1)

def last_n_days_inclusive(n: int, today: date = TODAY):
    n = max(1, int(n))
    return today - timedelta(days=n-1), today

def last_n_complete_months(n: int, today: date = TODAY):
    n = max(1, int(n))
    first_this = month_begin(today)
    return add_months(first_this, -n), first_this - timedelta(days=1)

def filter_window(frame: pd.DataFrame, window: Tuple[date,date]) -> pd.DataFrame:
    s,e = window
    return frame[(frame["transaction_date"]>=pd.to_datetime(s)) & (frame["transaction_date"]<=pd.to_datetime(e))].copy()

def week_begin(d: date, week_start: int = 0) -> date: return d - timedelta(days=(d.weekday() - week_start) % 7)
def this_week_window(today: date = TODAY, week_start: int = 0):
    start = week_begin(today, week_start)
    return start, today
def last_week_window(today: date = TODAY, week_start: int = 0):
    this_start = week_begin(today, week_start)
    return this_start - timedelta(days=7), this_start - timedelta(days=1)

def last_n_weeks_inclusive(n: int, today: date = TODAY):
    n = max(1, int(n))
    start = today - timedelta(days=7*n - 1)
    return start, today

def this_year_window(today: date = TODAY): return date(today.year, 1, 1), today
def last_year_window(today: date = TODAY):
    y = today.year - 1
    return date(y, 1, 1), date(y, 12, 31)

def today_window(today: date = TODAY): return today, today
def yesterday_window(today: date = TODAY):
    y = today - timedelta(days=1)
    return y, y
def day_before_yesterday_window(today: date = TODAY):
    dby = today - timedelta(days=2)
    return dby, dby

def _quarter_start(d: date) -> date:
    q = (d.month - 1) // 3 + 1
    return date(d.year, 3*(q-1) + 1, 1)
def _quarter_end(d: date) -> date:
    qs = _quarter_start(d)
    next_qs = add_months(qs, 3)
    return next_qs - timedelta(days=1)
def this_quarter_window(today: date = TODAY):
    start = _quarter_start(today); end = _quarter_end(today)
    return start, today
def last_quarter_window(today: date = TODAY):
    qs = _quarter_start(today)
    prev_qs = add_months(qs, -3)
    prev_qe = qs - timedelta(days=1)
    return prev_qs, prev_qe
def next_quarter_window(today: date = TODAY):
    qs_next = add_months(_quarter_start(today), 3)
    qe_next = add_months(qs_next, 3) - timedelta(days=1)
    return qs_next, qe_next

MONTHS = {m.lower(): i for i,m in enumerate([
    "January","February","March","April","May","June","July","August","September","October","November","December"
], start=1)}
MONTHS.update({m[:3].lower(): i for m,i in MONTHS.items()})

def _normalize(q: str) -> str:
    ql = q.lower()
    ql = ql.replace('\u2019', "'")
    ql = re.sub(r"[\#\*\n]+", " ", ql)
    ql = ql.replace("mnth","month").replace("mth","month")
    ql = ql.replace("yr","year").replace(" ytd"," ytd")
    ql = ql.replace("weak","week").replace("wek","week").replace("weaks","weeks").replace("wtd","week to date")
    ql = ql.replace("todays","today").replace("tody","today")
    ql = ql.replace(" more then"," more than").replace("more then","more than").replace(" greater then"," greater than")
    ql = ql.replace("&gt;=", ">=").replace("&gt;", ">").replace("&lt;=", "<=").replace("&lt;", "<")
    ql = ql.replace("=>", ">=").replace("=<", "<=")
    ql = ql.replace("according sales","by sales").replace("according to sales","by sales")
    ql = ql.replace("prompte","promote").replace("yeterday", "yesterday").replace("previos","previous").replace("quater","quarter").replace("lasts","last")
    ql = ql.replace("distnict", "distinct")
    # HTML/operator typos to clean
    ql = ql.replace("&gt;=", ">=").replace("&gt;", ">").replace("&lt;=", "<=").replace("&lt;", "<")
    ql = ql.replace("=>", ">=").replace("=<", "<=")
    # Treat "cumulative" as spend synonym
    ql = ql.replace("cumulative spend", "spend").replace("cumulative", "spend").replace("total spend", "spend")
    ql = re.sub(r"\s+", " ", ql).strip()
    return ql

# === Dynamic Top/Bottom K parser (digits + number words) ===
_NUM_WORDS = {
    "one":1, "two":2, "three":3, "four":4, "five":5, "six":6, "seven":7, "eight":8, "nine":9, "ten":10,
    "eleven":11, "twelve":12, "thirteen":13, "fourteen":14, "fifteen":15, "sixteen":16, "seventeen":17, "eighteen":18, "nineteen":19, "twenty":20
}
def parse_k(ql: str, default_k: int = 10) -> int:
    """ Extract 'K' from natural language: 'top 2', 'top two', 'highest 3', 'lowest 3', etc. """
    try:
        ql = _normalize(ql)
    except Exception:
        ql = str(ql).lower()
    import re
    m = re.search(r"\b(?:top|highest|max(?:imum)?)\s+(\d+)\b", ql)
    if m: return max(1, int(m.group(1)))
    m = re.search(r"\b(?:lowest|worst|bottom|least|min(?:imum)?)\s+(\d+)\b", ql)
    if m: return max(1, int(m.group(1)))
    m = re.search(r"\b(?:top|highest|max(?:imum)?)\s+(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b", ql)
    if m: return _NUM_WORDS.get(m.group(1), default_k)
    m = re.search(r"\b(?:lowest|worst|bottom|least|min(?:imum)?)\s+(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b", ql)
    if m: return _NUM_WORDS.get(m.group(1), default_k)
    return max(1, int(default_k))

GREETINGS = {"hi","hello","hey","hola","namaste"}
SPEND_WORDS = {"spend","spent","spending","amount","value"}
TRANSACTION_WORDS = {"transaction","transactions","txn","txns","sale","sales","purchase","purchases","swipes","orders","bookings","subscriptions","reservations","tickets"}
CUSTOMER_WORDS = {"customer","customers","cust","users","user","account","accounts","acct","accts","a/c"," a c ", "footfall"}
PROB_WORDS = {"probability","propensity","likelihood","chance","likely"}
OFFER_KEYWORDS = {"offer","promotion","deal","discount","campaign","flash sale","strategy","special"}
BOOST_KEYWORDS = {"increase","boost","improve","grow","drive","maximize","promote"}

def detect_order(ql: str) -> str:
    """Return 'highest' or 'lowest' based on query wording."""
    ql = ql.lower()
    low_markers = ["minimum","lowest","least","min ","smallest","lower", "minimal","less ","lesser","smaller","fewest"]
    return "lowest" if any(w in ql for w in low_markers) else "highest"

def parse_time_window(q: str) -> Optional[Tuple[date, date]]:
    """Historical windows (inclusive)."""
    ql = _normalize(q)
    if "day before yesterday" in ql or "dby" in ql: return day_before_yesterday_window()
    if "yesterday" in ql: return yesterday_window()
    if "today" in ql: return today_window()

    def weekend_of(d: date):
        sat = week_begin(d, 0) + timedelta(days=5)
        sun = sat + timedelta(days=1)
        return sat, sun

    if "this weekend" in ql or "upcoming weekend" in ql: return weekend_of(TODAY)
    if "last weekend" in ql or "previous weekend" in ql:
        sat, sun = weekend_of(TODAY - timedelta(days=7))
        return sat, sun

    if any(k in ql for k in ["this week","current week","week to date"]): return this_week_window()
    if any(k in ql for k in ["last week","previous week","prev week","past week"]): return last_week_window()
    if any(k in ql for k in ["this month","month to date","mtd"]): return month_begin(TODAY), TODAY
    if any(k in ql for k in ["rest of this month","till month end","till eom","till e-o-m"]):
        first = TODAY; last = add_months(month_begin(TODAY), 1) - timedelta(days=1); return first, last
    if any(k in ql for k in ["last month","previous month","prev month"]):
        first_this = month_begin(TODAY)
        last_prev = first_this - timedelta(days=1)
        return last_prev.replace(day=1), last_prev
    if any(k in ql for k in ["this year","current year","ytd","year to date"]): return this_year_window()
    if re.search(r"\b(?:last|previous|prev)\s+year\b", ql) or re.search(r"\b(?:in|for|during|over)\s+(?:the\s+)?last\s+year\b", ql) or re.search(r"\bpast\s+year\b", ql):
        return last_year_window()
    if any(k in ql for k in ["this quarter","current quarter","qtd","quarter to date"]): return this_quarter_window(TODAY)
    if any(k in ql for k in ["last quarter","previous quarter","prev quarter","past quarter"]): return last_quarter_window(TODAY)

    m_days = re.search(r"\b(?:last|previous|prev|past)\s*(\d+)\s*day(?:s)?\b", ql)
    if m_days: return last_n_days_inclusive(int(m_days.group(1)))
    m_weeks = re.search(r"\b(?:last|previous|prev|past)\s*(\d+)\s*week(?:s)?\b", ql)
    if m_weeks: return last_n_weeks_inclusive(int(m_weeks.group(1)))
    m_months = re.search(r"\b(?:last|previous|prev|past)\s*(\d+)\s*month(?:s)?\b", ql)
    if m_months:
        n = int(m_months.group(1))
        first_this = month_begin(TODAY)
        return add_months(first_this, -n), first_this - timedelta(days=1)
    m_years = re.search(r"\b(?:last|previous|prev|past)\s*(\d+)\s*year(?:s)?\b", ql)
    if m_years:
        n = int(m_years.group(1))
        end_year = TODAY.year - 1
        start_year = end_year - n + 1
        return date(start_year,1,1), date(end_year,12,31)

    if "last 3 months" in ql or "previous 3 months" in ql or "prev 3 months" in ql:
        return last_3_complete_months()

    for token, m_int in MONTHS.items():
        if re.search(rf"\b{re.escape(token)}\b", ql):
            y = re.search(r"\b(19|20)\d{2}\b", ql)
            if y:
                year = int(y.group(0))
                m = m_int
                return date(year, m, 1), date(year, m, monthrange(year, m)[1])

    y_only = re.search(r"\b(?:in\s+)?((?:19|20)\d{2})\b", ql)
    if y_only:
        y = int(y_only.group(1))
        return date(y,1,1), date(y,12,31)
    return None

def parse_future_window(q: str):
    """Future windows (forecast / campaign testing)."""
    ql = _normalize(q)
    base = TODAY
    m_hours = re.search(r"\b(?:over|in|during)?\s*(?:the\s+)?next\s+(\d+)\s+hours?\b", ql)
    if m_hours:
        h = max(1, int(m_hours.group(1)))
        n_days = int(math.ceil(h / 24.0))
        start = base + timedelta(days=1)
        end = start + timedelta(days=n_days - 1)
        return start, end, n_days, f"next {h} hours (~{n_days} day{'s' if n_days>1 else ''})"
    if "day after tomorrow" in ql:
        start = base + timedelta(days=2)
        return start, start, 1, "day after tomorrow"
    if "tomorrow" in ql:
        start = base + timedelta(days=1)
        return start, start, 1, "tomorrow"
    if "next weekend" in ql or "upcoming weekend" in ql:
        sat = week_begin(base, 0) + timedelta(days=12)
        sun = sat + timedelta(days=1)
        return sat, sun, 2, "next weekend"
    if "this weekend" in ql:
        sat = week_begin(base, 0) + timedelta(days=5)
        sun = sat + timedelta(days=1)
        return sat, sun, 2, "this weekend"
    if "this week" in ql or "current week" in ql:
        start = base
        end = week_begin(base, 0) + timedelta(days=6)
        if end < start: end = start
        return start, end, (end - start).days + 1, "this week"
    m = re.search(r"\b(?:over|in|during)?\s*(?:the\s+)?next\s+(\d+)\s+days?\b", ql)
    if m:
        n = max(1, int(m.group(1)))
        start = base + timedelta(days=1)
        end = start + timedelta(days=n-1)
        return start, end, n, f"next {n} day(s)"
    m = re.search(r"\b(?:over|in|during)?\s*(?:the\s+)?next\s+(\d+)\s+weeks?\b", ql)
    if m:
        n = max(1, int(m.group(1)))
        start = base + timedelta(days=1)
        end = start + timedelta(days=7*n-1)
        return start, end, 7*n, f"next {n} week(s)"
    m = re.search(r"\b(?:over|in|during)?\s*(?:the\s+)?next\s+(\d+)\s+months?\b", ql)
    if m:
        n = max(1, int(m.group(1)))
        first = add_months(month_begin(base), 1)
        last = add_months(first, n) - timedelta(days=1)
        return first, last, (last-first).days+1, f"next {n} month(s)"
    if any(k in ql for k in ["rest of this month","till month end","till eom","till e-o-m"]):
        first = base + timedelta(days=1)
        last = add_months(month_begin(base), 1) - timedelta(days=1)
        return first, last, (last-first).days+1, "rest of this month"
    if any(k in ql for k in ["next month","coming month","upcoming month"]):
        nm_first = add_months(month_begin(base), 1)
        nm_last = add_months(nm_first, 1) - timedelta(days=1)
        return nm_first, nm_last, (nm_last-nm_first).days+1, f"{nm_first.strftime('%B %Y')}"
    if "next quarter" in ql or "upcoming quarter" in ql:
        start, end = next_quarter_window(base)
        return start, end, (end - start).days + 1, "next quarter"
    m_nq = re.search(r"\bnext\s+(\d+)\s+quarters?\b", ql)
    if m_nq:
        n = max(1, int(m_nq.group(1)))
        first, last = next_quarter_window(base)
        last = add_months(first, 3*n) - timedelta(days=1)
        return first, last, (last - first).days + 1, f"next {n} quarter(s)"
    if "this quarter" in ql or "current quarter" in ql:
        qs = _quarter_start(base); qe = _quarter_end(base)
        start = base; end = qe if qe >= start else start
        return start, end, (end - start).days + 1, "this quarter"
    start = base + timedelta(days=1)
    end = start + timedelta(days=6)
    return start, end, 7, "next week"

def parse_accounts(q: str) -> List[str]:
    return re.findall(r"\b[A-Za-z]\d{6,}\b", q)

# Merchant matching with normalization + aliases + fuzzy
def match_merchant_in_query(q: str, frame: pd.DataFrame, cutoff: float = 0.88) -> Optional[str]:
    qn = _norm_brand(q)
    if not qn: return None
    # 1) Direct alias hit
    for alias, canon in ALIAS_MAP.items():
        if alias and alias in qn:
            return canon
    # 2) Exact contains against normalized merchants
    merchants = [m for m in frame["merchant_name_norm"].dropna().unique()]
    for m in merchants:
        if m and m in qn:
            return m
    # 3) Fuzzy tokens
    tokens = [t for t in qn.split() if len(t) >= 3]
    if not tokens: return None
    candidates = []
    for t in tokens:
        narrow = [m for m in merchants if t in m] or merchants
        match = difflib.get_close_matches(t, narrow, n=1, cutoff=cutoff)
        if match:
            candidates.append(match[0])
    if candidates:
        best = max(set(candidates), key=candidates.count)
        return best
    return None

# ---------- Totals / Top-K ----------
def filter_by_merchant(frame, merchant_norm: Optional[str] = None) -> pd.DataFrame:
    if not merchant_norm: return frame
    f = frame[frame["merchant_name_norm"] == merchant_norm]
    if f.empty:
        f = frame[frame["merchant_name_norm"].str.contains(re.escape(merchant_norm), na=False)]
    return f.copy()

from typing import Optional, Tuple
from datetime import date

def transactions_list_by_merchant(
    frame: pd.DataFrame,
    merchant_query: str,
    window: Optional[Tuple[date, date]] = None,
    limit: Optional[int] = 300
) -> pd.DataFrame | None:
    merchant_norm = match_merchant_in_query(merchant_query, frame) or _norm_brand(merchant_query)
    f = frame if window is None else filter_window(frame, window)
    f = filter_by_merchant(f, merchant_norm)
    if f.empty: return None
    cols = ["transaction_date","account_number","card_name","merchant_name","transaction_amount"]
    cols = [c for c in cols if c in f.columns]
    out = f[cols].copy()
    if "transaction_date" in out.columns:
        out = out.sort_values("transaction_date", ascending=False)
    if isinstance(limit, int) and limit > 0:
        out = out.head(limit)
    out.index = range(1, len(out) + 1)
    return out

def totals_by_account(frame, window=None, merchant_norm: Optional[str] = None) -> pd.DataFrame:
    f = frame if window is None else filter_window(frame, window)
    f = filter_by_merchant(f, merchant_norm)
    if f.empty:
        return pd.DataFrame(columns=["account_number","total_spend"])
    s = f.groupby("account_number", dropna=False)["transaction_amount"].sum().reset_index(name="total_spend")
    return s.sort_values("total_spend", ascending=False)

def top_accounts_total(
    frame, window=None, merchant_norm: Optional[str] = None,
    top_k: int = 1, ascending: bool = False,
    min_total: Optional[float] = None, max_total: Optional[float] = None, eq_total: Optional[float] = None,
    min_inclusive: bool = False, max_inclusive: bool = False
) -> pd.DataFrame:
    f = frame if window is None else filter_window(frame, window)
    f = filter_by_merchant(f, merchant_norm)
    if f.empty:
        cols=["account_number","total_spend"]
        if merchant_norm: cols.append("merchant")
        return pd.DataFrame(columns=cols)
    sums = f.groupby("account_number", dropna=False)["transaction_amount"].sum().reset_index(name="total_spend")
    if eq_total is not None: sums = sums[sums["total_spend"] == float(eq_total)]
    if min_total is not None:
        sums = sums[sums["total_spend"] >= float(min_total)] if min_inclusive else sums[sums["total_spend"] > float(min_total)]
    if max_total is not None:
        sums = sums[sums["total_spend"] <= float(max_total)] if max_inclusive else sums[sums["total_spend"] < float(max_total)]
    sums = sums.sort_values("total_spend", ascending=ascending)
    out = sums.head(top_k).reset_index(drop=True)
    if merchant_norm: out["merchant"] = merchant_norm
    return out

# ---------- Eligibility helpers (legacy as fallback) ----------
def offer1_prev_month(frame):
    start, end = prev_month_window()
    f = filter_window(frame, (start, end))
    spend = f.groupby("account_number", dropna=False)["transaction_amount"].sum()
    return spend[spend >= 3000].reset_index(name="total_spend_prev_month")

def offer2_last_3_months(frame):
    start, end = last_3_complete_months()
    f = filter_window(frame, (start, end))
    spend = f.groupby("account_number", dropna=False)["transaction_amount"].sum()
    return spend[spend >= 5000].reset_index(name="total_spend_last_3_months")

def offer3_last_year(frame):
    y = TODAY.year - 1
    start, end = date(y,1,1), date(y,12,31)
    f = filter_window(frame, (start, end))
    g = f.groupby("account_number", dropna=False)
    spend = g["transaction_amount"].sum()
    has_sia = g["merchant_name"].apply(lambda s: s.str.contains("Singapore Airlines", case=False, na=False).any())
    mask = (spend >= 10000) & has_sia.reindex(spend.index, fill_value=False)
    return spend[mask].reset_index(name="total_spend_last_year")

# ---------- Offer catalog + ranking ----------
@st.cache_data(show_spinner=False)
def load_offers_catalog(path: Optional[str] = None) -> pd.DataFrame:
    """Read offers catalog from .txt/.csv with flexible delimiters and normalize columns."""
    def _read_delimited(path_local: str) -> pd.DataFrame:
        with open(path_local, 'r', encoding='utf-8', errors='ignore') as f:
            head = f.read(4096)
        candidates = [',', '\t', '\n', ';']
        delim = max(candidates, key=lambda d: head.count(d))
        return pd.read_csv(path_local, sep=delim)

    candidates: List[str] = []
    if path: candidates.append(path)
    candidates += [
        "data/offers_catalog.txt", "data/offers_catalog.csv",
        "offers_catalog.txt", "offers_catalog.csv",
        "data/offer_catelog.txt", "data/offer_catelog.csv",
        "offer_catelog.txt", "offer_catelog.csv"
    ]
    tried = []
    for p in candidates:
        if p and os.path.exists(p):
            try:
                ext = os.path.splitext(p)[1].lower()
                off = _read_delimited(p) if ext == ".txt" else pd.read_csv(p)
                # Normalize/ensure columns
                for c in ["id","title","merchants","mechanic","cashback_pct","cap",
                          "min_cart","valid_days","expected_uplift_pct",
                          "description","eligibility","eligibility_window",
                          "threshold_amount","required_merchant"]:
                    if c not in off.columns: off[c] = None
                for c in ["cashback_pct","cap","min_cart","expected_uplift_pct","threshold_amount"]:
                    off[c] = pd.to_numeric(off[c], errors="coerce").fillna(0.0)
                for c in ["id","title","description","eligibility","eligibility_window","required_merchant"]:
                    off[c] = off[c].astype(str).str.strip()
                for c in ["merchants","valid_days","mechanic"]:
                    off[c] = off[c].astype(str).str.strip().str.lower()
                return off
            except Exception as e:
                tried.append(f"{p} -> {e}")
                continue
    if tried:
        st.warning("Offers catalog not loaded. Tried: " + "; ".join(tried))
    else:
        st.warning("Offers catalog not found.")
    return pd.DataFrame(columns=[
        "id","title","merchants","mechanic","cashback_pct","cap","min_cart",
        "valid_days","expected_uplift_pct","description","eligibility",
        "eligibility_window","threshold_amount","required_merchant"
    ])

def _window_contains_day(win_label: str, day_abbrev: str) -> bool:
    wl = (win_label or "").lower()
    day_abbrev = day_abbrev.lower()
    if "weekend" in wl: return day_abbrev in {"sat","sun"}
    if "week" in wl: return day_abbrev in {"mon","tue","wed","thu","fri","sat","sun"}
    if "next" in wl and "day" in wl: return True
    if "next month" in wl or "rest of" in wl: return True
    return True

DAY_ABBR = ['mon','tue','wed','thu','fri','sat','sun']

def _historical_day_share(frame: pd.DataFrame, merchant_focus: Optional[object], lookback_days: int = 56) -> dict:
    f = frame.copy()
    if isinstance(merchant_focus, str) and merchant_focus:
        f = filter_by_merchant(f, merchant_focus)
    elif isinstance(merchant_focus, (list, tuple)) and merchant_focus:
        f = f[f["merchant_name_norm"].isin(merchant_focus)]
    if lookback_days:
        start = TODAY - timedelta(days=int(lookback_days))
        f = f[f['transaction_date'] >= pd.to_datetime(start)]
    if f.empty: return {d: 1.0/7.0 for d in DAY_ABBR}
    wd = f['transaction_date'].dt.weekday.map({i: d for i,d in enumerate(DAY_ABBR)})
    counts = wd.value_counts().reindex(DAY_ABBR, fill_value=0)
    total = counts.sum() or 1
    return {d: float(counts[d])/total for d in DAY_ABBR}

def _valid_days_weight(valid_days: str, day_share: dict, win_label: str) -> float:
    vd = (valid_days or 'any').lower().strip()
    if vd in {'any','all',''}: return 1.0
    if vd == 'next_week': return 1.0
    days = [d.strip() for d in vd.split(',') if d.strip()]
    if not days: return 1.0
    w = sum(day_share.get(d[:3], 0.0) for d in days)
    return max(0.5, min(1.5, w / (len(days)/7.0)))

def _affordability_weight(avg_amount: float, min_cart: float) -> float:
    try:
        avg = float(avg_amount or 0.0); mc = float(min_cart or 0.0)
        if mc <= 0: return 1.0
        ratio = avg / mc if mc > 0 else 1.0
        return max(0.6, min(1.25, ratio))
    except Exception:
        return 1.0

def _avg_order_value(frame: pd.DataFrame, merchant_focus: Optional[object], card_name: Optional[str] = None, lookback_days: int = 30) -> float:
    f = frame.copy()
    if card_name:
        try:
            f = f[f["card_name"].astype(str).str.lower() == str(card_name).lower()]
        except Exception:
            pass
    if isinstance(merchant_focus, str) and merchant_focus:
        f = filter_by_merchant(f, merchant_focus)
    elif isinstance(merchant_focus, (list, tuple)) and merchant_focus:
        f = f[f["merchant_name_norm"].isin(merchant_focus)]
    if lookback_days and not f.empty:
        start = TODAY - timedelta(days=lookback_days)
        f = f[f["transaction_date"] >= pd.to_datetime(start)]
    if f.empty:
        return float(frame["transaction_amount"].mean()) if not frame.empty else 1200.0
    return float(f["transaction_amount"].mean())

def _valid_days_match(valid_days: str, win_label: str) -> bool:
    vd = (valid_days or "any").lower()
    if vd in {"any","","all"}: return True
    if vd == "next_week": return "next week" in (win_label or "").lower()
    days = {d.strip() for d in vd.split(",") if d.strip()}
    return any(_window_contains_day(win_label, d) for d in days)

def _rule_based_rank_offers(
    offers: pd.DataFrame,
    baseline_total_txn: float,
    avg_amount: float,
    merchant_focus: Optional[object],  # None | str | List[str]
    win_label: str,
    frame: pd.DataFrame,
    lookback_days: int = 56
) -> pd.DataFrame:
    if offers.empty: return offers
    day_share = _historical_day_share(frame, merchant_focus, lookback_days=lookback_days)

    def merchant_score(row):
        mr = str(row.get('merchants','')).strip().lower()
        if mr in {'','any'}: return 1
        if isinstance(merchant_focus, str) and merchant_focus:
            return 2 if merchant_focus in mr else 0
        if isinstance(merchant_focus, (list, tuple)) and merchant_focus:
            return 2 if any(m in mr for m in merchant_focus) else 0
        return 1

    def days_score(row): return 1 if _valid_days_match(row.get('valid_days','any'), win_label) else 0

    offers = offers.copy()
    offers['expected_uplift_pct'] = offers['expected_uplift_pct'].clip(lower=0.0)

    def _hist_adj_uplift(row):
        vd = str(row.get('valid_days','any'))
        min_cart = float(row.get('min_cart', 0.0) or 0.0)
        w_days = _valid_days_weight(vd, day_share, win_label)
        w_aff = _affordability_weight(avg_amount, min_cart)
        return float(row['expected_uplift_pct']) * w_days * w_aff

    offers['hist_adj_uplift_pct'] = offers.apply(_hist_adj_uplift, axis=1)
    offers['proj_incr_txn'] = baseline_total_txn * (offers['hist_adj_uplift_pct'] / 100.0)

    def est_cost_per_txn(row):
        mech = str(row.get('mechanic',''))
        cap = float(row.get('cap',0.0) or 0.0)
        pct = float(row.get('cashback_pct',0.0) or 0.0) / 100.0
        min_cart = float(row.get('min_cart',0.0) or 0.0)
        est_basket = max(float(avg_amount or 0.0), min_cart)
        if 'cashback' in mech: return min(cap if cap>0 else 1e9, pct * est_basket)
        if 'voucher' in mech or 'cash credit' in mech or 'cash_credit' in mech: return cap if cap>0 else 0.0
        if 'points' in mech: return 0.0
        return 0.0

    offers['est_total_cost'] = offers.apply(est_cost_per_txn, axis=1) * offers['proj_incr_txn']
    offers['score'] = (
        5*offers.apply(merchant_score, axis=1)
        + 2*offers.apply(days_score, axis=1)
        + offers['hist_adj_uplift_pct']
        - (offers['est_total_cost'] / max(1.0, baseline_total_txn))
    )

    def reason(row):
        reasons = []
        mr = str(row.get('merchants','')).strip().lower()
        if mr in {'','any'}:
            reasons.append('applies to any merchant')
        else:
            if isinstance(merchant_focus, str) and merchant_focus and merchant_focus in mr:
                reasons.append('merchant-specific')
            elif isinstance(merchant_focus, (list, tuple)) and merchant_focus and any(m in mr for m in merchant_focus):
                reasons.append('merchant-specific (focus set)')
        vd = str(row.get('valid_days','any'))
        if vd not in {'','any','all'}: reasons.append(f'aligned days: {vd}')
        mc = float(row.get('min_cart',0.0) or 0.0)
        if mc>0: reasons.append(f'min_cart≈₹{int(mc)} vs avg≈₹{int(avg_amount)}')
        reasons.append(f"uplift≈{row.get('hist_adj_uplift_pct', 0):.0f}% (hist-adjusted)")
        return ', '.join(reasons)

    offers['why_selected'] = offers.apply(reason, axis=1)
    return offers.sort_values(['score','hist_adj_uplift_pct','expected_uplift_pct'], ascending=[False, False, False]).reset_index(drop=True)

def _display_offers(off: pd.DataFrame) -> pd.DataFrame:
    if off.empty: return off
    show_cols = ["id","title","merchants","mechanic","cashback_pct","cap","min_cart","valid_days","expected_uplift_pct","description"]
    show = off[show_cols].copy()
    if "cashback_pct" in show.columns:
        show["cashback_pct"] = show["cashback_pct"].map(lambda x: f"{x:.0f}%" if pd.notnull(x) else "")
    for money_col in ["cap","min_cart"]:
        if money_col in show.columns:
            show[money_col] = show[money_col].map(lambda x: f"₹{int(round(x)):,}" if pd.notnull(x) and float(x) > 0 else "—")
    if "expected_uplift_pct" in show.columns:
        show["expected_uplift_pct"] = show["expected_uplift_pct"].map(lambda x: f"{x:.0f}%" if pd.notnull(x) else "")
    return show

# ---------- Eligibility (catalog-driven) ----------
def _window_by_label(lbl: str) -> Optional[Tuple[date, date]]:
    lbl = (lbl or "").strip().lower()
    if lbl in {"prev_month", "previous_month", "last_month"}: return prev_month_window()
    if lbl in {"last_3_months", "past_3_months", "previous_3_months"}: return last_3_complete_months()
    if lbl in {"last_year", "previous_year", "past_year"}: return last_year_window()
    return None

def _contains_required_merchant(frame: pd.DataFrame, acct: str, merchant_token: Optional[str], window: Optional[Tuple[date,date]]) -> bool:
    if not merchant_token: return True
    merchant_norm = _norm_brand(merchant_token)
    f = frame.copy()
    if window is not None: f = filter_window(f, window)
    f = f[f["account_number"].astype(str) == str(acct)]
    if f.empty: return False
    return f["merchant_name_norm"].str.contains(re.escape(merchant_norm), na=False).any()

def _eligibility_via_fields(frame: pd.DataFrame, offer_row: pd.Series) -> pd.DataFrame:
    win_lbl = str(offer_row.get("eligibility_window") or "").strip().lower()
    thr = float(offer_row.get("threshold_amount") or 0.0)
    req_merch = str(offer_row.get("required_merchant") or "").strip()
    window = _window_by_label(win_lbl)
    f = frame if window is None else filter_window(frame, window)
    if f.empty: return pd.DataFrame(columns=["account_number", "total_spend"])
    sums = f.groupby("account_number", dropna=False)["transaction_amount"].sum().reset_index(name="total_spend")
    if thr > 0: sums = sums[sums["total_spend"] >= thr]
    if req_merch:
        ok_accts = [a for a in sums["account_number"].astype(str) if _contains_required_merchant(frame, a, req_merch, window)]
        sums = sums[sums["account_number"].astype(str).isin(ok_accts)]
    return sums.sort_values("total_spend", ascending=False).reset_index(drop=True)

def _parse_eligibility_expr(expr: str) -> dict:
    out = {"window_label": None, "threshold_amount": 0.0, "required_merchant": None}
    s = (expr or "").strip().lower()
    if not s: return out
    if "prev_month" in s or "previous_month" in s or "last_month" in s: out["window_label"] = "prev_month"
    elif "last_3_months" in s or "past_3_months" in s or "previous_3_months" in s: out["window_label"] = "last_3_months"
    elif "last_year" in s or "previous_year" in s or "past_year" in s: out["window_label"] = "last_year"
    m = re.search(r"\>=\s*([0-9][0-9,]*\.?[0-9]*)", s)
    if m: out["threshold_amount"] = float(m.group(1).replace(",", ""))
    m2 = re.search(r"contains_merchant\('\"['\"]\)", s)
    if m2: out["required_merchant"] = m2.group(1).strip()
    return out

def _eligibility_via_expr(frame: pd.DataFrame, offer_row: pd.Series) -> pd.DataFrame:
    parsed = _parse_eligibility_expr(str(offer_row.get("eligibility") or ""))
    temp = pd.Series({
        "eligibility_window": parsed.get("window_label"),
        "threshold_amount": parsed.get("threshold_amount"),
        "required_merchant": parsed.get("required_merchant")
    })
    return _eligibility_via_fields(frame, temp)

def compute_offer_eligibility_from_catalog(frame: pd.DataFrame, off: pd.DataFrame, offer_key: Optional[str]) -> Tuple[str, pd.DataFrame]:
    sel = off.copy()
    label = "Offer"
    if offer_key:
        id_match = sel[sel["id"].astype(str).str.lower().str.contains(offer_key.lower(), na=False)]
        if not id_match.empty:
            sel = id_match
        else:
            title_match = sel[sel["title"].astype(str).str.lower().str.contains(offer_key.lower(), na=False)]
            if not title_match.empty: sel = title_match
    if sel.empty:
        return label, pd.DataFrame(columns=["account_number", "total_spend"])
    row = sel.iloc[0]
    rid = str(row.get("id") or "").strip() or "Offer"
    title = str(row.get("title") or "").strip()
    label = f"{rid} — {title}" if title else rid
    if str(row.get("eligibility") or "").strip():
        res = _eligibility_via_expr(frame, row)
    else:
        res = _eligibility_via_fields(frame, row)
    if res.empty and offer_key:
        k = offer_key.lower().strip()
        if k in {"o1","1","offer 1"}:
            res = offer1_prev_month(frame); label = label or "Offer 1"
        elif k in {"o2","2","offer 2"}:
            res = offer2_last_3_months(frame); label = label or "Offer 2"
        elif k in {"o3","3","offer 3"}:
            res = offer3_last_year(frame); label = label or "Offer 3"
    return label, res

# ---------- Forecasting ----------
def _daily_sales_counts(frame: pd.DataFrame, merchant_norm: Optional[str] = None, card_name: Optional[str] = None) -> pd.Series:
    f = filter_by_merchant(frame, merchant_norm)
    if card_name:
        try:
            f = f[f["card_name"].astype(str).str.lower() == str(card_name).lower()]
        except Exception:
            pass
    if f.empty:
        # Always return a float series even if empty
        return pd.Series(dtype=float)
    s = f.groupby(f["transaction_date"].dt.date)["account_number"].size().astype(float).sort_index()
    # Fill missing dates up to TODAY
    full_idx = pd.date_range(s.index.min(), max(pd.to_datetime(s.index).max().date(), TODAY), freq="D")
    s = s.reindex(full_idx.date, fill_value=0.0)
    s.index = pd.to_datetime(s.index)
    return s

def _fit_sarimax(y: pd.Series):
    if SARIMAX is None or len(y) < 14: return None
    try:
        model = SARIMAX(y, order=(1,1,1), seasonal_order=(1,1,1,FORECAST_SEASONAL_PERIOD),
                        enforce_stationarity=False, enforce_invertibility=False)
        return model.fit(disp=False)
    except Exception:
        return None

def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = (np.abs(y_true) + np.abs(y_pred))
    denom[denom==0] = 1e-6
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom))

def _backtest_smape(y: pd.Series, days: int = BACKTEST_DAYS) -> float:
    n = len(y)
    if n < max(28, days + 7): return 0.35
    steps = min(days, n//4)
    preds, trues = [], []
    for i in range(steps, 0, -1):
        train = y.iloc[:-i]
        true = float(y.iloc[-i])
        res = _fit_sarimax(train)
        if res is None:
            pred = float(train[-FORECAST_SEASONAL_PERIOD:].mean() if len(train) >= FORECAST_SEASONAL_PERIOD else train.mean())
        else:
            pred = float(res.get_forecast(1).predicted_mean.iloc[0])
        preds.append(max(0.0, pred))
        trues.append(true)
    return _smape(np.array(trues), np.array(preds))

def forecast_sales_counts(frame: pd.DataFrame, horizon_days: int, merchant_norm: Optional[str] = None, card_name: Optional[str] = None):
    y = _daily_sales_counts(frame, merchant_norm, card_name)
    model_used = "naive-mean"
    res = _fit_sarimax(y)
    if res is None:
        base = float(y[-FORECAST_SEASONAL_PERIOD:].mean() if len(y) >= FORECAST_SEASONAL_PERIOD else y.mean()) if len(y) else 0.0
        mean_arr = np.full(horizon_days, max(0.0, base))
        df_daily = pd.DataFrame({
            "date": pd.date_range(TODAY + timedelta(days=1), periods=horizon_days, freq="D"),
            "forecast": mean_arr,
            "lower_80": np.maximum(0.0, mean_arr * 0.7),
            "upper_80": mean_arr * 1.3,
            "lower_95": np.maximum(0.0, mean_arr * 0.5),
            "upper_95": mean_arr * 1.5,
        })
    else:
        model_used = "sarimax(1,1,1)(1,1,1,7)"
        pred = res.get_forecast(steps=horizon_days)
        mean = pred.predicted_mean.clip(lower=0.0)
        ci80 = pred.conf_int(alpha=0.20)
        ci95 = pred.conf_int(alpha=0.05)
        def _cis(ci, which):
            cols = list(ci.columns)
            if len(cols) == 2:
                return ci[cols[0 if which == "lower" else 1]].clip(lower=0.0)
            cs = [c for c in cols if which in c.lower()]
            return ci[cs[0]].clip(lower=0.0) if cs else mean
        df_daily = pd.DataFrame({
            "date": pd.date_range(TODAY + timedelta(days=1), periods=horizon_days, freq="D"),
            "forecast": mean.values,
            "lower_80": _cis(ci80, "lower").values,
            "upper_80": _cis(ci80, "upper").values,
            "lower_95": _cis(ci95, "lower").values,
            "upper_95": _cis(ci95, "upper").values,
        })
    summary = {
        "total_mean": float(df_daily["forecast"].sum()),
        "total_low80": float(df_daily["lower_80"].sum()),
        "total_up80": float(df_daily["upper_80"].sum()),
        "total_low95": float(df_daily["lower_95"].sum()),
        "total_up95": float(df_daily["upper_95"].sum()),
        "model_used": model_used,
        "confidence_score": max(0.0, 1.0 - (_backtest_smape(y, days=BACKTEST_DAYS) / 2.0)),
    }
    return df_daily, summary

@st.cache_data(show_spinner=False)
def cached_forecast_sales_counts(frame: pd.DataFrame, horizon_days: int, merchant_norm: Optional[str] = None, card_name: Optional[str] = None):
    return forecast_sales_counts(frame, horizon_days, merchant_norm, card_name)

def _ensure_window(ql: str, win):
    if win is not None: return win
    if "last year" in ql or re.search(r"\b(?:in|for|during|over)\s+(?:the\s+)?last\s+year\b", ql): return last_year_window()
    if re.search(r"\b(?:last|previous|prev)\s+year\b", ql) or re.search(r"\bpast\s+year\b", ql): return last_year_window()
    if re.search(r"\b(?:this|current)\s+year\b", ql) or "ytd" in ql or "year to date" in ql: return this_year_window()
    if re.search(r"\b(?:last|previous|prev)\s+month\b", ql):
        first_this = month_begin(TODAY)
        last_prev = first_this - timedelta(days=1)
        return last_prev.replace(day=1), last_prev
    if any(k in ql for k in ["this quarter","current quarter","qtd","quarter to date"]): return this_quarter_window(TODAY)
    if any(k in ql for k in ["last quarter","previous quarter","prev quarter","past quarter"]): return last_quarter_window(TODAY)
    return None

# ---------- UI replay ----------
for m in st.session_state["messages"]:
    role = m.get("role","assistant")
    mtype = m.get("type","text")
    if role == "user":
        st.chat_message("user").write(m.get("content",""))
    else:
        with st.chat_message("assistant"):
            if mtype == "dataframe":
                try:
                    df_msg = pd.DataFrame(m.get("data", []), columns=m.get("columns", []))
                except Exception:
                    df_msg = pd.DataFrame(m.get("data", []))
                df_msg.index = range(1, len(df_msg)+1)
                st.dataframe(df_msg, use_container_width=True)
                if m.get("caption"): st.caption(m.get("caption"))
            elif mtype == "chart":
                try:
                    df_chart = pd.DataFrame(m.get("data", []), columns=m.get("columns", []))
                    if m.get("chart_type") == "bar":
                        chart = (
                            alt.Chart(df_chart.head(25))
                            .mark_bar(color="#1f77b4")
                            .encode(
                                x=alt.X(df_chart.columns[0], sort="-y", title=df_chart.columns[0].replace("_"," ").title(), axis=alt.Axis(labelAngle=-30, labelLimit=220)),
                                y=alt.Y(df_chart.columns[-1], title="Total Spend (₹)"),
                                tooltip=list(df_chart.columns)
                            )
                            .properties(height=380)
                        )
                        st.altair_chart(chart, use_container_width=True)
                    else:
                        st.line_chart(df_chart.set_index(df_chart.columns[0]))
                except Exception:
                    st.write("Chart could not be rendered.")
                if m.get("caption"): st.caption(m.get("caption"))
            else:
                st.write(m.get("content",""))

# ---------- Router ----------
if not file:
    st.warning("Please upload a dataset to proceed.")
    st.stop()

# 1) Read raw
try:
    raw_df = _read_any(file)
except Exception as e:
    st.error(f"Failed to read file: {e}")
    st.stop()

# 2) Sidebar mapping & optional status filter
mapping, status_filter = sidebar_schema_controls(raw_df)

# 3) Apply mapping -> canonical schema
try:
    df = _apply_mapping(raw_df, mapping, status_filter=status_filter)
except Exception as e:
    st.error(f"Schema mapping error: {e}")
    st.stop()

with st.expander("Preview", expanded=False):
    st.caption("Canonical columns → ['account_number','transaction_date','mcc_code','merchant_name','transaction_amount']")
    st.dataframe(df.head(25), use_container_width=True)

# ---------- Forecast rendering helpers ----------
def _fmt_int(x: float) -> str:
    try:
        n = int(round(float(x)))
        return f"{n:,}"
    except Exception:
        return "0"

def _fmt_float(x: float, d: int = 1) -> str:
    try:
        return f"{float(x):,.{d}f}"
    except Exception:
        return "0"

def render_forecast_response(fc_df: pd.DataFrame, summary: Dict, start: date, end: date, merchant_focus: Optional[object], win_label: str):
    total = summary.get("total_mean", 0.0)
    if fc_df is None or fc_df.empty:
        st.warning("No historical data available to produce a meaningful forecast for this selection.")
        return
    if isinstance(merchant_focus, (list, tuple)):
        title_merchant = " for selected merchants"
    elif isinstance(merchant_focus, str) and merchant_focus:
        title_merchant = f" for **{merchant_focus}**"
    else:
        title_merchant = ""
    st.subheader(f"Forecast{title_merchant} — {win_label}")
    daily = fc_df.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    daily["day"] = daily["date"].dt.strftime("%b %d (%a)")
    peak_idx = daily["forecast"].idxmax()
    peak_row = daily.loc[peak_idx]
    n_days = len(daily)
    avg_day = total / max(1, n_days)
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("Total sales (mean)", _fmt_int(total))
    with c2: st.metric("Avg per day", _fmt_float(avg_day, 1))
    with c3: st.metric("Busiest day", f"{peak_row['date'].strftime('%a')} ({_fmt_int(peak_row['forecast'])})")
    try:
        if alt is not None:
            chart_df = daily.rename(columns={"forecast":"Forecast","lower_80":"Low 80","upper_80":"High 80"})
            band = alt.Chart(chart_df).mark_area(opacity=0.25, color="#4c78a8").encode(
                x="date:T", y=alt.Y("Low 80:Q", title="Forecasted sales"), y2="High 80:Q"
            )
            line = alt.Chart(chart_df).mark_line(color="#1f77b4", size=2).encode(x="date:T", y="Forecast:Q")
            st.altair_chart((band + line).properties(height=280), use_container_width=True)
        else:
            st.line_chart(data=daily.set_index("date")[["forecast"]])
    except Exception:
        st.line_chart(data=daily.set_index("date")[["forecast"]])
    # Persist chart into message history
    chart_payload = daily[["date", "forecast"]].copy()
    chart_payload.columns = ["Date", "Forecast"]
    add_assistant_chart(chart_payload, chart_type="line", caption=f"Forecast — {win_label}")
    nice = daily[["day","forecast","lower_80","upper_80","lower_95","upper_95"]].copy()
    nice = nice.rename(columns={"day":"Date","forecast":"Forecast","lower_80":"Low80","upper_80":"High80","lower_95":"Low95","upper_95":"High95"})
    for c in ["Forecast","Low80","High80","Low95","High95"]:
        nice[c] = nice[c].map(_fmt_int)
    st.dataframe(nice, use_container_width=True)

def render_forecast_response_simple(fc_df: pd.DataFrame, summary: Dict, start: date, end: date, merchant_focus: Optional[object], win_label: str):
    if fc_df is None or fc_df.empty:
        st.warning("No historical data available to produce a meaningful forecast for this selection.")
        return
    total = float(summary.get("total_mean", 0.0))
    n_days = max(1, len(fc_df))
    avg = total / n_days
    low80 = float(summary.get("total_low80", 0.0))
    up80 = float(summary.get("total_up80", 0.0))
    focus_txt = ""
    if isinstance(merchant_focus, (list, tuple)) and merchant_focus:
        focus_txt = " for selected merchants"
    elif isinstance(merchant_focus, str) and merchant_focus:
        focus_txt = f" for **{merchant_focus}**"
    st.subheader(f"Forecast{focus_txt} — {win_label}")
    st.write(f"**Total (next {n_days} days)**: **~{int(round(total))}**")
    st.write(f"**Avg/day**: **{avg:.1f}**")
    st.write(f"**Range (80%)**: **{int(round(low80))}–{int(round(up80))}**")
    add_assistant_text(f"Total ~{int(round(total))}; Avg/day {avg:.1f}; 80% range {int(round(low80))}–{int(round(up80))}")

# ---------- Card & compare helpers ----------
def detect_card_intent(q: str) -> bool:
    ql = q.lower()
    return any(k in ql for k in ["card","cards","credit card","prestige","ultima","premiermiles","rewards","cash back"])

def top_cards_by_sales(frame: pd.DataFrame, window=None, merchant_norm: Optional[str] = None, top_k: int = 5, ascending: bool = False) -> pd.DataFrame:
    f = frame if window is None else filter_window(frame, window)
    f = filter_by_merchant(f, merchant_norm)
    if f.empty or "card_name" not in f.columns:
        return pd.DataFrame(columns=["card_name","transactions","total_spend","avg_ticket"])
    agg = (
        f.groupby("card_name", dropna=False, observed=True)["transaction_amount"]
        .agg(transactions="size", total_spend="sum", avg_ticket="mean")
        .reset_index()
        .sort_values("total_spend", ascending=ascending)
    )
    return agg.head(top_k).reset_index(drop=True)

def compare_cards(frame: pd.DataFrame, cards_list: List[str], window=None, merchant_norm: Optional[str] = None) -> pd.DataFrame:
    f = frame if window is None else filter_window(frame, window)
    f = filter_by_merchant(f, merchant_norm)
    if f.empty or "card_name" not in f.columns:
        return pd.DataFrame(columns=["card_name","transactions","total_spend","avg_ticket"])
    f = f[f["card_name"].str.lower().isin([c.lower() for c in cards_list])]
    agg = (
        f.groupby("card_name", dropna=False,observed=True)["transaction_amount"]
        .agg(transactions="size", total_spend="sum", avg_ticket="mean")
        .reset_index()
        .sort_values("total_spend", ascending=False)
    )
    return agg

# ---------- Propensity / Projected spend ----------
_NO_TXN_PATTERNS = [
    "no transaction","no transactions","zero transaction","zero transactions","no purchase","no purchases","no order","no orders",
    "don't have any transact","dont have any transact","don't have any transaction","without purchase",
    "likely not to transact","won't transact","will not transact","churn","inactive"
]
def detect_no_txn_intent(q: str) -> bool:
    ql = _normalize(q)
    return any(p in ql for p in _NO_TXN_PATTERNS)

def parse_probability_threshold(q: str, default_no_txn: float = 0.80):
    ql = _normalize(q)
    m_ge = re.search(r"(?:\>=|≥|at least|minimum|min(?:imum)?)\s*([0-9]*\.?[0-9]+)\s*%?", ql)
    m_le = re.search(r"(?:\<=|≤|at most|upto|up to|maximum|max|less than|below|under)\s*([0-9]*\.?[0-9]+)\s*%?", ql)
    if m_ge:
        val = float(m_ge.group(1)); thr = val/100.0 if val > 1 else val
        return "at_least", max(0.0, min(1.0, thr))
    if m_le:
        val = float(m_le.group(1)); thr = val/100.0 if val > 1 else val
        return "at_most", max(0.0, min(1.0, thr))
    return ("at_least", default_no_txn) if detect_no_txn_intent(q) else (None, None)

@st.cache_data(show_spinner=False)
def _per_account_basics(frame: pd.DataFrame, merchant_norm: Optional[object] = None, lookback_days: int = 180):
    f = frame.copy()
    if isinstance(merchant_norm, str) and merchant_norm:
        f = filter_by_merchant(f, merchant_norm)
    elif isinstance(merchant_norm, (list, tuple)) and merchant_norm:
        f = f[f["merchant_name_norm"].isin(merchant_norm)]
    if lookback_days:
        start = TODAY - timedelta(days=int(lookback_days))
        f = f[f["transaction_date"] >= pd.to_datetime(start)]
    if f.empty:
        all_accts = frame["account_number"].dropna().unique()
        return pd.DataFrame({"account_number": all_accts, "lambda_per_day": 0.0, "avg_amount": 0.0, "txn_count": 0, "first_txn": pd.NaT})
    g = f.groupby("account_number", dropna=False)
    out = pd.DataFrame({
        "txn_count": g["transaction_date"].size(),
        "first_txn": g["transaction_date"].min(),
        "avg_amount": g["transaction_amount"].mean()
    }).reset_index()
    all_accts = frame["account_number"].dropna().unique()
    out = pd.DataFrame({"account_number": all_accts}).merge(out, on="account_number", how="left")
    out[["txn_count"]] = out[["txn_count"]].fillna(0)
    out["avg_amount"] = out["avg_amount"].fillna(f["transaction_amount"].mean() if not f.empty else frame["transaction_amount"].mean())
    out["first_txn"] = pd.to_datetime(out["first_txn"])
    obs_days = (pd.to_datetime(pd.Timestamp(TODAY)) - out["first_txn"]).dt.days + 1
    obs_days = obs_days.fillna(0).clip(lower=0)
    out["lambda_per_day"] = (out["txn_count"] / obs_days.replace(0, np.nan)).fillna(0.0)
    return out[["account_number","lambda_per_day","avg_amount","txn_count","first_txn"]]

@st.cache_data(show_spinner=False)
def probability_for_accounts(
    frame: pd.DataFrame,
    accounts: Optional[List[str]],
    merchant_norm: Optional[object],
    horizon_days: int,
    lookback_days: int = 180,
    fallback_lookback_days: int = 365
) -> pd.DataFrame:
    base = _per_account_basics(frame, merchant_norm, lookback_days)
    if accounts:
        base = base[base["account_number"].isin(accounts)]
    if fallback_lookback_days and fallback_lookback_days > lookback_days:
        zero_mask = base["lambda_per_day"] <= 0
        if zero_mask.any():
            fb = _per_account_basics(frame, merchant_norm, fallback_lookback_days)
            if accounts: fb = fb[fb["account_number"].isin(accounts)]
            fb = fb.set_index("account_number")
            def fb_lambda(acct, cur):
                try:
                    return float(fb.loc[acct, "lambda_per_day"]) if cur <= 0 else float(cur)
                except Exception:
                    return float(cur)
            base["lambda_per_day"] = [fb_lambda(a,l) for a,l in zip(base["account_number"], base["lambda_per_day"])]
    mu = base["lambda_per_day"] * float(horizon_days)
    p_any = 1.0 - np.exp(-mu)
    p_zero = np.exp(-mu)
    out = base.copy()
    out["horizon_days"] = int(horizon_days)
    out["exp_orders"] = mu
    out["probability"] = p_any
    out["prob_zero"] = p_zero
    return out.sort_values("probability", ascending=False).reset_index(drop=True)

@st.cache_data(show_spinner=False)
def projected_spend_for_accounts(
    frame: pd.DataFrame,
    accounts: Optional[List[str]],
    merchant_norm: Optional[object],
    horizon_days: int,
    lookback_days: int = 180
) -> pd.DataFrame:
    prob = probability_for_accounts(frame, accounts, merchant_norm, horizon_days, lookback_days)
    prob["expected_spend"] = prob["exp_orders"] * prob["avg_amount"]
    return prob.sort_values("expected_spend", ascending=False).reset_index(drop=True)

# ---------- Card extraction & resolution helpers ----------
CARD_SYNONYMS = {
    "prestige": "citi prestige",
    "ultima": "citi ultima",
    "premiermiles": "citi premiermiles",
    "rewards": "citi rewards",
    "cashback": "citi cash back",
    "cash back": "citi cash back",
}

def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()

def unique_cards_in_df(frame: pd.DataFrame) -> list[str]:
    if "card_name" not in frame.columns: return []
    vals = frame["card_name"].dropna().astype(str).unique().tolist()
    return sorted({v.strip() for v in vals if v.strip()})

def extract_card_tokens_from_query(q: str) -> list[str]:
    ql = _norm_text(q)
    ql = re.sub(r"\b(?:compare|cards?|credit\s+cards?)\b", " ", ql)
    parts = re.split(r"\b(?:vs|versus)\b|,|/|\\|\band\b", ql)
    tokens = [t.strip() for t in parts if t and t.strip()]
    return tokens

def resolve_cards_in_query(frame: pd.DataFrame, q: str, min_cutoff: float = 0.65) -> list[str]:
    from difflib import get_close_matches
    tokens = extract_card_tokens_from_query(q)
    if not tokens:
        tokens = re.findall(r"[a-zA-Z][a-zA-Z\s]+", _norm_text(q)) or []
    want = []
    for t in tokens:
        t = _norm_text(t)
        if not t: continue
        t = re.sub(r"^\bciti\b\s*", "", t)
        mapped = CARD_SYNONYMS.get(t, t)
        if not mapped.startswith("citi "):
            mapped = "citi " + mapped
        want.append(mapped)
    candidates = unique_cards_in_df(frame)
    cand_norm = {_norm_text(c): c for c in candidates}
    resolved = []
    for w in want:
        wn = _norm_text(w)
        if wn in cand_norm:
            resolved.append(cand_norm[wn]); continue
        contains = [c for cn, c in cand_norm.items() if wn in cn or cn in wn]
        if contains:
            resolved.append(contains[0]); continue
        m = get_close_matches(wn, list(cand_norm.keys()), n=1, cutoff=min_cutoff)
        if m:
            resolved.append(cand_norm[m[0]])
    seen = set(); out = []
    for r in resolved:
        if r not in seen:
            out.append(r); seen.add(r)
    return out

def is_compare_query(q: str) -> bool:
    ql = _normalize(q)
    return ("compare" in ql) or (" vs " in f" {ql} ") or (" versus " in f" {ql} ")

_DIM_SYNONYMS = {
    "merchant": "merchant_name", "merchants": "merchant_name",
    "product": "card_name", "products": "card_name", "card": "card_name", "cards": "card_name", "card name": "card_name",
    "account": "account_number", "accounts": "account_number", "account number": "account_number",
    "mcc": "mcc_code", "category": "mcc_code",
}

def parse_compare_dimensions(q: str, df_cols: list) -> list:
    ql = _normalize(q)
    if ' vs ' in f' {ql} ' or ' versus ' in f' {ql} ':
        parts = re.split(r"\b(?:vs|versus)\b", ql)
        left = parts[0]; right = parts[1] if len(parts)>1 else ''
        dims = []
        for side in (left, right):
            picked = None
            for key,col in _DIM_SYNONYMS.items():
                if key in side and col in df_cols:
                    picked = col; break
            dims.append(picked or 'card_name')
        return [d for d in dims if d][:2]
    m = re.search(r"\bby\s+(\w+)\b", ql)
    if m:
        key = m.group(1)
        col = _DIM_SYNONYMS.get(key, 'card_name')
        return [col] if col in df_cols else ['card_name']
    for key,col in _DIM_SYNONYMS.items():
        if key in ql and col in df_cols:
            return [col]
    return ['card_name']

# (keep alias of is_categorical_dtype)
from pandas.api.types import is_categorical_dtype as _is_cat_dtype

def _remove_unused_categories(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Drop unused levels from categorical columns (no-op if column not categorical)."""
    out = df.copy()
    for c in cols:
        try:
            if c in out.columns and _is_cat_dtype(out[c]):
                out[c] = out[c].cat.remove_unused_categories()
        except Exception:
            pass
    return out

def compare_by(frame, group_col: str, window=None):
    f = frame if window is None else filter_window(frame, window)
    f = _remove_unused_categories(f, [group_col])
    if f.empty or group_col not in f.columns:
        return pd.DataFrame(columns=[group_col, "transactions", "total_spend", "avg_ticket"])
    agg = (
        f.groupby(group_col, dropna=False, observed=True)["transaction_amount"]
        .agg(transactions="size", total_spend="sum", avg_ticket="mean")
        .reset_index()
        .sort_values("total_spend", ascending=False)
    )
    return agg

def compare_by_multi(frame: pd.DataFrame, group_cols: List[str], window=None) -> pd.DataFrame:
    if not isinstance(group_cols, (list, tuple)):
        group_cols = [str(group_cols)]
    valid_cols = [c for c in group_cols if c in frame.columns]
    if len(valid_cols) == 0:
        return compare_by(frame, "card_name", window)
    if len(valid_cols) == 1:
        return compare_by(frame, valid_cols[0], window)
    if valid_cols[0] == valid_cols[1]:
        return compare_by(frame, valid_cols[0], window)
    f = frame if window is None else filter_window(frame, window)
    f = _remove_unused_categories(f, valid_cols)
    if f.empty:
        return pd.DataFrame(columns=valid_cols + ["transactions", "total_spend", "avg_ticket", "label"])
    agg = (
        f.groupby(valid_cols, dropna=False, observed=True)["transaction_amount"]
        .agg(transactions="size", total_spend="sum", avg_ticket="mean")
        .reset_index()
        .sort_values("total_spend", ascending=False)
    )
    try:
        agg["label"] = agg[valid_cols[0]].astype(str) + " · " + agg[valid_cols[1]].astype(str)
    except Exception:
        agg["label"] = agg[valid_cols[0]].astype(str)
    return agg

# ---------- NEW: small helpers for dynamic router ----------

def _apply_card_filter(frame: pd.DataFrame, q: str) -> pd.DataFrame:
    cards_sc = resolve_cards_in_query(frame, q)
    if cards_sc and "card_name" in frame.columns:
        try:
            return frame[frame["card_name"].astype(str).str.lower().isin([c.lower() for c in cards_sc])]
        except Exception:
            return frame
    return frame

def _fmt_money_int(x: float) -> str:
    try:
        return f"₹{int(round(float(x))):,}"
    except Exception:
        return "₹0"

# ==================== Chat handling & actions ====================
user_q = st.chat_input('Ask your query')

# ==================== Dynamic parsing helpers (thresholds, Top‑N, generic group/rank) ====================
import re as _re2

# (Existing duplicate parse_k below retained by original code; no change needed)

def _parse_number_token(s: str) -> float:
    s = str(s).strip()
    s = s.replace(',', '')
    s = _re2.sub(r'[\₹$]', '', s)
    try:
        return float(s)
    except Exception:
        return float('nan')

def parse_thresholds(q: str):
    """
    Extract threshold filters from natural language.

    Supports:
      • Symbols: >, >=, <, <=, =
      • Backslash-operators (from _normalize): \>, \>=, \<, \<=
      • Phrases: greater than / more than / over / above / exceeding,
                 at least / minimum / min,
                 less than / under / below,
                 at most / maximum / max,
                 equal to / exactly

    Metrics recognized: spend|spent|total|cumulative, transactions, avg ticket/amount/order
    """
    ql = _normalize(q)

    # Decoding HTML operators here as extra safety
    ql = ql.replace("&gt;=", ">=").replace("&gt;", ">").replace("&lt;=", "<=").replace("&lt;", "<")

    def _num(s: str) -> float:
        s = (s or "").strip()
        s = s.replace(",", "")
        s = re.sub(r"[₹$]", "", s)
        try:
            return float(s)
        except Exception:
            return float("nan")

    out = {}

    # --- 1) Symbol operators (allow optional preceding backslash) ---
    sym_specs = [
        (r"(?:spend|spent|total|cumulative)\s*([\\]*>=|[\\]*>|[\\]*<=|[\\]*<|=)\s*([₹$]?\s*[0-9][0-9,\.]*)", "spend"),
        (r"transactions?\s*([\\]*>=|[\\]*>|[\\]*<=|[\\]*<|=)\s*([₹$]?\s*[0-9][0-9,\.]*)", "transactions"),
        (r"avg(?:erage)?\s*(?:ticket|amount|order)\s*([\\]*>=|[\\]*>|[\\]*<=|[\\]*<|=)\s*([₹$]?\s*[0-9][0-9,\.]*)", "avg_ticket"),
    ]
    for pat, metric in sym_specs:
        m = re.search(pat, ql)
        if m:
            raw_op = m.group(1)
            op = raw_op.replace("\\", "")   # strip optional leading backslash
            val = _num(m.group(2))
            if not math.isnan(val):
                out[metric] = (op, val)

    # --- 2) Phrase operators (fill only if that metric not already set) ---
    if "spend" not in out:
        phrase_specs_spend = [
            (r"(?:spend|spent|total|cumulative)\s*(?:greater than|more than|over|above|exceed(?:s|ed|ing)?)\s*([₹$]?\s*[0-9][0-9,\.]*)", ">"),
            (r"(?:spend|spent|total|cumulative)\s*(?:at least|minimum|min)\s*([₹$]?\s*[0-9][0-9,\.]*)", ">="),
            (r"(?:spend|spent|total|cumulative)\s*(?:less than|under|below)\s*([₹$]?\s*[0-9][0-9,\.]*)", "<"),
            (r"(?:spend|spent|total|cumulative)\s*(?:at most|maximum|max)\s*([₹$]?\s*[0-9][0-9,\.]*)", "<="),
            (r"(?:spend|spent|total|cumulative)\s*(?:equal to|exactly)\s*([₹$]?\s*[0-9][0-9,\.]*)", "="),
        ]
        for pat, op in phrase_specs_spend:
            m = re.search(pat, ql)
            if m:
                val = _num(m.group(1))
                if not math.isnan(val):
                    out["spend"] = (op, val)
                    break

    if "transactions" not in out:
        phrase_specs_txn = [
            (r"transactions?\s*(?:greater than|more than|over|above|exceed(?:s|ed|ing)?)\s*([₹$]?\s*[0-9][0-9,\.]*)", ">"),
            (r"transactions?\s*(?:at least|minimum|min)\s*([₹$]?\s*[0-9][0-9,\.]*)", ">="),
            (r"transactions?\s*(?:less than|under|below)\s*([₹$]?\s*[0-9][0-9,\.]*)", "<"),
            (r"transactions?\s*(?:at most|maximum|max)\s*([₹$]?\s*[0-9][0-9,\.]*)", "<="),
            (r"transactions?\s*(?:equal to|exactly)\s*([₹$]?\s*[0-9][0-9,\.]*)", "="),
        ]
        for pat, op in phrase_specs_txn:
            m = re.search(pat, ql)
            if m:
                val = _num(m.group(1))
                if not math.isnan(val):
                    out["transactions"] = (op, val)
                    break

    if "avg_ticket" not in out:
        phrase_specs_aov = [
            (r"avg(?:erage)?\s*(?:ticket|amount|order)\s*(?:greater than|more than|over|above|exceed(?:s|ed|ing)?)\s*([₹$]?\s*[0-9][0-9,\.]*)", ">"),
            (r"avg(?:erage)?\s*(?:ticket|amount|order)\s*(?:at least|minimum|min)\s*([₹$]?\s*[0-9][0-9,\.]*)", ">="),
            (r"avg(?:erage)?\s*(?:ticket|amount|order)\s*(?:less than|under|below)\s*([₹$]?\s*[0-9][0-9,\.]*)", "<"),
            (r"avg(?:erage)?\s*(?:ticket|amount|order)\s*(?:at most|maximum|max)\s*([₹$]?\s*[0-9][0-9,\.]*)", "<="),
            (r"avg(?:erage)?\s*(?:ticket|amount|order)\s*(?:equal to|exactly)\s*([₹$]?\s*[0-9][0-9,\.]*)", "="),
        ]
        for pat, op in phrase_specs_aov:
            m = re.search(pat, ql)
            if m:
                val = _num(m.group(1))
                if not math.isnan(val):
                    out["avg_ticket"] = (op, val)
                    break

    return out

def parse_top_k_default(q: str, default_k: int = 10) -> int:
    m = _re2.search(r"\btop\s+(\d+)\b", _normalize(q))
    if m:
        try: return max(1, int(m.group(1)))
        except Exception: return default_k
    return default_k

def apply_thresholds(df, thresholds: dict):
    out = df.copy()
    for metric, (op, val) in thresholds.items():
        col = {'spend':'total_spend','transactions':'transactions','avg_ticket':'avg_ticket'}.get(metric)
        if not col or col not in out.columns: continue
        if op == '>': out = out[out[col] > val]
        elif op == '>=': out = out[out[col] >= val]
        elif op == '<': out = out[out[col] < val]
        elif op == '<=': out = out[out[col] <= val]
        elif op == '=': out = out[out[col] == val]
    return out
def group_and_rank(frame: pd.DataFrame, group_col: str, window=None, merchant_norm: Optional[str] = None, order: str = 'highest', top_k: int = 10, thresholds: Optional[dict] = None) -> pd.DataFrame:
    f = frame if window is None else filter_window(frame, window)
    if merchant_norm: f = filter_by_merchant(f, merchant_norm)
    if f.empty or group_col not in f.columns:
        return pd.DataFrame(columns=[group_col, 'transactions', 'total_spend', 'avg_ticket'])
    agg = (
        f.groupby(group_col, dropna=False, observed=True)['transaction_amount']
        .agg(transactions='size', total_spend='sum', avg_ticket='mean')
        .reset_index()
    )
    if thresholds: agg = apply_thresholds(agg, thresholds)
    asc = (order == 'lowest')
    agg = agg.sort_values('total_spend', ascending=asc)
    return agg.head(max(1, int(top_k))).reset_index(drop=True)

# ==================== Router processing ====================
if user_q:
    st.session_state["messages"].append({"role":"user","type":"text","content":user_q})
    st.chat_message("user").write(user_q)

    with st.chat_message("assistant"):
        q = user_q.strip()
        ql = _normalize(q)
        merchant = match_merchant_in_query(q, df)
        win = parse_time_window(q)
        win = _ensure_window(ql, win)
        accts = parse_accounts(q)
        top_k = parse_k(ql, default_k=1)
        order = detect_order(ql)
        ascending = (order == "lowest") or any(w in ql for w in ["least","minimum","min ","less ","lesser","lower"])

        if debug_mode:
            st.caption(f"DEBUG → merchant: {merchant!r}; window: {win}; top_k: {top_k}; order: {order}")

        # Greetings
        if _normalize(q) in GREETINGS:
            st.write("Hi there! 👋"); add_assistant_text("Hi there! 👋")

        # Compare intent
        elif is_compare_query(q):
            resolved_cards = resolve_cards_in_query(df, q)
            win_cmp = parse_time_window(q)
            win_cmp = _ensure_window(_normalize(q), win_cmp)
            if len(resolved_cards) >= 2:
                comp = compare_cards(df, resolved_cards, window=win_cmp, merchant_norm=merchant)
                ttl = f"{win_cmp[0]} to {win_cmp[1]}" if win_cmp else "all data"
                st.subheader(f"Compare Cards — {ttl}")
                st.caption("Comparing: " + ", ".join(resolved_cards) + (f" (merchant: {merchant})" if merchant else ""))
                if comp.empty:
                    st.write("Not Found"); add_assistant_text("Not Found")
                else:
                    st.dataframe(comp, use_container_width=True)
                    add_assistant_df(comp, caption=f"Compare Cards — {ttl}")
                    try:
                        chart_df = comp.rename(columns={"card_name":"Card", "total_spend":"Total Spend", "transactions":"Transactions", "avg_ticket":"Average Ticket"})
                        ycol = "Total Spend"
                        try:
                            # If detect_metric exists (not mandatory), use it
                            met = detect_metric(ql)  # may not exist; wrapped in try
                            ycol = {"transactions": "Transactions", "avg_ticket": "Average Ticket"}.get(met, "Total Spend")
                        except Exception:
                            pass
                        if alt is not None:
                            chart = (
                                alt.Chart(chart_df)
                                .mark_bar(color="#1f77b4")
                                .encode(
                                    x=alt.X("Card:N", sort="-y", axis=alt.Axis(labelAngle=-25)),
                                    y=alt.Y(f"{ycol}:Q", title=ycol if ycol != "Average Ticket" else "Average Ticket (₹)"),
                                    tooltip=list(chart_df.columns)
                                )
                                .properties(height=320)
                            )
                            st.altair_chart(chart, use_container_width=True)
                        else:
                            st.bar_chart(chart_df.set_index("Card")[ycol])
                        add_assistant_chart(chart_df[["Card", ycol]], "bar", caption=f"Compare Cards — {ttl}")
                    except Exception:
                        pass
            else:
                dims = parse_compare_dimensions(q, df.columns)
                comp = compare_by_multi(df, dims[:2], win_cmp)
                metric = "total_spend"
                if any(w in ql for w in TRANSACTION_WORDS): metric = "transactions"
                elif ("avg ticket" in ql) or ("average ticket" in ql) or ("aov" in ql): metric = "avg_ticket"
                asc = (detect_order(ql) == "lowest")
                k = parse_k(ql, default_k=10)
                if any(t in ql for t in ["top", "highest", "maximum", "most", "best", "worst", "lowest", "minimum"]):
                    comp = comp.sort_values(metric, ascending=asc).head(k).reset_index(drop=True)
                ttl = f"{win_cmp[0]} to {win_cmp[1]}" if win_cmp else "all data"
                st.subheader(
                    f"Compare {dims[0].replace('_',' ').title()}"
                    + (f" (Top {k})" if 'comp' in locals() and not comp.empty else "")
                    + f" — {ttl}"
                )
                st.dataframe(comp, use_container_width=True)
                add_assistant_df(comp, caption=f"Compare {dims[0]} — {ttl}")
                if not comp.empty:
                    xcol = "label" if "label" in comp.columns else comp.columns[0]
                    y_label = {"transactions": "Transactions", "avg_ticket": "Average Ticket (₹)", "total_spend": "Total Spend (₹)"}[metric]
                    y_col = metric
                    plot = comp[[xcol, y_col]].rename(columns={xcol: "Category", y_col: y_label})
                    try:
                        if alt is not None:
                            chart = (
                                alt.Chart(plot)
                                .mark_bar(color="#1f77b4")
                                .encode(
                                    x=alt.X("Category:N", sort="-y", axis=alt.Axis(labelAngle=-25)),
                                    y=alt.Y(f"{y_label}:Q", title=y_label),
                                    tooltip=list(plot.columns),
                                )
                                .properties(height=320)
                            )
                            st.altair_chart(chart, use_container_width=True)
                        else:
                            st.bar_chart(plot.set_index("Category")[y_label])
                    except Exception as e:
                        st.caption(f"Chart error: {e}")
                        st.bar_chart(plot.set_index("Category")[y_label])
                    add_assistant_chart(plot, "bar", caption=f"Compare {dims[0]} — {('Top ' + str(k)) if k else ''} {ttl}")
                else:
                    st.caption("No rows to plot after filters/Top-K.")

        # Offer list / details / eligibility
        elif any(k in ql for k in ["offer list","offers available","available offers","predefined offers","what offers","what are the offers available in the system", "what are the offers available in the system?"]):
            off = load_offers_catalog()
            if off.empty:
                st.info("No offers found in the catalog. Please add rows to your offers catalog file in the data folder.")
                add_assistant_text("No offers found in the catalog.")
            else:
                show = _display_offers(off)
                show.index = range(1, len(show) + 1)
                st.dataframe(show, use_container_width=True)
                add_assistant_df(show)

        elif ("offer" in ql and ("eligible" in ql or "eligibility" in ql)):
            try:
                off = load_offers_catalog()
                if off.empty:
                    st.info("No offers found in the catalog. Please add rows to your offers_catalog.txt/.csv file.")
                    add_assistant_text("No offers found in the catalog.")
                else:
                    m_id = re.search(r"\boffer\s*([a-z0-9_\-]+)\b", ql)
                    m_onum = re.search(r"\bo([1-9][0-9]*)\b", ql)
                    key = None
                    if m_id: key = m_id.group(1)
                    elif m_onum: key = m_onum.group(1)
                    heading, res = compute_offer_eligibility_from_catalog(df, off, key)
                    st.subheader(heading or "Offer eligibility")
                    if res is None or res.empty:
                        st.write("Not Found"); add_assistant_text("Not Found")
                    else:
                        show = res.copy()
                        # Display as "Cumulative Amount (₹)" when present
                        for c in ["total_spend","total_spend_prev_month","total_spend_last_3_months","total_spend_last_year"]:
                            if c in show.columns:
                                show = show.rename(columns={c:"Cumulative Amount (₹)"})
                                break
                        show.index = range(1, len(show) + 1)
                        st.dataframe(show, use_container_width=True)
                        add_assistant_df(show, caption=heading or "Offer eligibility")
            except Exception as e:
                st.error(f"Error while computing eligibility: {e}")
                add_assistant_text(f"Error while computing eligibility: {e}")

        # Offer recommendations (merchant-focused)
        elif (any(k in ql for k in OFFER_KEYWORDS) and any(b in ql for b in BOOST_KEYWORDS)):
            try:
                start, end, horizon, win_label = parse_future_window(q)
                with st.spinner("🧠 Thinking… creating forecast"):
                    fc_df, summary = cached_forecast_sales_counts(df, horizon_days=horizon, merchant_norm=merchant, card_name=None)
                if fc_df is None or fc_df.empty:
                    st.warning("No historical data to produce a forecast for offer evaluation.")
                    add_assistant_text("No forecast available for offer evaluation.")
                else:
                    baseline_total = float(summary.get("total_mean", 0.0))
                    avg_amount = _avg_order_value(df, merchant_focus=merchant, card_name=None, lookback_days=30)
                    st.subheader(f"Offer recommendations for **{merchant or 'all merchants'}** — {win_label}")
                    st.caption(
                        f"Baseline (next {horizon} days): **{int(round(baseline_total))}** txns"
                        f" (80% CI: {int(round(summary['total_low80']))}–{int(round(summary['total_up80']))}; "
                        f"95% CI: {int(round(summary['total_low95']))}–{int(round(summary['total_up95']))}; "
                        f"confidence: {summary['confidence_score']:.2f}; model: `{summary['model_used']}`)"
                    )
                    offers = load_offers_catalog()
                    if merchant:
                        mask = ((offers["merchants"] == "any") | (offers["merchants"].str.contains(merchant, na=False)))
                    else:
                        mask = ((offers["merchants"] == "any"))
                    offers_sel = offers[mask].copy()
                    if offers_sel.empty:
                        st.info("No merchant-specific offers found; showing global offers (if any).")
                        offers_sel = offers[offers["merchants"] == "any"].copy()
                    ranked = _rule_based_rank_offers(offers_sel, baseline_total, avg_amount, merchant, win_label, frame=df)
                    top3 = ranked.head(3).copy()
                    if not top3.empty:
                        show = top3[[
                            "id","title","hist_adj_uplift_pct","expected_uplift_pct",
                            "proj_incr_txn","est_total_cost","why_selected"
                        ]].rename(columns={
                            "id":"Offer ID","title":"Offer",
                            "hist_adj_uplift_pct":"Hist-adjusted uplift %","expected_uplift_pct":"Catalog uplift %",
                            "proj_incr_txn":"Projected incr. txns (next window)","est_total_cost":"Est. incentive cost (₹)",
                            "why_selected":"Why selected"
                        })
                        show["Hist-adjusted uplift %"] = show["Hist-adjusted uplift %"].map(lambda x: f"{x:.0f}")
                        show["Catalog uplift %"] = show["Catalog uplift %"].map(lambda x: f"{x:.0f}")
                        show["Projected incr. txns (next window)"] = show["Projected incr. txns (next window)"].map(lambda x: f"{int(round(x))}")
                        show["Est. incentive cost (₹)"] = show["Est. incentive cost (₹)"].map(lambda x: f"{int(round(x)):,}")
                        show.index = range(1, len(show) + 1)
                        st.dataframe(show, use_container_width=True)
                        add_assistant_df(show, caption=f"Top offers for {merchant or 'all'} — {win_label}")
                    else:
                        st.write("Not Found"); add_assistant_text("Not Found")
                    st.caption("Note: uplift and cost are heuristic estimates for ranking; validate with A/B tests.")
            except Exception as e:
                st.error(f"Error while generating offer recommendation: {e}")
                add_assistant_text(f"Error while generating offer recommendation: {e}")

        # Merchant ranking (Top/Worst merchants by spend)
        elif ("merchant" in ql or "merchants" in ql) and any(x in ql for x in ["top","highest","maximum","most","best","worst","lowest","minimum"]):
            try:
                win_mer = parse_time_window(q)
                win_mer = _ensure_window(ql, win_mer)
                order_m = detect_order(ql)
                asc_mer = (order_m == "lowest") or any(w in ql for w in ["least","minimum","min ","less ","lesser","lower"])
                top_k_mer = parse_k(ql, default_k=10)
                f = df if win_mer is None else filter_window(df, win_mer)
                if f.empty:
                    res = pd.DataFrame(columns=["merchant_name","transactions","total_spend","avg_ticket"])
                else:
                    res = (
                        f.groupby("merchant_name", dropna=False,observed=True)["transaction_amount"]
                        .agg(transactions="size", total_spend="sum", avg_ticket="mean")
                        .reset_index()
                        .sort_values("total_spend", ascending=asc_mer)
                    )
                res = res.head(top_k_mer).reset_index(drop=True)
                ttl = f"{win_mer[0]} to {win_mer[1]}" if win_mer else "all data"
                st.subheader(f"Merchant Ranking — {ttl}")
                if res.empty:
                    st.write("Not Found — no merchants in the selected window"); add_assistant_text("Not Found")
                else:
                    st.dataframe(res, use_container_width=True)
                    add_assistant_df(res, caption=f"Merchant Ranking — {ttl}")
                try:
                    chart_data = res[["merchant_name","total_spend"]].rename(columns={"merchant_name":"Merchant","total_spend":"Total Spend"})
                    if alt is not None:
                        chart = (
                            alt.Chart(chart_data)
                            .mark_bar(color="#1f77b4")
                            .encode(
                                x=alt.X("Merchant:N", sort="-y", axis=alt.Axis(labelAngle=-25)),
                                y=alt.Y("Total Spend:Q", title="Total Spend (₹)"),
                                tooltip=list(chart_data.columns)
                            )
                            .properties(height=320)
                        )
                        st.altair_chart(chart, use_container_width=True)
                    else:
                        st.bar_chart(chart_data.set_index("Merchant")["Total Spend"])
                except Exception:
                    st.bar_chart(chart_data.set_index("Merchant")["Total Spend"])
                add_assistant_chart(chart_data, chart_type="bar", caption=f"Merchant Ranking — {ttl}")
            except Exception as e:
                st.error(f"Error while computing merchant ranking: {e}")
                add_assistant_text(f"Error while computing merchant ranking: {e}")

        # Forecasting
        elif any(w in ql for w in ["forecast","predict","projection","estimate","outlook"]) or re.search(r"\b(next|coming|upcoming)\s+\d+\s+(day|days|week|weeks|month|months)\b", ql) or ("next month" in ql) or ("this week" in ql):
            try:
                start, end, horizon, win_label = parse_future_window(q)
                with st.spinner("🧠 Thinking… creating forecast"):
                    resolved_cards = resolve_cards_in_query(df, q)
                    card_focus = resolved_cards[0] if resolved_cards else None
                    fc_df, summary = cached_forecast_sales_counts(df, horizon_days=horizon, merchant_norm=merchant, card_name=card_focus)
                y_hist = _daily_sales_counts(df, merchant, card_focus)
                if (merchant or card_focus) and y_hist.empty:
                    scope_txt = f"{'card ' + card_focus if card_focus else 'merchant ' + merchant}"
                    st.info(f"No historical transactions found for **{scope_txt}**. Forecast defaults to a zero baseline; consider broadening the data.")
                if st.session_state.get("simple_forecast_ui", True):
                    render_forecast_response_simple(fc_df, summary, start, end, merchant or card_focus, win_label)
                else:
                    render_forecast_response(fc_df, summary, start, end, merchant or card_focus, win_label)
            except Exception as e:
                st.error(f"Error while forecasting: {e}")
                add_assistant_text(f"Error while forecasting: {e}")

        # Cumulative/top/minimum spend style
        elif "cumulative" in ql or (any(x in ql for x in ["top","highest","maximum","max","most","largest","biggest","minimum","lowest","least"]) and ("spend" in ql or "spent" in ql)):
            try:
                win_cum = parse_time_window(q)
                win_cum = _ensure_window(ql, win_cum)
                frame_cum = df if not accts else df[df["account_number"].astype(str).isin(accts)]
                res = top_accounts_total(frame_cum, window=win_cum, merchant_norm=merchant, top_k=top_k, ascending=ascending)
                if res.empty:
                    why = "No accounts matched the filters"
                    if merchant: why += f" for merchant '{merchant}'"
                    if win_cum:  why += f" between {win_cum[0]} and {win_cum[1]}"
                    st.write("Not Found"); st.caption(why); add_assistant_text("Not Found")
                else:
                    cap = (
                        f"Top {len(res)} customers by total (cumulative) spend"
                        + (f" at {merchant}" if merchant else "")
                        + (f" for {win_cum[0]} to {win_cum[1]}" if win_cum else " (all data)")
                    )
                    st.dataframe(res, use_container_width=True); st.caption(cap)
                    add_assistant_df(res, caption=cap)
            except Exception as e:
                st.error(f"Error while computing cumulative analytics: {e}")
                add_assistant_text(f"Error while computing cumulative analytics: {e}")
        # --- Priority shim: List accounts by spend threshold (+optional card & window) ---
        elif (("list" in ql and "account" in ql) or ("accounts" in ql and ("where" in ql or "who" in ql))) and (("spend" in ql) or ("cumulative" in ql)):
            try:
                thr = parse_thresholds(q)  # inside block (avoids early NameError)
                if not thr or "spend" not in thr:
                    # Let other handlers try or give a helpful nudge
                    st.write("Please include a spend threshold (e.g., 'spent > 50000' or 'greater than 50000').")
                    add_assistant_text("Missing spend threshold")
                else:
                    # 1) window
                    win_loc = parse_time_window(q)
                    win_loc = _ensure_window(ql, win_loc)

                    # 2) apply card scope if present (Prestige, etc.)
                    f = df if win_loc is None else filter_window(df, win_loc)
                    f = _apply_card_filter(f, q)

                    # 3) totals by account
                    sums = totals_by_account(f, window=None, merchant_norm=None)

                    # 4) apply spend threshold from parse_thresholds
                    op, val = thr["spend"]
                    if op == ">":    sums = sums[sums["total_spend"] >  val]
                    elif op == ">=": sums = sums[sums["total_spend"] >= val]
                    elif op == "<":  sums = sums[sums["total_spend"] <  val]
                    elif op == "<=": sums = sums[sums["total_spend"] <= val]
                    elif op == "=":  sums = sums[sums["total_spend"] == val]

                    # 5) present
                    ttl = f"{win_loc[0]} to {win_loc[1]}" if win_loc else "all data"
                    title = "Accounts with spend threshold"
                    cards_sc = resolve_cards_in_query(df, q)
                    if cards_sc:
                        title += f" — {', '.join(cards_sc)}"
                    title += f" — {ttl}"

                    if sums.empty:
                        st.write("Not Found")
                        add_assistant_text("Not Found")
                    else:
                        show = sums.sort_values("total_spend", ascending=False).reset_index(drop=True)
                        show.index = range(1, len(show)+1)
                        st.subheader(title)
                        st.dataframe(show, use_container_width=True)
                        add_assistant_df(show, caption=title)
            except Exception as e:
                st.error(f"Error while listing accounts by threshold: {e}")
                add_assistant_text(f"Error: {e}")
        # --- Priority shim: List accounts by spend threshold (+optional card & window) ---
        elif (("list" in ql and "account" in ql) or ("accounts" in ql and ("where" in ql or "who" in ql))) \
            and (("spend" in ql) or ("spent" in ql) or ("cumulative" in ql)):
            try:
                thr = parse_thresholds(q)  # inside block (avoids import-time NameError)
                if not thr or "spend" not in thr:
                    # Let other handlers try or give a helpful nudge
                    st.write("Please include a spend threshold (e.g., 'spent > 50000' or 'greater than 50000').")
                    add_assistant_text("Missing spend threshold")
                else:
                    # 1) window
                    win_loc = parse_time_window(q)
                    win_loc = _ensure_window(ql, win_loc)

                    # 2) apply card scope if present (Prestige, etc.)
                    f = df if win_loc is None else filter_window(df, win_loc)
                    f = _apply_card_filter(f, q)

                    # 3) totals by account
                    sums = totals_by_account(f, window=None, merchant_norm=None)

                    # 4) apply spend threshold
                    op, val = thr["spend"]
                    if op == ">":    sums = sums[sums["total_spend"] >  val]
                    elif op == ">=": sums = sums[sums["total_spend"] >= val]
                    elif op == "<":  sums = sums[sums["total_spend"] <  val]
                    elif op == "<=": sums = sums[sums["total_spend"] <= val]
                    elif op == "=":  sums = sums[sums["total_spend"] == val]

                    # 5) present
                    ttl = f"{win_loc[0]} to {win_loc[1]}" if win_loc else "all data"
                    title = "Accounts with spend threshold"
                    cards_sc = resolve_cards_in_query(df, q)
                    if cards_sc:
                        title += f" — {', '.join(cards_sc)}"
                    title += f" — {ttl}"

                    if sums.empty:
                        st.write("Not Found")
                        add_assistant_text("Not Found")
                    else:
                        show = sums.sort_values("total_spend", ascending=False).reset_index(drop=True)
                        show.index = range(1, len(show)+1)
                        st.subheader(title)
                        st.dataframe(show, use_container_width=True)
                        add_assistant_df(show, caption=title)
            except Exception as e:
                st.error(f"Error while listing accounts by threshold: {e}")
                add_assistant_text(f"Error: {e}")
        
        # Card-level top/worst
        elif detect_card_intent(q):
            # (A) TOP / BEST cards by sales
            if any(k in ql for k in ["best", "top", "highest", "maximum", "most"]):
                top_k_detected = parse_k(ql, default_k=1)
                win_cards = parse_time_window(q)
                win_cards = _ensure_window(ql, win_cards)
                res = top_cards_by_sales(df, window=win_cards, merchant_norm=merchant, top_k=top_k_detected, ascending=False)
                ttl = f"{win_cards[0]} to {win_cards[1]}" if win_cards else "all data"
                where_txt = f" (merchant: {merchant})" if merchant else ""
                st.subheader(f"Top Cards by Sales — {ttl}{where_txt}")
                if res.empty:
                    st.write("Not Found — check if card_name exists in your dataset"); add_assistant_text("Not Found")
                else:
                    st.dataframe(res, use_container_width=True)
                    add_assistant_df(res, caption=f"Top Cards by Sales — {ttl}{where_txt}")
                    try:
                        if alt is not None and not res.empty:
                            chart_df = res.rename(columns={"card_name":"Card","total_spend":"Total Spend"})
                            chart = (
                                alt.Chart(chart_df.head(10))
                                .mark_bar(color="#1f77b4")
                                .encode(
                                    x=alt.X("Card:N", sort="-y", axis=alt.Axis(labelAngle=-25)),
                                    y=alt.Y("Total Spend:Q", title="Total Spend (₹)"),
                                    tooltip=list(chart_df.columns)
                                ).properties(height=320)
                            )
                            st.altair_chart(chart, use_container_width=True)
                            add_assistant_chart(chart_df[["Card","Total Spend"]], "bar", caption=f"Top Cards by Sales — {ttl}{where_txt}")
                        else:
                            st.bar_chart(res.set_index("card_name")["total_spend"])
                            add_assistant_chart(
                                res[["card_name","total_spend"]].rename(columns={"card_name":"Card","total_spend":"Total Spend"}),
                                "bar", caption=f"Top Cards by Sales — {ttl}{where_txt}"
                            )
                    except Exception:
                        pass
            # (B) WORST / LOWEST cards by sales
            elif any(k in ql for k in ["worst", "lowest", "least", "minimum"]):
                top_k_detected = parse_k(ql, default_k=1)
                win_cards = parse_time_window(q)
                win_cards = _ensure_window(ql, win_cards)
                res = top_cards_by_sales(df, window=win_cards, merchant_norm=merchant, top_k=top_k_detected, ascending=True)
                ttl = f"{win_cards[0]} to {win_cards[1]}" if win_cards else "all data"
                where_txt = f" (merchant: {merchant})" if merchant else ""
                st.subheader(f"Worst Cards by Sales — {ttl}{where_txt}")
                if res.empty:
                    st.write("Not Found — check if card_name exists in your dataset"); add_assistant_text("Not Found")
                else:
                    st.dataframe(res, use_container_width=True)
                    add_assistant_df(res, caption=f"Worst Cards by Sales — {ttl}{where_txt}")

            # (C) BOOST — offer recommendations for a specific card
            elif any(b in ql for b in BOOST_KEYWORDS):
                resolved_cards = resolve_cards_in_query(df, q)
                card_target = resolved_cards[0] if resolved_cards else None
                start, end, horizon, win_label = parse_future_window(q)
                fc_df, summary = cached_forecast_sales_counts(
                    df, horizon_days=horizon, merchant_norm=None, card_name=card_target
                )
                baseline_total = float(summary.get("total_mean", 0.0))
                avg_amount = _avg_order_value(df, merchant_focus=None, card_name=card_target, lookback_days=30)
                focus_merchants = []  # placeholder (top merchants for card)
                offers = load_offers_catalog()
                if offers.empty:
                    st.info("No offers found in the catalog. Please add rows to your offers catalog file in the data folder.")
                    add_assistant_text("No offers found in the catalog.")
                else:
                    if focus_merchants:
                        mask = (offers["merchants"].eq("any")) | (offers["merchants"].apply(lambda x: any(m in str(x) for m in focus_merchants)))
                        offers_sel = offers[mask].copy()
                    else:
                        offers_sel = offers.copy()
                    ranked = _rule_based_rank_offers(offers_sel, baseline_total, avg_amount, focus_merchants or None, win_label, frame=df)
                    top3 = ranked.head(3).copy()
                    if not top3.empty:
                        show = top3[[
                            "id","title","hist_adj_uplift_pct","expected_uplift_pct",
                            "proj_incr_txn","est_total_cost","why_selected"
                        ]].rename(columns={
                            "id":"Offer ID","title":"Offer",
                            "hist_adj_uplift_pct":"Hist-adjusted uplift %","expected_uplift_pct":"Catalog uplift %",
                            "proj_incr_txn":"Projected incr. txns (next window)","est_total_cost":"Est. incentive cost (₹)",
                            "why_selected":"Why selected"
                        })
                        show["Hist-adjusted uplift %"] = show["Hist-adjusted uplift %"].map(lambda x: f"{x:.0f}")
                        show["Catalog uplift %"] = show["Catalog uplift %"].map(lambda x: f"{x:.0f}")
                        show["Projected incr. txns (next window)"] = show["Projected incr. txns (next window)"].map(lambda x: f"{int(round(x))}")
                        show["Est. incentive cost (₹)"] = show["Est. incentive cost (₹)"].map(lambda x: f"{int(round(x)):,}")
                        show.index = range(1, len(show)+1)
                        title_focus = f" for **{card_target}**" if card_target else ""
                        st.subheader(f"Top offers{title_focus} — {win_label}")
                        st.caption(
                            f"Baseline (next {horizon} days): **{int(round(baseline_total))}** txns "
                            f"(80% CI: {int(round(summary['total_low80']))}–{int(round(summary['total_up80']))}; "
                            f"95% CI: {int(round(summary['total_low95']))}–{int(round(summary['total_up95']))}; "
                            f"confidence: {summary['confidence_score']:.2f}; model: `{summary['model_used']}`)"
                        )
                        st.dataframe(show, use_container_width=True)
                        add_assistant_df(show, caption=f"Top offers for {card_target or 'all cards'} — {win_label}")
                    else:
                        st.write("No relevant offers found for this card and window."); add_assistant_text("No offers found")
            # (D) Fallback — scoped metric (card + optional merchant + timeframe)
            else:
                win_sc = parse_time_window(q)
                win_sc = _ensure_window(ql, win_sc)
                f = df if win_sc is None else filter_window(df, win_sc)
                f = filter_by_merchant(f, merchant)
                cards_sc = resolve_cards_in_query(df, q)
                if cards_sc:
                    try:
                        f = f[f["card_name"].astype(str).str.lower().isin([c.lower() for c in cards_sc])]
                    except Exception:
                        pass
                if any(w in ql for w in TRANSACTION_WORDS):
                    val = int(len(f)); st.write(str(val)); add_assistant_text(str(val))
                elif ("avg ticket" in ql) or ("average ticket" in ql) or ("aov" in ql):
                    val = float(f["transaction_amount"].mean()) if not f.empty else 0.0
                    st.write(f"{val:.2f}"); add_assistant_text(f"{val:.2f}")
                else:
                    val = float(f["transaction_amount"].sum()) if not f.empty else 0.0
                    st.write(f"{val:.2f}"); add_assistant_text(f"{val:.2f}")

        # === NEW: List accounts by spend threshold (+optional card & window) ===
        elif (("list" in ql and "account" in ql) or ("accounts" in ql and "list" in ql) or ("accounts" in ql and "who" in ql)) and ("spend" in ql):
            try:
                thr = parse_thresholds(q)  # inside the block
                if not thr or "spend" not in thr:
                    st.write("Please include a spend threshold (e.g., 'spent > 8000')."); add_assistant_text("Missing spend threshold")
                else:
                    win_loc = parse_time_window(q); win_loc = _ensure_window(ql, win_loc)
                    f = df if win_loc is None else filter_window(df, win_loc)
                    f = _apply_card_filter(f, q)
                    sums = totals_by_account(f, window=None, merchant_norm=None)
                    if not sums.empty:
                        op, val = thr["spend"]
                        if op == ">":    sums = sums[sums["total_spend"] >  val]
                        elif op == ">=": sums = sums[sums["total_spend"] >= val]
                        elif op == "<":  sums = sums[sums["total_spend"] <  val]
                        elif op == "<=": sums = sums[sums["total_spend"] <= val]
                        elif op == "=":  sums = sums[sums["total_spend"] == val]
                    ttl = f"{win_loc[0]} to {win_loc[1]}" if win_loc else "all data"
                    title = "Accounts with spend threshold"
                    cards_sc = resolve_cards_in_query(df, q)
                    if cards_sc: title += f" — {', '.join(cards_sc)}"
                    title += f" — {ttl}"
                    if sums.empty:
                        st.write("Not Found"); add_assistant_text("Not Found")
                    else:
                        show = sums.sort_values("total_spend", ascending=False).reset_index(drop=True)
                        show.index = range(1, len(show)+1)
                        st.subheader(title)
                        st.dataframe(show, use_container_width=True)
                        add_assistant_df(show, caption=title)
            except Exception as e:
                st.error(f"Error while listing accounts by threshold: {e}")
                add_assistant_text(f"Error: {e}")

        # === NEW: Count accounts whose cumulative spend meets a threshold ===
        elif (("how many" in ql or "count" in ql or "number of" in ql) and "account" in ql and ("spend" in ql)):
            try:
                thr = parse_thresholds(q)
                if not thr or "spend" not in thr:
                    st.write("Please specify a spend threshold (e.g., cumulative > 1000)."); add_assistant_text("Missing spend threshold")
                else:
                    win_loc = parse_time_window(q); win_loc = _ensure_window(ql, win_loc)
                    f = df if win_loc is None else filter_window(df, win_loc)
                    sums = totals_by_account(f, window=None, merchant_norm=None)
                    if sums.empty:
                        st.write("0"); add_assistant_text("0")
                    else:
                        op, val = thr["spend"]
                        if op == ">":    sums = sums[sums["total_spend"] >  val]
                        elif op == ">=": sums = sums[sums["total_spend"] >= val]
                        elif op == "<":  sums = sums[sums["total_spend"] <  val]
                        elif op == "<=": sums = sums[sums["total_spend"] <= val]
                        elif op == "=":  sums = sums[sums["total_spend"] == val]
                        n = int(len(sums))
                        st.write(str(n)); add_assistant_text(str(n))
            except Exception as e:
                st.error(f"Error while counting accounts by cumulative spend: {e}")
                add_assistant_text("Error")

        # === NEW: account-specific sums / counts in optional time window ===
        elif (("how much" in ql or "sum" in ql or "spent" in ql or "spend" in ql or "transactions" in ql or "transaction" in ql or "sale" in ql or "sales" in ql)
              and (re.search(r"\b[A-Za-z]\d{6,}\b", q) or "account" in ql or "by" in ql)):
            try:
                win_loc = parse_time_window(q); win_loc = _ensure_window(ql, win_loc)
                accts_list = parse_accounts(q)
                f = df if win_loc is None else filter_window(df, win_loc)
                if acpts := accts_list:
                    f = f[f["account_number"].astype(str).isin(acpts)]
                # "how many transaction"
                if any(w in ql for w in TRANSACTION_WORDS) and ("how many" in ql or "count" in ql or "number of" in ql):
                    n = int(len(f)); st.write(str(n)); add_assistant_text(str(n))
                elif ("how much" in ql or "sum" in ql or "spent" in ql or "spend" in ql):
                    total = float(f["transaction_amount"].sum()) if not f.empty else 0.0
                    st.write(f"{total:.2f}"); add_assistant_text(f"{total:.2f}")
                else:
                    n = int(len(f)); st.write(str(n)); add_assistant_text(str(n))
            except Exception as e:
                st.error(f"Error while computing account-specific metric: {e}")
                add_assistant_text("Error")

        # === NEW: which account has highest/lowest cumulative spend (optional merchant & window) ===
        elif ("which account" in ql) and (("highest" in ql or "maximum" in ql or "max " in ql) or ("lowest" in ql or "minimum" in ql or "min " in ql)) and ("spend" in ql):
            try:
                win_loc = parse_time_window(q); win_loc = _ensure_window(ql, win_loc)
                asc = any(w in ql for w in ["lowest","minimum","min "])
                merch_norm = match_merchant_in_query(q, df)
                f = df if win_loc is None else filter_window(df, win_loc)
                f = filter_by_merchant(f, merch_norm)
                sums = totals_by_account(f, window=None, merchant_norm=None)
                if sums.empty:
                    st.write("Not Found"); add_assistant_text("Not Found")
                else:
                    row = sums.sort_values("total_spend", ascending=asc).head(1).iloc[0]
                    acc = str(row["account_number"]); val = float(row["total_spend"])
                    st.write(f"{acc} ({_fmt_money_int(val)})")
                    add_assistant_text(f"{acc} ({int(round(val))})")
            except Exception as e:
                st.error(f"Error while finding top/lowest account by cumulative spend: {e}")
                add_assistant_text("Error")

        # === NEW: which account has max/min transaction count (optionally with window/merchant) ===
        elif (("which account" in ql) and ("transaction" in ql or "transactions" in ql)) or ("maximum and minimum" in ql and "transaction" in ql):
            try:
                win_loc = parse_time_window(q); win_loc = _ensure_window(ql, win_loc)
                merch_norm = match_merchant_in_query(q, df)
                f = df if win_loc is None else filter_window(df, win_loc)
                f = filter_by_merchant(f, merch_norm)
                if f.empty:
                    st.write("Not Found"); add_assistant_text("Not Found")
                else:
                    g = f.groupby("account_number", dropna=False)["transaction_date"].size().reset_index(name="transactions")
                    g = g.sort_values("transactions", ascending=False)
                    top_acc = str(g.iloc[0]["account_number"]); top_n = int(g.iloc[0]["transactions"])
                    min_row = g.sort_values("transactions", ascending=True).iloc[0]
                    min_acc = str(min_row["account_number"]); min_n = int(min_row["transactions"])
                    if "maximum and minimum" in ql:
                        st.write(f"Max: {top_acc} ({top_n}) | Min: {min_acc} ({min_n})")
                        add_assistant_text(f"Max: {top_acc} ({top_n}) | Min: {min_acc} ({min_n})")
                    else:
                        st.write(f"{top_acc} ({top_n} transactions)")
                        add_assistant_text(f"{top_acc} ({top_n})")
            except Exception as e:
                st.error(f"Error while computing max/min transactions by account: {e}")
                add_assistant_text("Error")

        # === Scoped metric handler (merchant + optional card + timeframe) ===
        elif is_list_intent(ql):
            merchant_text = match_merchant_in_query(q, df)
            if not merchant_text:
                m_raw = re.search(r"\b(?:of|for|at|on)\s+([a-zA-Z0-9&\-\.\s]+)", q, re.I)
                merchant_text = m_raw.group(1).strip() if m_raw else None
            if not merchant_text:
                respond_not_available("merchant", "data")
            else:
                any_tf = bool(re.search(r"\bany\s+time\s*frame\b|\bany\s+timeframe\b", ql))
                win_loc = None if any_tf else parse_time_window(q)
                win_loc = _ensure_window(ql, win_loc)
                if win_loc is None and re.search(r"\bday\b", ql): win_loc = today_window()
                tx = transactions_list_by_merchant(df, merchant_text, window=win_loc, limit=300)
                if tx is None or tx.empty:
                    respond_not_available(merchant_text, "data")
                else:
                    title = f"Transaction List — {merchant_text}"
                    if win_loc: title += f" ({win_loc[0]} to {win_loc[1]})"
                    st.subheader(title)
                    st.dataframe(tx, use_container_width=True)
                    add_assistant_df(tx, caption=title)

        elif is_count_intent(ql):
            win_loc = parse_time_window(q)
            win_loc = _ensure_window(ql, win_loc)
            merch_norm = match_merchant_in_query(q, df)
            m_raw = re.search(r"\b(?:of|for|at|on)\s+([a-zA-Z0-9&\-\.\s]+)", q, re.I)
            merchant_label = (m_raw.group(1).strip() if m_raw else "").lower() or None
            f = df if win_loc is None else filter_window(df, win_loc)
            f = filter_by_merchant(f, merch_norm or (_norm_brand(merchant_label) if merchant_label else None))
            n = int(len(f))
            if (merchant_label or merch_norm) and n == 0:
                respond_not_available(merchant_label or merch_norm, "data")
            else:
                st.write(str(n)); add_assistant_text(str(n))

        elif (("spend" in ql) or ("avg ticket" in ql) or ("average ticket" in ql) or any(w in ql for w in TRANSACTION_WORDS)) and ((" at " in ql or " on " in ql or " for " in ql)) and not any(k in ql for k in ["top", "lowest", "worst", "best", "compare", "forecast", "offer", "projected", "probability"]):
            # 1) Resolve time window
            win_sc = parse_time_window(q)
            win_sc = _ensure_window(ql, win_sc)
            f = df if win_sc is None else filter_window(df, win_sc)
            # 2) Merchant scope
            f = filter_by_merchant(f, merchant)
            # 3) Optional MCC filter
            m_mcc = re.search(r"\bmcc\s*(\d{3,4})\b", ql)
            if m_mcc and "mcc_code" in f.columns:
                try:
                    code = int(m_mcc.group(1))
                    f["mcc_code"] = f["mcc_code"].astype("Int64")
                    f = f[f["mcc_code"] == code]
                except Exception:
                    pass
            # 4) Card scope
            cards_sc = resolve_cards_in_query(df, q)
            if cards_sc:
                try:
                    f = f[f["card_name"].astype(str).str.lower().isin([c.lower() for c in cards_sc])]
                except Exception:
                    pass
            # 5) Compute metric
            if any(w in ql for w in TRANSACTION_WORDS):
                val = int(len(f)); st.write(str(val)); add_assistant_text(str(val))
            elif "avg ticket" in ql or "average ticket" in ql or "aov" in ql:
                val = float(f["transaction_amount"].mean()) if not f.empty else 0.0
                st.write(f"{val:.2f}"); add_assistant_text(f"{val:.2f}")
            else:
                val = float(f["transaction_amount"].sum()) if not f.empty else 0.0
                st.write(f"{val:.2f}"); add_assistant_text(f"{val:.2f}")

        # Probability / Propensity
        elif any(w in ql for w in PROB_WORDS):
            start, end, horizon, win_label = parse_future_window(q)
            accts = parse_accounts(q)
            want_all = any(kw in _normalize(q) for kw in [" all ", "all account", "all customer", "everyone"])
            accounts = None if want_all or not accts else accts
            with st.spinner("🧮 Computing purchase propensity"):
                prob = probability_for_accounts(df, accounts, merchant, horizon_days=horizon, lookback_days=180)
            no_txn = detect_no_txn_intent(q)
            mode, thr = parse_probability_threshold(q)
            metric_col = "prob_zero" if no_txn else "probability"
            if no_txn and mode is None: mode, thr = "at_least", 0.80
            if mode == "at_least":
                prob = prob[prob[metric_col] >= float(thr)]
            elif mode == "at_most":
                prob = prob[prob[metric_col] <= float(thr)]
            prob = prob.sort_values(metric_col, ascending=False).reset_index(drop=True)
            if "top" in _normalize(q):
                m_top = re.search(r"\btop\s+(\d+)\b", _normalize(q))
                if m_top:
                    k = max(1, int(m_top.group(1)))
                    prob = prob.head(k)
            if accts and len(accts) == 1 and not want_all and not no_txn and not prob.empty:
                p = float(prob["probability"].iloc[0])
                st.write(f"**Probability** for `{accts[0]}` to make at least one purchase "
                         f"{('with **'+merchant+'** ' ) if merchant else ''}in **{win_label}**: **{p*100:.1f}%**")
                add_assistant_text(f"{p*100:.1f}%")
            if not prob.empty:
                show_cols = ["account_number","probability","prob_zero","exp_orders","lambda_per_day","avg_amount","txn_count","first_txn"]
                show = prob[show_cols].copy()
                show["probability"] = show["probability"].map(lambda x: f"{x*100:.1f}%")
                show["prob_zero"] = show["prob_zero"].map(lambda x: f"{x*100:.1f}%")
                show["exp_orders"] = show["exp_orders"].map(lambda x: f"{x:.2f}")
                show["avg_amount"] = show["avg_amount"].map(lambda x: f"₹{x:,.0f}")
                show["lambda_per_day"] = show["lambda_per_day"].map(lambda x: f"{x:.4f}")
                st.dataframe(show, use_container_width=True)
                lbl = "no transactions" if no_txn else "≥1 transaction"
                thr_txt = f" (threshold {'≥' if mode=='at_least' else '≤'}{int(thr*100)}%)" if mode else ""
                st.caption(f"Purchase propensity — {merchant or 'any merchant'} — {win_label}: probability of {lbl}{thr_txt}.")
                add_assistant_df(show, caption=f"Propensity — {merchant or 'any'} — {win_label}")
            else:
                st.write("Not Found"); st.caption(f"No accounts matched {'no-transaction ' if no_txn else ''}filter"); add_assistant_text("Not Found")

        # Projected spend (future Top‑N)
        elif (any(t in ql for t in ["next","coming","upcoming","tomorrow","this week"]) or re.search(r"\bnext\s+\d+\s+(day|days|week|weeks|month|months)\b", ql)) and ("top" in ql) and ("spend" in ql or "spent" in ql) and ("customer" in ql or "account" in ql or "users" in ql):
            start, end, horizon, win_label = parse_future_window(q)
            accts = parse_accounts(q) or None
            with st.spinner("📈 Projecting expected spend"):
                proj = projected_spend_for_accounts(df, accts, merchant, horizon_days=horizon, lookback_days=180)
            if top_k and top_k > 0:
                proj = proj.head(top_k)
            if proj.empty:
                st.write("Not Found"); add_assistant_text("Not Found")
            else:
                show = proj[["account_number","expected_spend","exp_orders","probability","avg_amount","lambda_per_day"]].copy()
                show["expected_spend"] = show["expected_spend"].map(lambda x: f"₹{int(round(x)):,}")
                show["exp_orders"] = show["exp_orders"].map(lambda x: f"{x:.2f}")
                show["probability"] = show["probability"].map(lambda x: f"{x*100:.1f}%")
                show["avg_amount"] = show["avg_amount"].map(lambda x: f"₹{x:,.0f}")
                show["lambda_per_day"] = show["lambda_per_day"].map(lambda x: f"{x:.4f}")
                st.dataframe(show, use_container_width=True)
                st.caption(f"Projected spend — {merchant or 'all merchants'} — {win_label} (lookback 180d)")
                add_assistant_df(show, caption=f"Projected spend — {merchant or 'all merchants'} — {win_label}")

        # Dynamic ranking by dimension (account/card/mcc) with thresholds
        elif ("top" in ql or "highest" in ql or "maximum" in ql or "most" in ql or "best" in ql or "worst" in ql or "lowest" in ql or "minimum" in ql) and ("account" in ql or "accounts" in ql or "card" in ql or "cards" in ql or "mcc" in ql or "category" in ql or "categories" in ql):
            try:
                win_dyn = parse_time_window(q)
                win_dyn = _ensure_window(ql, win_dyn)
                order = detect_order(ql)
                top_k_dyn = parse_k(ql, default_k=10)
                thresholds = parse_thresholds(q)
                # Determine dimension
                if "account" in ql or "accounts" in ql: group_col, title = "account_number", "Accounts"
                elif "card" in ql or "cards" in ql: group_col, title = "card_name", "Cards"
                else: group_col, title = "mcc_code", "MCC"
                # Pre-filter by window, merchant, and card
                f_base = df
                if win_dyn is not None: f_base = filter_window(f_base, win_dyn)
                if merchant: f_base = filter_by_merchant(f_base, merchant)
                f_base = _apply_card_filter(f_base, q)
                res = group_and_rank(f_base, group_col, window=None, merchant_norm=None, order=order, top_k=top_k_dyn, thresholds=thresholds)
                ttl = f"{win_dyn[0]} to {win_dyn[1]}" if win_dyn else "all data"
                st.subheader(f"Top {title} — {ttl}" + (f" (merchant: {merchant})" if merchant else ""))
                if res.empty:
                    st.write("Not Found"); add_assistant_text("Not Found")
                else:
                    st.dataframe(res, use_container_width=True)
                    add_assistant_df(res, caption=f"Top {title} — {ttl}")
                    try:
                        xcol = title[:-1] if title.endswith('s') else title
                        plot = res[[group_col, 'total_spend']].copy()
                        plot.columns = [xcol.title(), 'Total Spend']
                        if alt is not None:
                            chart = (
                                alt.Chart(plot)
                                .mark_bar(color="#1f77b4")
                                .encode(
                                    x=alt.X(f"{xcol.title()}:N", sort="-y", axis=alt.Axis(labelAngle=-25)),
                                    y=alt.Y("Total Spend:Q", title="Total Spend (₹)")
                                )
                                .properties(height=320)
                            )
                            st.altair_chart(chart, use_container_width=True)
                        else:
                            st.bar_chart(plot.set_index(xcol.title())["Total Spend"])
                        add_assistant_chart(plot, "bar", caption=f"Top {title} — {ttl}")
                    except Exception:
                        pass
            except Exception as e:
                st.error(f"Error while computing dynamic ranking: {e}")
                add_assistant_text(f"Error while computing dynamic ranking: {e}")

        # ---------- Generic Insights ----------
        elif any(k in ql for k in ["insight", "insights", "overview", "summary", "analysis","insight info", "insight of data", "info of data", "get the insight info of data"]):
            try:
                # Define windows: Last Month (LM) and Year-to-Date (YTD)
                lm_start, lm_end = prev_month_window()
                ytd_start, ytd_end = this_year_window()
                f_lm = filter_window(df, (lm_start, lm_end))
                f_ytd = filter_window(df, (ytd_start, ytd_end))
                # KPIs: Spend & Transactions
                lm_spend = float(f_lm["transaction_amount"].sum()) if not f_lm.empty else 0.0
                ytd_spend = float(f_ytd["transaction_amount"].sum()) if not f_ytd.empty else 0.0
                lm_txn = int(len(f_lm)) if not f_lm.empty else 0
                ytd_txn = int(len(f_ytd)) if not f_ytd.empty else 0
                def _pint(x): 
                    try: return _fmt_int(x)
                    except Exception: return f"{int(round(float(x))):,}"
                def _pmoney(x):
                    try: return "₹" + _fmt_int(x)
                    except Exception: return f"₹{int(round(float(x))):,}"
                # Top 3 merchants/cards (last month)
                if not f_lm.empty:
                    top_merch = (
                        f_lm.groupby("merchant_name", dropna=False,observed=True)["transaction_amount"]
                        .sum().sort_values(ascending=False).head(3).reset_index(name="Total Spend")
                    )
                    top_cards = (
                        f_lm.groupby("card_name", dropna=False,observed=True)["transaction_amount"]
                        .sum().sort_values(ascending=False).head(3).reset_index(name="Total Spend")
                    )
                else:
                    import pandas as _pd
                    top_merch = _pd.DataFrame(columns=["merchant_name","Total Spend"])
                    top_cards = _pd.DataFrame(columns=["card_name","Total Spend"])
                # Spend trend (last 90 days)
                import pandas as _pd
                from datetime import timedelta as _td
                trend_start = _pd.to_datetime(TODAY) - _td(days=89)
                f90 = df[df["transaction_date"] >= _pd.to_datetime(trend_start)]
                if not f90.empty:
                    daily = (
                        f90.assign(_day=_pd.to_datetime(f90["transaction_date"]).dt.date)
                        .groupby("_day", dropna=False)["transaction_amount"].sum().reset_index()
                    )
                    daily.columns = ["date", "total_spend"]
                    daily["date"] = _pd.to_datetime(daily["date"])
                else:
                    daily = _pd.DataFrame(columns=["date","total_spend"])
                # Render Summary
                st.subheader("📊 Insights Dashboard")
                st.caption(f"Last Month: **{lm_start} → {lm_end}** \n YTD: **{ytd_start} → {ytd_end}**")
                c1, c2, c3, c4 = st.columns(4)
                with c1: st.metric("LM Total Spend", _pmoney(lm_spend))
                with c2: st.metric("YTD Total Spend", _pmoney(ytd_spend))
                with c3: st.metric("LM Transactions", _pint(lm_txn))
                with c4: st.metric("YTD Transactions", _pint(ytd_txn))
                c5, c6 = st.columns(2)
                with c5:
                    st.markdown("**Top 3 Merchants (Last Month)**")
                    if not top_merch.empty:
                        tm_show = top_merch.copy()
                        tm_show["Total Spend"] = tm_show["Total Spend"].map(_pmoney)
                        tm_show.index = range(1, len(tm_show) + 1)
                        st.dataframe(tm_show, use_container_width=True)
                        add_assistant_df(top_merch, caption="Top 3 Merchants (Last Month)")
                    else:
                        st.write("Not Found")
                with c6:
                    st.markdown("**Top 3 Cards (Last Month)**")
                    if not top_cards.empty:
                        tc_show = top_cards.copy()
                        tc_show["Total Spend"] = tc_show["Total Spend"].map(_pmoney)
                        tc_show.index = range(1, len(tc_show) + 1)
                        st.dataframe(tc_show, use_container_width=True)
                        add_assistant_df(top_cards, caption="Top 3 Cards (Last Month)")
                    else:
                        st.write("Not Found")
                # Spend trend chart (last 90 days) + persistence
                st.markdown("**Spend Trend — Last 90 Days**")
                if not daily.empty:
                    try:
                        if alt is not None:
                            chart_df = daily.rename(columns={"date":"Date","total_spend":"Total Spend"})
                            line = alt.Chart(chart_df).mark_line(color="#1f77b4").encode(x=alt.X("Date:T", title="Date"), y=alt.Y("Total Spend:Q", title="Total Spend (₹)"))
                            pts = alt.Chart(chart_df).mark_point(color="#1f77b4").encode(x="Date:T", y="Total Spend:Q", tooltip=list(chart_df.columns))
                            st.altair_chart((line + pts).properties(height=280), use_container_width=True)
                        else:
                            st.line_chart(daily.set_index("date")["total_spend"])
                    except Exception:
                        st.line_chart(daily.set_index("date")["total_spend"])
                    persist_df = daily.rename(columns={"date":"Date","total_spend":"Total Spend"})
                    add_assistant_chart(persist_df, chart_type="line", caption="Spend Trend — Last 90 Days")
                else:
                    st.write("No data available for the last 90 days.")
                add_assistant_text(
                    f"Insights — LM Spend { _pmoney(lm_spend) }, YTD Spend { _pmoney(ytd_spend) }, "
                    f"LM Txns { _pint(lm_txn) }, YTD Txns { _pint(ytd_txn) }."
                )
            except Exception as e:
                st.error(f"Error generating insights: {e}")
                add_assistant_text("Error generating insights.")

        # Distincts, Counts, Totals
        else:
            handled = False
            if not handled and ("distinct" in ql or "unique" in ql or "different" in ql):
                if "merchant" in ql:
                    if any(x in ql for x in ["how many","count","number of"]):
                        n = df["merchant_name"].nunique()
                        st.write(str(int(n))); add_assistant_text(str(int(n)))
                    else:
                        uniq = df["merchant_name"].dropna().drop_duplicates().sort_values().reset_index(drop=True)
                        out = pd.DataFrame({"merchant_name": uniq})
                        out.index = range(1, len(out) + 1)
                        st.dataframe(out, use_container_width=True)
                        add_assistant_df(out)
                elif any(x in ql for x in ["account","accounts"]):
                    if any(x in ql for x in ["how many","count","number of"]):
                        n = df["account_number"].nunique()
                        st.write(str(int(n))); add_assistant_text(str(int(n)))
                    else:
                        uniq = df["account_number"].dropna().drop_duplicates().sort_values().reset_index(drop=True)
                        out = pd.DataFrame({"account_number": uniq})
                        out.index = range(1, len(out) + 1)
                        st.dataframe(out, use_container_width=True)
                        add_assistant_df(out)
                handled = True

            if not handled and (any(x in ql for x in ["how many","count","number of"]) and any(w in ql for w in TRANSACTION_WORDS)):
                f = df if win is None else filter_window(df, win)
                f = filter_by_merchant(f, merchant)
                if accts:
                    f = f[f["account_number"].astype(str).isin(accts)]
                st.write(str(int(len(f)))); add_assistant_text(str(int(len(f))))
                handled = True

            if not handled and (any(x in ql for x in ["minimum","lowest","min ","maximum","highest","max "]) and any(w in ql for w in TRANSACTION_WORDS)):
                f = df if win is None else filter_window(df, win)
                f = filter_by_merchant(f, merchant)
                if accts:
                    f = f[f["account_number"].astype(str).isin(accts)]
                if f.empty:
                    st.write("Not Found"); add_assistant_text("Not Found")
                else:
                    if "minimum" in ql or "lowest" in ql or "min " in ql:
                        val = float(f["transaction_amount"].min())
                        st.write(f"{val:.2f}"); add_assistant_text(f"{val:.2f}")
                    else:
                        val = float(f["transaction_amount"].max())
                        st.write(f"{val:.2f}"); add_assistant_text(f"{val:.2f}")
                handled = True

            if not handled and ("which account" in ql) and ("highest" in ql) and any(w in ql for w in TRANSACTION_WORDS):
                f = df if win is None else filter_window(df, win)
                f = filter_by_merchant(f, merchant)
                if accts:
                    f = f[f["account_number"].astype(str).isin(accts)]
                if f.empty:
                    st.write("Not Found"); add_assistant_text("Not Found")
                else:
                    g = f.groupby("account_number", dropna=False)["transaction_date"].size().sort_values(ascending=False)
                    acc = str(g.index[0]); cnt = int(g.iloc[0])
                    st.write(f"{acc} ({cnt} transactions)"); add_assistant_text(f"{acc} ({cnt} transactions)")
                handled = True

            if not handled and ("spend" in ql or ql.startswith("sum ")):
                f = df if win is None else filter_window(df, win)
                f = filter_by_merchant(f, merchant)
                if accts:
                    f = f[f["account_number"].astype(str).isin(accts)]
                total = float(f["transaction_amount"].sum()) if not f.empty else 0.0
                st.write(f"{total:.2f}"); add_assistant_text(f"{total:.2f}")
                handled = True

            if not handled:
                st.write("I don't know"); add_assistant_text("I don't know")
