# ============================================================
# app.py  (Streamlit)
# Fleet Accident Risk – Explainability Dashboard
#
# - Loads:
#     artifacts/model.pt
#     artifacts/calib.json
#     artifacts/tokenizer_artifacts.json   (NO pickle)
#
# - Uses:
#     Transformer + [CLS] pooling + exposure-aware hazard head
#     Attention attribution (CLS attention)
#     Bucket calibration (underwriting tiers)
#     ChatGPT explainability agent (OpenAI Responses API)
#
# Run:
#   pip install streamlit openai torch pandas numpy
#   export OPENAI_API_KEY="..."
#   streamlit run app.py
# ============================================================

import os
import json
import math
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

from openai import OpenAI
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
# Try multiple locations for .env file
env_locations = [
    os.path.join(os.path.dirname(__file__), '.env'),  # Same directory as script
    os.path.join(os.getcwd(), '.env'),                # Current working directory
    '/Users/shadirmohammed/Nirvana-Code/nirvana/src/ds/shadir/.env'  # Absolute path
]

env_loaded = False
for env_path in env_locations:
    if os.path.exists(env_path):
        load_dotenv(env_path, override=True)
        print(f"✓ Loaded .env from: {env_path}")
        env_loaded = True
        break

if not env_loaded:
    print("⚠️ No .env file found, checking system environment variables only")

# ----------------------------
# Streamlit config
# ----------------------------
st.set_page_config(
    page_title="Fleet Accident Risk – Explainability",
    page_icon="🚚",
    layout="wide",
)

# ----------------------------
# Paths
# ----------------------------
ART_DIR = "artifacts"
MODEL_PT = os.path.join(ART_DIR, "model.pt")
CALIB_JS = os.path.join(ART_DIR, "calib.json")
TOK_ART = os.path.join(ART_DIR, "tokenizer_artifacts.json")

DTYPE_F = torch.float32

# ----------------------------
# Device (Mac MPS supported)
# ----------------------------
def get_device():
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

DEVICE = get_device()

# ============================================================
# Tokenizer class (must match training implementation)
# ============================================================
class TelematicsTokenizerV2:
    PAD = "[PAD]"
    CLS = "[CLS]"

    def __init__(
        self,
        id_cols,
        label_col="ACCIDENT_FREQUENCY",
        max_len=128,
        n_value_bins=16,
        eps=1e-8,
        cap_norm=50.0,
        scale=10.0,
        topk_state=8,
        topk_hour=6,
        topk_road=3,
        sample_rows=20000,
    ):
        self.id_cols = set(id_cols)
        self.label_col = label_col
        self.max_len = max_len
        self.n_value_bins = n_value_bins
        self.eps = eps
        self.cap_norm = cap_norm
        self.scale = scale
        self.topk_state = topk_state
        self.topk_hour = topk_hour
        self.topk_road = topk_road
        self.sample_rows = sample_rows

        self.vocab = {self.PAD: 0, self.CLS: 1}
        self.inv_vocab = None
        self.bin_edges = {}

    def _infer_feature_cols(self, df):
        ignore = self.id_cols.union({self.label_col})
        return [c for c in df.columns if c not in ignore]

    def _is_distance(self, col):
        c = col.upper()
        return c.startswith(("DISTANCE_", "CONT_DISTANCE_"))

    def _is_duration(self, col):
        return col.upper().startswith("DURATION_")

    def _is_countish(self, col):
        c = col.upper()
        return c.startswith("HALT_") or c.startswith("COUNT_") or "COUNT_DAYS" in c

    def _row_exposure(self, row):
        td = row.get("TOTAL_DISTANCE_V1_0", np.nan)
        tdur = row.get("TOTAL_DURATION_V1_0", np.nan)
        days = row.get("TOTAL_ACTIVE_DAYS_V1_0", np.nan)

        td = float(td) if np.isfinite(td) else None
        tdur = float(tdur) if np.isfinite(tdur) else None
        days = float(days) if np.isfinite(days) else None
        return td, tdur, days

    def _normalize(self, col, val, row):
        td, tdur, days = self._row_exposure(row)

        if self._is_distance(col):
            denom = td if (td is not None and td > 0) else 1.0
            return val / (denom + self.eps)

        if self._is_duration(col):
            denom = tdur if (tdur is not None and tdur > 0) else 1.0
            return val / (denom + self.eps)

        if self._is_countish(col):
            if td is not None and td > 0:
                denom = td / 100.0
                return val / (denom + self.eps)
            if days is not None and days > 0:
                return val / (days + self.eps)
            return val

        return val

    def _log_transform(self, x_norm):
        x_norm = float(np.clip(x_norm, 0.0, self.cap_norm))
        return float(np.log1p(x_norm * self.scale))

    def _group_key(self, col):
        c = col.upper()
        if "STATE_" in c:
            return "STATE"
        if "HOUR_OF_DAY" in c:
            return "HOUR"
        if "ROAD_CLASS" in c:
            return "ROAD"
        return None

    def _compress_group(self, items, group_name, topk, other_token_name):
        group_items = [(c, lv) for c, lv in items if self._group_key(c) == group_name]
        other_items = [(c, lv) for c, lv in items if self._group_key(c) != group_name]

        if not group_items:
            return items

        group_items.sort(key=lambda x: -x[1])
        keep = group_items[:topk]
        rest = group_items[topk:]

        if rest:
            rest_sum = sum(lv for _, lv in rest)
            keep.append((other_token_name, rest_sum))

        return other_items + keep

    def tokenize_row(self, row: pd.Series, feature_cols):
        items = []
        for c in feature_cols:
            if c not in self.vocab:
                continue
            v = row.get(c, 0.0)
            if v is None or (isinstance(v, float) and np.isnan(v)) or v <= 0:
                continue
            nv = self._normalize(c, float(v), row)
            lv = self._log_transform(nv)
            items.append((c, lv))

        items = self._compress_group(items, "STATE", self.topk_state, "DISTANCE_STATE_OTHER_V1_0")
        items = self._compress_group(items, "HOUR",  self.topk_hour,  "DISTANCE_HOUR_OTHER_V1_0")
        items = self._compress_group(items, "ROAD",  self.topk_road,  "DISTANCE_ROAD_CLASS_OTHER_V1_0")

        items.sort(key=lambda x: -x[1])
        items = items[: max(0, self.max_len - 1)]

        token_ids = [self.vocab[self.CLS]]
        bin_ids   = [0]
        scalars   = [0.0]

        for c, lv in items:
            tid = int(self.vocab[c])
            edges = self.bin_edges.get(c, np.array([0.0], dtype=np.float32))
            b = int(np.digitize(lv, edges, right=False)) + 1
            b = min(b, int(self.n_value_bins))

            token_ids.append(tid)
            bin_ids.append(b)
            scalars.append(float(lv))

        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(bin_ids, dtype=torch.long),
            torch.tensor(scalars, dtype=DTYPE_F).unsqueeze(-1),
        )

# ============================================================
# Model defs (must match training)
# ============================================================
class HybridTokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, n_value_bins: int, d_model: int):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.bin_emb   = nn.Embedding(n_value_bins + 1, d_model, padding_idx=0)
        self.val_proj  = nn.Linear(1, d_model)

    def forward(self, token_ids, bin_ids, scalars):
        return self.token_emb(token_ids) + self.bin_emb(bin_ids) + self.val_proj(scalars)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=DTYPE_F)
        pos = torch.arange(0, max_len, dtype=DTYPE_F).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=DTYPE_F) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]

class EncoderLayerWithAttn(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask):
        x1 = self.norm1(x)
        attn_out, attn_w = self.mha(
            x1, x1, x1,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        x = x + self.drop(attn_out)

        x2 = self.norm2(x)
        ff = self.ffn(x2)
        x = x + self.drop(ff)
        return x, attn_w

class AccidentHazardTransformer(nn.Module):
    """
    rate_per_mile = exp(base)
    mu = rate_per_mile * miles
    p(accident_today) = 1 - exp(-mu)
    """
    def __init__(
        self,
        vocab_size: int,
        n_value_bins: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        dim_ff: int = 256,
        dropout: float = 0.1,
        max_len: int = 256,
    ):
        super().__init__()
        self.embed = HybridTokenEmbedding(vocab_size, n_value_bins, d_model)
        self.pos = PositionalEncoding(d_model, max_len=max_len)
        self.drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList([
            EncoderLayerWithAttn(d_model, nhead, dim_ff, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.base_head = nn.Linear(d_model, 1)

    def forward(self, token_ids, bin_ids, scalars, attn_mask, exposure_miles, return_attn=False):
        x = self.embed(token_ids, bin_ids, scalars)
        x = self.pos(x)
        x = self.drop(x)

        key_padding_mask = (attn_mask == 0)

        last_attn = None
        for layer in self.layers:
            x, attn_w = layer(x, key_padding_mask)
            last_attn = attn_w

        h = self.norm(x)
        cls = h[:, 0, :]

        base = self.base_head(cls).squeeze(-1)
        base = torch.clamp(base, -12.0, 12.0)

        miles = torch.clamp(exposure_miles, min=1e-6)
        rate_per_mile = torch.exp(base)
        mu = rate_per_mile * miles

        p = 1.0 - torch.exp(-torch.clamp(mu, max=50.0))

        if return_attn:
            return p, mu, base, last_attn
        return p, mu, base

# ============================================================
# Helpers
# ============================================================
def assign_bucket_prob(p, buckets):
    p = float(np.clip(p, 0.0, 1.0))
    for i, (_name, lo, hi) in enumerate(buckets):
        if p >= lo and p <= hi:
            return i
    return len(buckets) - 1

def apply_bucket_calibration_prob(p, buckets, bucket_rate_map):
    b = assign_bucket_prob(p, buckets)
    # bucket_rate_map may have string keys in JSON
    p_cal = bucket_rate_map.get(str(b), bucket_rate_map.get(int(b), p))
    return float(p_cal), int(b)

def top_token_attributions(tokenizer, token_ids_1d: torch.Tensor, attn_last: torch.Tensor, topk: int = 10):
    # attn_last: [B, heads, L, L]
    cls_to_all = attn_last[0, :, 0, :]  # [heads, L]
    scores = cls_to_all.mean(dim=0)     # [L]

    token_ids = token_ids_1d.detach().cpu().numpy().tolist()
    scores = scores.detach().cpu().numpy().tolist()

    pairs = []
    for i, (tid, sc) in enumerate(zip(token_ids, scores)):
        if i == 0 or tid == 0:
            continue
        name = tokenizer.inv_vocab.get(int(tid), f"UNK_{tid}")
        pairs.append((name, float(sc)))

    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:topk]

def build_single_example(tokenizer, df_row: pd.Series, feature_cols, exposure_col: str):
    token_ids, bin_ids, scalars = tokenizer.tokenize_row(df_row, feature_cols)

    token_ids = token_ids.unsqueeze(0)  # [1,L]
    bin_ids   = bin_ids.unsqueeze(0)    # [1,L]
    scalars   = scalars.unsqueeze(0)    # [1,L,1]
    attn_mask = (token_ids != 0).long() # [1,L]

    miles = float(df_row.get(exposure_col, 0.0))
    miles = max(miles, 1e-3)
    exposure = torch.tensor([miles], dtype=DTYPE_F)

    return token_ids, bin_ids, scalars, attn_mask, exposure

def build_explainability_prompt(vin, date_str, miles, p_raw, p_cal, bucket_name, actual_label, top_features):
    # Group features by category for multiplicative analysis
    top_5 = top_features[:5]
    feature_names = [name for name, _ in top_5]
    
    actual_line = "Unknown"
    if actual_label is not None:
        actual_line = "Accident occurred" if int(actual_label) == 1 else "No accident"

    return f"""
You are a fleet risk analyst. Provide a CONCISE accident risk explanation focusing on multiplicative effects.

CONTEXT:
VIN: {vin} | Date: {date_str} | Miles: {miles:.0f} | Risk: {bucket_name} ({p_cal*100:.2f}%)
Actual: {actual_line}

TOP RISK FACTORS (by importance):
{', '.join(feature_names)}

INSTRUCTIONS:
1. **Risk Multiplier Chain**: Identify 2-3 factors that compound together (e.g., "Night driving × Harsh braking × Urban roads" or "High speed × Weather × Fatigue indicators"). Explain WHY these create multiplicative risk.

2. **Key Interventions** (3 bullets max): Specific, actionable steps to break the risk chain.

3. **Watch Signals** (2 bullets): What to monitor in next 7 days.

FORMAT:
Use this EXACT structure with markdown:

### 🔗 Risk Multiplier Chain
[2-3 sentence explanation of how top factors compound. Use × symbol between factors]

### 🎯 Key Interventions
- [Action 1]
- [Action 2]  
- [Action 3]

### 👀 Watch Signals (Next 7 Days)
- [Signal 1]
- [Signal 2]

Keep it CONCISE. Focus on the multiplicative story. No generic advice.
""".strip()

def call_openai_responses(prompt: str, model_name: str, api_key: Optional[str] = None):
    # Use provided api_key, or fall back to OPENAI_API_KEY environment variable
    final_key = api_key or os.getenv('OPENAI_API_KEY')
    
    if not final_key:
        raise ValueError("No OpenAI API key found. Set OPENAI_API_KEY in .env or provide via sidebar.")
    
    client = OpenAI(api_key=final_key)
    
    # Use Chat Completions API
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are an expert insurance risk analyst specializing in commercial trucking and fleet safety."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7,
        max_tokens=800
    )
    
    return response.choices[0].message.content

# ============================================================
# YOU MUST IMPLEMENT: load_dataframe()
# ============================================================
def load_dataframe():
    """
    Replace this with:
      - Snowflake pull into pandas
      - or read from a cached parquet/csv

    Required columns (at least):
      - VIN
      - TOTAL_DISTANCE_V1_0
      - feature columns used in training
    Optional:
      - FEATURE_START for date picker
      - ACCIDENT_FREQUENCY for "actual outcome"
    """
    df = pd.read_csv("artifacts/snowflake_data.csv")
    return df

# ============================================================
# Load artifacts (NO PICKLE tokenizer)
# ============================================================
def assert_artifacts():
    missing = []
    for p in [MODEL_PT, CALIB_JS, TOK_ART]:
        if not os.path.exists(p):
            missing.append(p)
    if missing:
        st.error("Missing artifacts:\n" + "\n".join([f"- {m}" for m in missing]))
        st.stop()

@st.cache_resource
def load_calibration():
    with open(CALIB_JS, "r") as f:
        return json.load(f)

@st.cache_resource
def load_tokenizer_from_json():
    # --- USER REQUESTED INTEGRATION BLOCK ---
    with open(TOK_ART, "r") as f:
        tok_art = json.load(f)

    cfg = tok_art["config"]
    tokenizer = TelematicsTokenizerV2(
        id_cols=cfg["id_cols"],
        label_col=cfg["label_col"],
        max_len=cfg["max_len"],
        n_value_bins=cfg["n_value_bins"],
        eps=cfg["eps"],
        cap_norm=cfg["cap_norm"],
        scale=cfg["scale"],
        topk_state=cfg["topk_state"],
        topk_hour=cfg["topk_hour"],
        topk_road=cfg["topk_road"],
    )
    tokenizer.vocab = tok_art["vocab"]
    tokenizer.inv_vocab = {int(v): k for k, v in tokenizer.vocab.items()}
    tokenizer.bin_edges = {k: np.array(v, dtype=np.float32) for k, v in tok_art["bin_edges"].items()}
    # --- END BLOCK ---
    return tokenizer

@st.cache_resource
def load_model(calib, _tokenizer):
    meta = calib["model_meta"]
    model = AccidentHazardTransformer(
        vocab_size=meta["vocab_size"],
        n_value_bins=meta["n_value_bins"],
        d_model=meta["d_model"],
        nhead=meta["nhead"],
        num_layers=meta["num_layers"],
        dim_ff=meta["dim_ff"],
        dropout=meta["dropout"],
        max_len=meta["max_len"],
    )
    sd = torch.load(MODEL_PT, map_location="cpu")
    model.load_state_dict(sd)
    model.eval()
    return model.to(DEVICE)

# ============================================================
# UI
# ============================================================
st.title("🚚 Fleet Accident Risk – Explainability Dashboard")
st.caption("Transformer-based daily accident probability with exposure-aware hazard + calibrated underwriting tiers.")

with st.sidebar:
    st.header("⚙️ Settings")
    
    # Check if API key is in environment
    env_api_key = os.getenv('OPENAI_API_KEY')
    if env_api_key:
        st.success(f"✓ OpenAI API Key loaded from .env (length: {len(env_api_key)})")
    else:
        st.warning("⚠️ No OPENAI_API_KEY in environment - enter below")
    
    api_key = st.text_input("OpenAI API Key (optional if OPENAI_API_KEY env set)", type="password")
    model_name = st.selectbox("Explainability model", ["gpt-5.2", "gpt-4o"], index=1)
    topk = st.slider("Top features to show", 5, 20, 10)
    st.divider()
    st.write(f"Device: **{DEVICE}**")
    st.write(f"Artifacts dir: `{ART_DIR}`")

assert_artifacts()
calib = load_calibration()
tokenizer = load_tokenizer_from_json()
model = load_model(calib, tokenizer)

meta = calib["model_meta"]
LABEL_COL = meta.get("label_col", "ACCIDENT_FREQUENCY")
VIN_COL = meta.get("vin_col", "VIN")
EXPOSURE_COL = meta.get("exposure_col", "TOTAL_DISTANCE_V1_0")
buckets = calib["buckets"]
bucket_rate_map = calib["bucket_rate_map"]

# Load data
df = load_dataframe()

# Basic checks
req_cols = [VIN_COL, EXPOSURE_COL]
missing = [c for c in req_cols if c not in df.columns]
if missing:
    st.error(f"Dataset missing required columns: {missing}")
    st.stop()

# VIN picker
vin_list = sorted(df[VIN_COL].astype(str).unique().tolist())
colA, colB, colC = st.columns([2, 2, 2])

with colA:
    vin = st.selectbox("Select VIN", vin_list)

# Date picker if FEATURE_START exists
date_col = "FEATURE_START" if "FEATURE_START" in df.columns else None
if date_col:
    vin_df = df[df[VIN_COL].astype(str) == vin].copy()
    vin_df[date_col] = pd.to_datetime(vin_df[date_col], errors="coerce")
    vin_df = vin_df.dropna(subset=[date_col])
    dates = sorted(vin_df[date_col].dt.date.unique().tolist())
    with colB:
        chosen_date = st.selectbox("Select Date", dates)
    row = vin_df[vin_df[date_col].dt.date == chosen_date].iloc[0]
    date_str = str(chosen_date)
else:
    with colB:
        st.info("No FEATURE_START column found; showing first row for VIN.")
    row = df[df[VIN_COL].astype(str) == vin].iloc[0]
    date_str = "N/A"

with colC:
    miles_show = float(row.get(EXPOSURE_COL, 0.0))
    st.metric("Miles (Exposure)", f"{miles_show:.1f}")

# Actual label (if present)
actual = None
if LABEL_COL in df.columns:
    v = row.get(LABEL_COL, None)
    if pd.notna(v):
        try:
            actual = int(v)
        except Exception:
            actual = None

feature_cols = tokenizer._infer_feature_cols(df)

# Inference
token_ids, bin_ids, scalars, attn_mask, exposure = build_single_example(
    tokenizer, row, feature_cols, exposure_col=EXPOSURE_COL
)

token_ids = token_ids.to(DEVICE)
bin_ids   = bin_ids.to(DEVICE)
scalars   = scalars.to(DEVICE)
attn_mask = attn_mask.to(DEVICE)
exposure  = exposure.to(DEVICE)

with torch.no_grad():
    p_raw, mu, base, attn_last = model(token_ids, bin_ids, scalars, attn_mask, exposure, return_attn=True)

p_raw = float(np.clip(p_raw.detach().cpu().item(), 0.0, 1.0))
miles = float(exposure.detach().cpu().item())

p_cal, bucket_idx = apply_bucket_calibration_prob(p_raw, buckets, bucket_rate_map)
bucket_name = buckets[bucket_idx][0]

top_feats = top_token_attributions(
    tokenizer,
    token_ids[0].detach().cpu(),
    attn_last.detach().cpu(),
    topk=topk
)

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📌 Overview", "🔎 Drivers", "🧠 Stakeholder Explanation", "📊 Calibration"])

with tab1:
    st.subheader("📊 Risk Summary")
    
    # Determine risk color based on probability
    if p_cal > 0.005:
        risk_color = "#e74c3c"  # Red - High risk
        risk_emoji = "🔴"
    elif p_cal > 0.0025:
        risk_color = "#f39c12"  # Orange - Medium risk
        risk_emoji = "🟡"
    else:
        risk_color = "#27ae60"  # Green - Low risk
        risk_emoji = "🟢"
    
    # Key metrics in styled cards
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        ">
            <div style="font-size: 14px; opacity: 0.9;">Vehicle</div>
            <div style="font-size: 24px; font-weight: bold; margin: 5px 0;">{vin[:10]}...</div>
            <div style="font-size: 12px; opacity: 0.8;">Date: {date_str}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, {risk_color} 0%, {risk_color}cc 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        ">
            <div style="font-size: 14px; opacity: 0.9;">{risk_emoji} Accident Probability</div>
            <div style="font-size: 32px; font-weight: bold; margin: 5px 0;">{p_cal*100:.2f}%</div>
            <div style="font-size: 12px; opacity: 0.8;">Raw: {p_raw*100:.3f}% | Calibrated</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        ">
            <div style="font-size: 14px; opacity: 0.9;">Risk Tier</div>
            <div style="font-size: 20px; font-weight: bold; margin: 5px 0;">{bucket_name}</div>
            <div style="font-size: 12px; opacity: 0.8;">Exposure: {miles_show:.0f} miles</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Actual outcome if available
    if actual is not None:
        outcome_color = "#e74c3c" if actual == 1 else "#27ae60"
        outcome_text = "Accident Occurred" if actual == 1 else "No Accident"
        outcome_emoji = "⚠️" if actual == 1 else "✅"
        st.markdown(f"""
        <div style="
            background-color: {outcome_color}22;
            border-left: 4px solid {outcome_color};
            padding: 12px 20px;
            border-radius: 5px;
            margin: 15px 0;
        ">
            <strong style="color: {outcome_color};">{outcome_emoji} Actual Outcome:</strong> {outcome_text}
        </div>
        """, unsafe_allow_html=True)
    
    # Risk progress bar
    st.markdown("### Risk Level Indicator")
    progress_val = min(max(p_cal, 0.0), 1.0)
    st.progress(progress_val, text=f"Calibrated risk level: {p_cal*100:.3f}%")
    st.caption("💡 This calibrated score is adjusted using underwriting bucket rates for better real-world alignment.")

with tab2:
    st.subheader("🔎 Top Risk Drivers")
    st.caption("Features ranked by model attention • These factors may compound multiplicatively")
    
    # Display top features in styled cards
    top_5_display = top_feats[:5]
    
    # Create multiplicative chain visualization
    st.markdown("### 🔗 Risk Factor Chain")
    chain_str = " × ".join([f"**{name}**" for name, _ in top_5_display[:3]])
    st.markdown(f"""
    <div style="
        background: linear-gradient(90deg, #f093fb 0%, #f5576c 100%);
        padding: 15px 20px;
        border-radius: 8px;
        text-align: center;
        color: white;
        font-size: 18px;
        font-weight: bold;
        margin-bottom: 20px;
        box-shadow: 0 3px 5px rgba(0,0,0,0.1);
    ">
        {chain_str.replace('**', '<span style="background-color: rgba(255,255,255,0.2); padding: 3px 8px; border-radius: 4px; margin: 0 5px;">'). replace('**', '</span>')}
    </div>
    """, unsafe_allow_html=True)
    
    # Feature importance bars with styling
    st.markdown("### 📊 Feature Importance Scores")
    df_feat = pd.DataFrame(top_feats, columns=["Feature", "Importance"])
    
    # Color-coded importance levels
    for idx, (feat, score) in enumerate(top_feats[:5]):
        color = "#e74c3c" if score > 0.15 else "#f39c12" if score > 0.10 else "#3498db"
        percentage = min(score * 100, 100)
        
        st.markdown(f"""
        <div style="margin-bottom: 10px;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 3px;">
                <span style="font-weight: 600; color: #2c3e50;">{idx+1}. {feat}</span>
                <span style="color: {color}; font-weight: bold;">{score:.4f}</span>
            </div>
            <div style="
                width: 100%;
                height: 8px;
                background-color: #ecf0f1;
                border-radius: 4px;
                overflow: hidden;
            ">
                <div style="
                    width: {percentage}%;
                    height: 100%;
                    background: linear-gradient(90deg, {color} 0%, {color}dd 100%);
                    transition: width 0.3s ease;
                "></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # Full table in expander
    with st.expander("📋 View All Features & Raw Values"):
        vals = [{"#": i+1, "Feature": feat, "Raw Value": row.get(feat, None), "Importance": f"{score:.4f}"} 
                for i, (feat, score) in enumerate(top_feats)]
        st.dataframe(pd.DataFrame(vals), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("🧠 AI Risk Explainability Agent")
    
    # Generate explanation button at the top
    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        go = st.button("🚀 Generate Explanation", type="primary", use_container_width=True)
    with col_info:
        st.caption(f"Using {model_name} • Focuses on multiplicative risk factors")
    
    # Show/hide prompt in expander
    with st.expander("📋 View Auto-Generated Prompt"):
        prompt = build_explainability_prompt(vin, date_str, miles, p_raw, p_cal, bucket_name, actual, top_feats)
        st.code(prompt, language="text")

    if go:
        try:
            prompt = build_explainability_prompt(vin, date_str, miles, p_raw, p_cal, bucket_name, actual, top_feats)
            with st.spinner("🔮 Analyzing risk factors with AI..."):
                explanation = call_openai_responses(prompt, model_name=model_name, api_key=(api_key or None))
            
            # Display with custom styling
            st.markdown("---")
            
            # Create a styled container
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 20px;
                border-radius: 10px;
                margin-bottom: 20px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            ">
                <h2 style="color: white; margin: 0; text-align: center;">
                    📊 Risk Analysis Report
                </h2>
                <p style="color: #f0f0f0; margin: 5px 0 0 0; text-align: center; font-size: 14px;">
                    VIN: {vin} | {date_str} | Risk Level: {bucket_name}
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            # Display the explanation with better formatting
            # Convert markdown to display properly
            import re
            
            # Parse sections from the explanation
            sections = explanation.split('###')
            
            for section in sections[1:]:  # Skip first empty split
                lines = section.strip().split('\n', 1)
                if len(lines) >= 1:
                    title = lines[0].strip()
                    content = lines[1].strip() if len(lines) > 1 else ""
                    
                    # Determine icon and color based on title
                    if 'Risk Multiplier' in title or 'Chain' in title:
                        icon = "🔗"
                        color = "#667eea"
                    elif 'Intervention' in title or 'Action' in title:
                        icon = "🎯"
                        color = "#f39c12"
                    elif 'Watch' in title or 'Signal' in title:
                        icon = "👀"
                        color = "#e74c3c"
                    else:
                        icon = "📋"
                        color = "#95a5a6"
                    
                    st.markdown(f"""
                    <div style="
                        background-color: #ffffff;
                        padding: 20px;
                        border-radius: 8px;
                        border-left: 5px solid {color};
                        margin-bottom: 15px;
                        box-shadow: 0 2px 4px rgba(0,0,0,0.08);
                    ">
                        <h3 style="color: {color}; margin-top: 0;">
                            {icon} {title}
                        </h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Display content with proper markdown
                    st.markdown(content)
                    st.markdown("<br>", unsafe_allow_html=True)
            
            # Add a success indicator
            st.success("✅ Analysis complete!")
            
            # Download button for the report
            st.download_button(
                label="📥 Download Report",
                data=f"# Risk Analysis Report\n\nVIN: {vin}\nDate: {date_str}\nRisk Level: {bucket_name}\nProbability: {p_cal*100:.2f}%\n\n{explanation}",
                file_name=f"risk_report_{vin}_{date_str}.md",
                mime="text/markdown",
            )
            
        except Exception as e:
            st.error(f"❌ OpenAI call failed: {e}")
            st.info("💡 Tip: Make sure your OPENAI_API_KEY is set correctly in the .env file or sidebar.")

with tab4:
    st.subheader("Calibration details")
    calib_table = pd.DataFrame(calib["calibration_table"])
    st.dataframe(calib_table, use_container_width=True, hide_index=True)
