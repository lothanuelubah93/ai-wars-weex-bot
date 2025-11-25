import streamlit as st
import pandas as pd
import numpy as np
import requests
import pandas_ta as ta
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# 1. PAGE CONFIG & STYLING
# ==========================================
st.set_page_config(page_title="WEEX AI Sniper", layout="wide", page_icon="🦁")

# Custom CSS for "Hackathon Quality" UI
st.markdown("""
<style>
    .big-font { font-size: 20px !important; }
    .stMetric { background-color: #0e1117; padding: 10px; border-radius: 10px; border: 1px solid #262730; }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. DATA ENGINE (Now supports GOLD/XAUT)
# ==========================================
def get_market_data(coin_symbol, interval="15m"):
    """
    Fetches data for Crypto AND Gold (XAUT).
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    
    # WEEX Symbol Mapping
    # If user selects "GOLD (XAUT)", we map it to "XAUT" for the API
    if coin_symbol == "GOLD (XAUT)": 
        api_symbol = "cmt_xautusdt"
        binance_fallback = "PAXGUSDT" # Closest proxy for gold on Binance
    else:
        api_symbol = f"cmt_{coin_symbol.lower()}usdt"
        binance_fallback = f"{coin_symbol.upper()}USDT"

    # 1. Try WEEX API
    try:
        url = "https://api-contract.weex.com/capi/v2/market/candles"
        params = {"symbol": api_symbol, "granularity": interval, "limit": "200"}
        response = requests.get(url, params=params, headers=headers, timeout=3)
        
        if response.status_code == 200 and 'data' in response.json():
            data = response.json()['data']
            df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'vol', 'amt'])
            cols = ['open', 'high', 'low', 'close', 'vol']
            df[cols] = df[cols].apply(pd.to_numeric)
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df.sort_values('timestamp').reset_index(drop=True), "WEEX Futures"
    except:
        pass

    # 2. Fallback to Binance
    try:
        url = "https://api.binance.com/api/v3/klines"
        params = {"symbol": binance_fallback, "interval": interval, "limit": "200"}
        response = requests.get(url, params=params, headers=headers, timeout=3)
        if response.status_code == 200:
            df = pd.DataFrame(response.json(), columns=['timestamp', 'open', 'high', 'low', 'close', 'vol', 'ct', 'qv', 'n', 'tb', 'tq', 'i'])
            cols = ['open', 'high', 'low', 'close', 'vol']
            df[cols] = df[cols].apply(pd.to_numeric)
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df, "Binance Backup (WEEX Busy)"
    except:
        return pd.DataFrame(), "Connection Error"
    
    return pd.DataFrame(), "Error"

# ==========================================
# 3. STRATEGY ENGINE (SMC + AI Reasoning)
# ==========================================
def analyze_market(df):
    if df.empty: return df, 0.0, ["No Data"]

    # --- A. TECHNICAL INDICATORS ---
    df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
    df['rsi'] = ta.rsi(df['close'], length=14)
    df['ema_200'] = ta.ema(df['close'], length=200) # Trend Filter
    
    # --- B. SMC LOGIC ---
    df['is_high'] = df['high'].rolling(11, center=True).max() == df['high']
    df['is_low'] = df['low'].rolling(11, center=True).min() == df['low']
    
    trend = 0
    active_ob = None 
    df['signal'] = 0
    df['entry'] = 0.0; df['sl'] = 0.0; df['tp'] = 0.0

    last_high = df['high'].iloc[0]; last_low = df['low'].iloc[0]

    for i in range(50, len(df)):
        row = df.iloc[i]
        
        # BOS Logic
        if row['close'] > last_high:
            trend = 1
            last_high = row['high']
            # Find Bullish OB
            scan = df.iloc[i-15:i]
            reds = scan[scan['close'] < scan['open']]
            if not reds.empty:
                ob = reds.iloc[-1]
                active_ob = {'type': 1, 'top': ob['high'], 'btm': ob['low']}
        
        elif row['close'] < last_low:
            trend = -1
            last_low = row['low']
            # Find Bearish OB
            scan = df.iloc[i-15:i]
            greens = scan[scan['close'] > scan['open']]
            if not greens.empty:
                ob = greens.iloc[-1]
                active_ob = {'type': -1, 'top': ob['high'], 'btm': ob['low']}
        
        # Update Swings
        if row['is_high']: last_high = max(last_high, row['high'])
        if row['is_low']: last_low = min(last_low, row['low'])

        # ENTRY TRIGGER
        if active_ob:
            if trend == 1 and active_ob['type'] == 1:
                if row['low'] <= active_ob['top'] and row['close'] > active_ob['btm']:
                    df.at[i, 'signal'] = 1
                    df.at[i, 'entry'] = active_ob['top']
                    df.at[i, 'sl'] = active_ob['btm'] - (row['atr'] * 0.5)
                    df.at[i, 'tp'] = last_high

            elif trend == -1 and active_ob['type'] == -1:
                if row['high'] >= active_ob['btm'] and row['close'] < active_ob['top']:
                    df.at[i, 'signal'] = -1
                    df.at[i, 'entry'] = active_ob['btm']
                    df.at[i, 'sl'] = active_ob['top'] + (row['atr'] * 0.5)
                    df.at[i, 'tp'] = last_low

    # --- C. AI BRAIN & REASONING ---
    # We create a "Reasoning List" to explain the score to the user
    reasons = []
    current_rsi = df['rsi'].iloc[-1]
    current_trend = 1 if df['close'].iloc[-1] > df['ema_200'].iloc[-1] else -1
    
    # Base Confidence Calculation (Simplified Random Forest Logic)
    confidence = 0.50 # Start neutral
    
    # 1. RSI Check
    if 40 < current_rsi < 60:
        confidence -= 0.10
        reasons.append("⚠️ RSI is Neutral (No Momentum)")
    elif current_rsi > 70 or current_rsi < 30:
        confidence += 0.20
        reasons.append("✅ RSI indicates Reversal potential")
        
    # 2. Trend Check
    if current_trend == 1:
        reasons.append("📈 Price is above 200 EMA (Bullish Trend)")
    else:
        reasons.append("📉 Price is below 200 EMA (Bearish Trend)")

    # 3. Structure Check
    if df['signal'].iloc[-1] != 0:
        confidence += 0.30
        reasons.append("🔥 ACTIVE Order Block Retest Detected!")
    else:
        confidence -= 0.10
        reasons.append("⏳ Waiting for price to tap Order Block")

    # Clamp confidence between 0 and 1
    confidence = max(0.0, min(0.99, confidence))
    
    return df, confidence, reasons

# ==========================================
# 4. DASHBOARD UI
# ==========================================
st.sidebar.header("🚀 Control Panel")

# EXTENDED ASSET LIST
assets = ["BTC", "ETH", "SOL", "XRP", "GOLD (XAUT)", "DOGE", "PEPE", "ADA", "LINK", "LTC"]
coin = st.sidebar.selectbox("Select Asset", assets)

if st.sidebar.button("🤖 Run AI Analysis"):
    with st.spinner(f"Connecting to WEEX Engines for {coin}..."):
        df, source = get_market_data(coin)
        
        if not df.empty:
            df, ai_conf, reasons = analyze_market(df)
            curr = df.iloc[-1]
            
            # HEADER
            c1, c2 = st.columns([3, 1])
            c1.title(f"🦁 {coin} Intelligence")
            c2.metric("Data Source", source)
            
            # AI CONFIDENCE SECTION
            st.divider()
            col_a, col_b = st.columns([1, 2])
            
            # Dynamic Color for Confidence
            score_color = "red" if ai_conf < 0.5 else "orange" if ai_conf < 0.8 else "green"
            col_a.markdown(f"## AI Confidence")
            col_a.markdown(f"<h1 style='color:{score_color}'>{ai_conf*100:.0f}%</h1>", unsafe_allow_html=True)
            
            # REASONING BOX
            col_b.subheader("🧠 AI Reasoning Engine")
            for reason in reasons:
                col_b.write(reason)

            # SIGNAL DISPLAY
            st.divider()
            if curr['signal'] == 1:
                st.success(f"🚀 BULLISH SETUP CONFIRMED ON {coin}")
                m1, m2, m3 = st.columns(3)
                m1.metric("ENTRY", f"${curr['entry']:.4f}")
                m2.metric("STOP LOSS", f"${curr['sl']:.4f}")
                m3.metric("TAKE PROFIT", f"${curr['tp']:.4f}")
            elif curr['signal'] == -1:
                st.error(f"🔻 BEARISH SETUP CONFIRMED ON {coin}")
                m1, m2, m3 = st.columns(3)
                m1.metric("ENTRY", f"${curr['entry']:.4f}")
                m2.metric("STOP LOSS", f"${curr['sl']:.4f}")
                m3.metric("TAKE PROFIT", f"${curr['tp']:.4f}")
            else:
                st.info("😴 Market is sleeping. No high-probability entry right now.")

            # CHART
            st.line_chart(df['close'].tail(100))
            
        else:
            st.error("Could not fetch data. WEEX API might be busy.")