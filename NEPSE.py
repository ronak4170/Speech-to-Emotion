"""
NEPSE Stock Price Predictor - Simplified Version
=================================================
Predicts next day's closing price for selected stocks using Random Forest

Features:
- Fetches historical data from Merolagani
- Trains Random Forest model
- Predicts next day's closing price
- Sends formatted alerts to Telegram

Install:
pip install pandas numpy scikit-learn requests beautifulsoup4

Usage:
python nepse_predictor_simple.py
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ============================================
# CONFIGURATION
# ============================================
BOT_TOKEN = "8378652209:AAE6lTeLMSaPpr-bcmN6aDgZW-dK-rb09YE"
CHAT_IDS = [
    "7995448961",      # Phone 1
    "SECOND_CHAT_ID"   # Phone 2 - Replace with actual ID
]

# Stocks to predict
WATCHLIST = [
    "ADBL",
    "NABIL", 
    "NICA",
    "GBIME",
    "SBI",
    "AKPL"
]

# Model parameters
DAYS_OF_HISTORY = 180  # Use 6 months of data
MIN_CONFIDENCE = 0.5   # Only send predictions with R² > 0.5


# ============================================
# 1. DATA FETCHING
# ============================================

def fetch_stock_history(symbol, days=180):
    """
    Fetch historical stock data from Merolagani
    Returns DataFrame with OHLCV data
    """
    print(f"Fetching data for {symbol}...")
    
    # Merolagani chart data endpoint
    url = "https://merolagani.com/handlers/TechnicalChartHandler.ashx"
    
    params = {
        'type': 'get_chart_data',
        'symbol': symbol
    }
    
    try:
        response = requests.get(url, params=params, timeout=15)
        
        if response.status_code != 200:
            print(f"  ❌ HTTP {response.status_code}")
            return None
        
        data = response.json()
        
        if not data or len(data) == 0:
            print(f"  ❌ No data returned")
            return None
        
        # Parse response
        records = []
        for item in data:
            try:
                records.append({
                    'date': pd.to_datetime(item['businessDate']),
                    'open': float(item['openPrice']),
                    'high': float(item['highPrice']),
                    'low': float(item['lowPrice']),
                    'close': float(item['closePrice']),
                    'volume': int(item['totalTradedQuantity'])
                })
            except (KeyError, ValueError) as e:
                continue
        
        if len(records) == 0:
            print(f"  ❌ No valid records")
            return None
        
        # Create DataFrame
        df = pd.DataFrame(records)
        df = df.sort_values('date')
        df = df.drop_duplicates(subset='date')
        df.set_index('date', inplace=True)
        
        # Keep only last N days
        if len(df) > days:
            df = df.tail(days)
        
        print(f"  ✓ Got {len(df)} days of data")
        return df
        
    except requests.exceptions.RequestException as e:
        print(f"  ❌ Network error: {e}")
        return None
    except Exception as e:
        print(f"  ❌ Parse error: {e}")
        return None


# ============================================
# 2. FEATURE ENGINEERING
# ============================================

def create_technical_features(df):
    """
    Create technical indicators for machine learning
    """
    df = df.copy()
    
    # Price-based features
    df['price_change'] = df['close'].pct_change()
    df['high_low_spread'] = (df['high'] - df['low']) / df['close']
    df['open_close_spread'] = (df['close'] - df['open']) / df['open']
    
    # Moving averages
    df['ma_5'] = df['close'].rolling(window=5).mean()
    df['ma_10'] = df['close'].rolling(window=10).mean()
    df['ma_20'] = df['close'].rolling(window=20).mean()
    df['ma_50'] = df['close'].rolling(window=50).mean()
    
    # Price position relative to MA
    df['price_vs_ma5'] = (df['close'] - df['ma_5']) / df['ma_5']
    df['price_vs_ma20'] = (df['close'] - df['ma_20']) / df['ma_20']
    
    # Momentum indicators
    df['momentum_5'] = df['close'] - df['close'].shift(5)
    df['momentum_10'] = df['close'] - df['close'].shift(10)
    
    # RSI (Relative Strength Index)
    delta = df['close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = -delta.where(delta < 0, 0).rolling(window=14).mean()
    rs = gain / (loss + 1e-10)  # Avoid division by zero
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # Volatility
    df['volatility_10'] = df['close'].rolling(window=10).std()
    df['volatility_20'] = df['close'].rolling(window=20).std()
    
    # Volume features
    df['volume_ma_5'] = df['volume'].rolling(window=5).mean()
    df['volume_ratio'] = df['volume'] / (df['volume_ma_5'] + 1)
    
    # Lag features (previous days)
    for lag in [1, 2, 3, 5, 7]:
        df[f'close_lag_{lag}'] = df['close'].shift(lag)
        df[f'volume_lag_{lag}'] = df['volume'].shift(lag)
    
    # Day of week (some stocks have weekly patterns)
    df['day_of_week'] = df.index.dayofweek
    
    # Target: next day's close
    df['target'] = df['close'].shift(-1)
    
    # Drop rows with NaN
    df = df.dropna()
    
    return df


# ============================================
# 3. MODEL TRAINING & PREDICTION
# ============================================

def train_and_predict(df, symbol):
    """
    Train Random Forest model and predict next day's price
    Returns: (prediction, current_price, confidence)
    """
    
    # Minimum data requirement
    if len(df) < 60:
        print(f"  ❌ Insufficient data ({len(df)} days)")
        return None, None, None
    
    # Create features
    df_features = create_technical_features(df)
    
    if len(df_features) < 30:
        print(f"  ❌ Insufficient data after feature engineering")
        return None, None, None
    
    # Define feature columns (exclude target and raw prices)
    exclude_cols = ['target', 'open', 'high', 'low', 'close', 'volume']
    feature_cols = [col for col in df_features.columns if col not in exclude_cols]
    
    X = df_features[feature_cols].values
    y = df_features['target'].values
    
    # Split: use last 80% for training (most recent data is more relevant)
    train_size = int(len(X) * 0.8)
    X_train = X[:train_size]
    y_train = y[:train_size]
    X_test = X[train_size:]
    y_test = y[train_size:]
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluate on test set
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    
    print(f"  Model R² - Train: {train_score:.3f}, Test: {test_score:.3f}")
    
    # Predict next day
    # Get latest features (last row before target shift)
    latest_features = X[-1].reshape(1, -1)
    latest_scaled = scaler.transform(latest_features)
    prediction = model.predict(latest_scaled)[0]
    
    # Current price
    current_price = df['close'].iloc[-1]
    
    # Confidence = test score (R²)
    confidence = test_score
    
    return prediction, current_price, confidence


# ============================================
# 4. PREDICTION PIPELINE
# ============================================

def generate_predictions(watchlist):
    """
    Generate predictions for all stocks in watchlist
    Returns list of prediction results
    """
    results = []
    
    print("\n" + "="*50)
    print("GENERATING PREDICTIONS")
    print("="*50)
    
    for symbol in watchlist:
        print(f"\n{symbol}:")
        
        # Fetch data
        df = fetch_stock_history(symbol, DAYS_OF_HISTORY)
        
        if df is None:
            continue
        
        # Train and predict
        predicted_price, current_price, confidence = train_and_predict(df, symbol)
        
        if predicted_price is None:
            continue
        
        # Skip low confidence predictions
        if confidence < MIN_CONFIDENCE:
            print(f"  ⚠️ Low confidence ({confidence:.2f}), skipping")
            continue
        
        # Calculate change
        change = predicted_price - current_price
        change_pct = (change / current_price) * 100
        
        # Direction indicator
        if change_pct > 1:
            direction = "📈 BULLISH"
        elif change_pct < -1:
            direction = "📉 BEARISH"
        else:
            direction = "➖ NEUTRAL"
        
        result = {
            'symbol': symbol,
            'current': round(current_price, 2),
            'predicted': round(predicted_price, 2),
            'change': round(change, 2),
            'change_pct': round(change_pct, 2),
            'confidence': round(confidence, 2),
            'direction': direction
        }
        
        results.append(result)
        
        print(f"  ✓ Current: {current_price:.2f}")
        print(f"  ✓ Predicted: {predicted_price:.2f} ({change_pct:+.2f}%)")
        print(f"  ✓ Confidence: {confidence:.2f}")
    
    return results


# ============================================
# 5. TELEGRAM NOTIFICATION
# ============================================

def send_to_telegram(message):
    """
    Send message to all configured chat IDs
    """
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    
    success_count = 0
    
    for chat_id in CHAT_IDS:
        if chat_id == "SECOND_CHAT_ID":
            continue  # Skip placeholder
        
        payload = {
            'chat_id': chat_id,
            'text': message,
            'parse_mode': 'Markdown'
        }
        
        try:
            response = requests.post(url, json=payload, timeout=10)
            if response.status_code == 200:
                success_count += 1
                print(f"  ✓ Sent to {chat_id}")
            else:
                print(f"  ❌ Failed to send to {chat_id}: {response.text}")
        except Exception as e:
            print(f"  ❌ Error sending to {chat_id}: {e}")
    
    return success_count


def format_prediction_message(results):
    """
    Format predictions into Telegram message
    """
    if not results:
        return "❌ No predictions available today."
    
    lines = []
    lines.append("🤖 *NEPSE PRICE PREDICTIONS*")
    lines.append(f"📅 {datetime.now().strftime('%d %b %Y, %I:%M %p')}")
    lines.append("_Predicted closing price for next trading day_")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    
    for r in results:
        lines.append(f"\n{r['direction']} *{r['symbol']}*")
        lines.append(f"Current:   Rs. {r['current']}")
        lines.append(f"Predicted: Rs. {r['predicted']}")
        lines.append(f"Change:    {r['change']:+.2f} ({r['change_pct']:+.2f}%)")
        lines.append(f"Confidence: {int(r['confidence']*100)}%")
    
    lines.append("\n━━━━━━━━━━━━━━━━━━━━")
    lines.append(f"_Analyzed {len(results)} stocks_")
    lines.append("")
    lines.append("⚠️ *Disclaimer:* Predictions are for informational purposes only. Not financial advice. Always do your own research.")
    
    return "\n".join(lines)


# ============================================
# 6. MAIN EXECUTION
# ============================================

def main():
    """
    Main execution function
    """
    print("\n" + "="*50)
    print("NEPSE STOCK PRICE PREDICTOR")
    print("="*50)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Stocks: {', '.join(WATCHLIST)}")
    print("="*50)
    
    # Generate predictions
    results = generate_predictions(WATCHLIST)
    
    if not results:
        print("\n❌ No predictions generated")
        message = "❌ Unable to generate predictions today. Please check logs."
        send_to_telegram(message)
        return
    
    # Display results
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    for r in results:
        print(f"{r['symbol']}: {r['current']} → {r['predicted']} ({r['change_pct']:+.2f}%) [{r['direction']}]")
    
    # Send to Telegram
    print("\n" + "="*50)
    print("SENDING TO TELEGRAM")
    print("="*50)
    message = format_prediction_message(results)
    sent_count = send_to_telegram(message)
    
    print(f"\n✓ Sent to {sent_count} user(s)")
    print("\n" + "="*50)
    print("DONE!")
    print("="*50)


if __name__ == "__main__":
    main()