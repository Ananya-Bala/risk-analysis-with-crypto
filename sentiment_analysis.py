import streamlit as st
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from data_loader import fetch_crypto_data

def render(asset):

    st.title(f"🧠 Sentiment Analysis – {asset}")

    # Example news headlines (replace later with API)
    headlines = [
        "Bitcoin surges amid institutional adoption",
        "Crypto market faces heavy sell-off",
        "Ethereum upgrade boosts investor confidence",
        "Regulatory fears shake digital assets"
    ]

    sid = SentimentIntensityAnalyzer()

    scores = []
    for headline in headlines:
        score = sid.polarity_scores(headline)
        scores.append(score["compound"])

    df = pd.DataFrame({
        "Headline": headlines,
        "Sentiment Score": scores
    })

    st.write("### Sample News Sentiment Scores")
    st.dataframe(df)

    avg_sentiment = df["Sentiment Score"].mean()

    st.metric("Average Sentiment Score", f"{avg_sentiment:.3f}")

    if avg_sentiment > 0:
        st.success("Overall Market Sentiment: Bullish 📈")
    elif avg_sentiment < 0:
        st.error("Overall Market Sentiment: Bearish 📉")
    else:
        st.info("Neutral Market Sentiment")

    st.markdown("## 📈 Sentiment vs Market Behavior")

    # Load price data
    price_df = fetch_crypto_data(asset)

    # Simulate daily sentiment (for demo)
    # In real case you would align real sentiment by date
    price_df["Simulated_Sentiment"] = avg_sentiment

    # Correlation with returns
    corr = price_df["Simulated_Sentiment"].corr(price_df["Log_Return"])

    st.metric("Sentiment–Return Correlation", f"{corr:.4f}")

    st.markdown("""
    ### Interpretation

- Low correlation suggests sentiment alone does not fully explain price movement.
- Crypto markets exhibit high noise and speculative behavior.
- Sentiment may have short-term predictive power rather than long-term explanatory strength.
""")