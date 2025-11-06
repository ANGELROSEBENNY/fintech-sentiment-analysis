import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

df = pd.read_csv("upi_reviews.csv")

analyzer = SentimentIntensityAnalyzer()

df["sentiment"] = df["review_text"].apply(lambda x: analyzer.polarity_scores(str(x))["compound"])

# classify sentiment label
def label(x):
    if x >= 0.05:
        return "positive"
    elif x <= -0.05:
        return "negative"
    else:
        return "neutral"

df["label"] = df["sentiment"].apply(label)

df.to_csv("upi_reviews_with_sentiment.csv", index=False)

print("✅ done. file saved: upi_reviews_with_sentiment.csv")
print(df.head())
print("\n---- App Sentiment Summary ----")

result = df.groupby("app")["sentiment"].mean().sort_values(ascending=False)
print(result)

result.to_csv("app_sentiment_summary.csv")
print("\n✅ summary saved: app_sentiment_summary.csv")

