import matplotlib.pyplot as plt
import seaborn as sns

def plot_sentiment_distribution(df):
    #Plots Sentiment Distribution graph
    sns.countplot(x = "sentiment", data = df)
    plt.title("Sentiment Distribution")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.show()

def plot_review_length_distribution(df):
    #Plots Review Length Distribution histogram
    df["review_length"] = df["review"].apply(len)
    sns.histplot(df["review_length"], bins = 50)
    plt.title("Review Length Distribution")
    plt.xlabel("Number of Characters")
    plt.ylabel("Frequency")
    plt.show()