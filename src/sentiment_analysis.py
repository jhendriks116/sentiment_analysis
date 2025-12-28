import os
from sklearn.model_selection import train_test_split

from data_loader import load_imdb_data
from preprocessing import clean_text
from model import build_vectoriser, build_model
from evaluate import print_metrics, plot_confusion_matrix
from eda import plot_sentiment_distribution, plot_review_length_distribution

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "aclImdb")

def main():
    print("Loading dataset...")
    df = load_imdb_data(DATA_PATH)
    print("Dataset loaded")

    plot_sentiment_distribution(df)
    plot_review_length_distribution(df)

    print("Cleaning text...")
    df["clean_review"] = df["review"].apply(clean_text)
    print("Text cleaned")

    x = df["clean_review"]
    y = df["sentiment"]

    #Splits dataset (80-20, train-test)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size = 0.2, random_state = 42, stratify = y
    )

    vectoriser = build_vectoriser()
    x_train_vec = vectoriser.fit_transform(x_train)
    x_test_vec = vectoriser.transform(x_test)

    model = build_model()
    print("Training model...")
    model.fit(x_train_vec, y_train)
    print("Model trained")

    predictions = model.predict(x_test_vec)

    print_metrics(y_test, predictions)
    plot_confusion_matrix(y_test, predictions, model.classes_)

if __name__ == "__main__":
    main()