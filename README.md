Project Overview

This project is a binary sentiment analysis system built using machine learning techniques to classify IMDb movie reviews as either positive or negative. The model is trained on the IMDb Large Movie Review Dataset and uses TD-IDF feature extraction with a Logistic Regression Classifier.

The project is designed with clean, modular Python architecture and demonstrates common best practices in both fields of data science and software engineering.

This project demonstrates:
- Natural Language Processing (NLP)
- Text preprocessing and cleaning
- Feature engineering
- Supervised machine learning
- Model evaluation and interpretation
- Modular Python structure

Problem Statement

Movie reviews contain a lot of information about public opinion that can be automatically analysed and categorised based on public perception. The goal of this project is to build a model that can accurately classify the sentiment of unseen movie reviews.

Dataset

IMDb Large Movie Review Dataset (v1.0)
- 50,000 labelled reviews
- Balanced dataset. I.e. 50/50 positive and negative reviews
- Split into training and testing
- Stored as individual .txt files

Folder Structure

aclImdb/
├── train/
│   ├── pos/
│   ├── neg/
│   └── unsup/
└── test/
    ├── pos/
    └── neg/
Note: The unsup folder is not used in this project

Dataset source:
https://ai.stanford.edu/~amaas/data/sentiment/

Dataset Exclusion
Due to its large size, the IMDb Dataset is not included in this reporistory.

The following rule is defined in .gitignore:
data/aclImdb/

This ensures:
- A lightweight repository
- Faster cloning

How to Add the Dataset Locally
1. Download the dataset from the dataset source:
https://ai.stanford.edu/~amaas/data/sentiment/

2. Extract the .tar file into:
data/aclImdb/

3. Ensure the folder structure matches the layout shown above.

Once added locally, the project will run wihout any further modification.

Technologies Used
- Python 3
- Pandas - for data handling
- Regular Expressions (re) - for text cleaning
- Scikit-learn - for machine learning
- Matplotlib & Seaborn - for data visualisation

Project Workflow
1. Data Loading
- Reads raw review text files from IMDb Dataset folder
- Assigns sentiment labels based on folder structure
- Combines training and test data into a single DataFrame

2. Exploratory Data Analysis (EDA)
- Visualise sentiment distribution
- Analyse and visualise review length distribution

3. Text Processing
Each review undergoes the following preprocessing steps:
- Lowercasing
- Remove punctuations and numbers
- Tokenisation
- Remove English stop words
- Recombine cleaned tokens into a single string

4. Feature Engineering
- TF-IDF Vectorisation
- Unigrams and bigrams
- Limits vocabulary size to the top 5,000 features

5. Model Training
- Logistic Regression classifier
- 80/20 train-test split
- Stratified sampling to preserve class balance

6. Model Evaluation
- Classification report (precision, recall, F1-score)
- Confusion matrix visualisation using a heatmap

7. Prediction
- Custom function to predict sentiment for new, unseen text input

Results
- The model achieves strong performance on unseen data.
- Balanced precision and recall across both sentiment labels.
- Clear separation between positive and negative reviews.

How to Run the Project

1. Clone Repository
git clone https://github.com/jhendriks116/sentiment_analysis_imdb.git
cd sentiment_analysis_imdb

2. Install Dependencies
pip install pandas nltk scikit-learn matplotlib seaborn

3. Add the Dataset
Download and extract the IMDb dataset into:
data/aclImdb/

4. Run Script
python src/sentiment_analysis.py

Project Structure
sentiment_analysis/
├── data/
│   └── aclImdb/                # Ignored by Git (.gitignore)
├── src/
│   ├── sentiment_analysis.py   # Main entry point
│   ├── data_loader.py          # Dataset loading logic
│   ├── preprocessing.py        # Text cleaning
│   ├── model.py                # Vectoriser and model builders
│   ├── evaluate.py             # Evaluation and plotting
│   └── eda.py                  # Exploratory data analysis
├── .gitignore
├── README.md


Feature Improvements
- Experiment with Naive Bayes and SVM as alternative classifiers
- Use word embedding (eg. Word2Vec, GloVe)
- Add neutral sentiment classification
- Save and reload trained models
- Add unit tests
- Deploy as a web application (Flask or FastAPI)

References
- Maas et al. (2011). Learning Word Vectors for Sentiment Analysis
- IMDb Large Movie Review Dataset
- Scikit-learn Documentation

Author
Jordan Hendriks