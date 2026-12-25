# MBTI Personality Prediction Using Machine Learning

App Link : https://mbti-ml-4sga9nynoczhgkouxfaklm.streamlit.app/
## Project Overview
This project predicts a user's MBTI (Myers-Briggs Type Indicator) personality type based on their written text using Natural Language Processing (NLP) and Machine Learning.

The model analyses text patterns and predicts one of the 16 MBTI personality types.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression
- Streamlit

## Machine Learning Workflow
1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis
4. Text Vectorization using TF-IDF
5. Train-Test Split
6. Model Training using Logistic Regression
7. Model Evaluation
8. Streamlit Web Application

## Model Performance
- Model: Logistic Regression
- Accuracy: 61.78%

*Note: The dataset is imbalanced, so accuracy alone does not fully represent model performance.*

## Project Structure
- `app.py` – Streamlit application
- `model.pkl` – Trained machine learning model
- `tf-idf vectorizer.pkl` – Saved TF-IDF vectorizer
- `req.txt` – Project dependencies

## How to Run Locally

1. Clone this repository.
2. Install the dependencies:

   `pip install -r req.txt`

3. Run the application:

   `streamlit run app.py`

## Future Improvements
- Experiment with additional machine learning algorithms.
- Improve prediction performance across minority classes.
- Explore more advanced NLP techniques.

<img width="889" height="383" alt="image" src="https://github.com/user-attachments/assets/046b1b30-b67b-4393-a944-7cba14d1baa9" />

## Disclaimer
MBTI predictions are experimental and should not be considered a scientifically validated personality assessment.
