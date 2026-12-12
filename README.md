# airline-delay-prediction
 This model Predicts whether a flight will arrive 15+ minutes late using only pre-departure schedule data. Trained on ~7M flights; HistGradientBoosting reaches ROC-AUC 0.723. Includes a Streamlit web app. Built with Python and Scikit-learn
# Airline Delay Prediction

Machine learning project that predicts whether a flight will arrive 15 or more minutes late, using only information known before departure (airline, origin, destination, date, scheduled departure hour and distance).

## Results (test set of 1,393,054 flights)

| Model | Training rows | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 200,000 | 0.661 | 0.30 | 0.62 | 0.40 |
| SGD Classifier | 5,572,213 | 0.664 | 0.30 | 0.62 | 0.40 |
| HistGradientBoosting | 1,000,000 | **0.723** | **0.34** | **0.65** | **0.45** |

Precision, recall and F1 are for the delayed class. Schedule-only features limit precision, because weather and the previous flight's delay are not available.

## Live demo
https://airline-delay-prediction-ihobzfnzyevzbzyytm8coy.streamlit.app/


## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py`: Streamlit web app (interface and prediction)
- `hgb_model.pkl`, `hgb_prep.pkl`: trained model and encoder
- `airline_delay.ipynb`: data cleaning, training and evaluation notebook

## Tech stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Streamlit

## Team

Ayush Ranjan Lenka, Omm Prakash Behera, Satya Prakash Mallik, Anurag Parida. Guide: Prof. Smruti Ranjan Dash, Synergy Institute of Engineering and Technology, Dhenkanal.
