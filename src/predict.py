import pandas as pd

def generate_predictions(model, X_test):
    sample = X_test.head(10)

    predictions = model.predict(sample)
    probabilities = model.predict_proba(sample)[:, 1]

    results = pd.DataFrame({
        "Prediction": predictions,
        "Fraud_Probability": probabilities
    })

    results.to_csv(
        "outputs/predictions/sample_predictions.csv",
        index=False
    )

    print("\nSample Predictions:")
    print(results)