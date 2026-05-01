from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.train import train_model
from src.evaluate import evaluate_model
from src.predict import generate_predictions
from src.utils import create_directories, save_model

def main():
    print("Starting Credit Card Fraud Detection Pipeline...")

    create_directories()

    df = load_data("data/raw/creditcard.csv")
    print("Dataset loaded successfully.")

    X_train, X_test, y_train, y_test, _ = preprocess_data(df)
    print("Data preprocessing completed.")

    model = train_model(X_train, y_train)
    print("Model training completed.")

    save_model(model, "models/fraud_detector.pkl")
    print("Model saved successfully.")

    evaluate_model(model, X_test, y_test)

    generate_predictions(model, X_test)

    print("\nProject execution completed successfully.")

if __name__ == "__main__":
    main()