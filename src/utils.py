import os
import joblib

def create_directories():
    directories = [
        "models",
        "outputs/reports",
        "outputs/predictions",
        "images"
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def save_model(model, path):
    joblib.dump(model, path)