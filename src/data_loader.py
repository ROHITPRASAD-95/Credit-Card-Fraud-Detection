import pandas as pd

def load_data(file_path):
    """
    Load transaction dataset.
    """
    df = pd.read_csv(file_path)
    return df