import pandas as pd

def test_data_shape():
    url = "https://raw.githubusercontent.com/IITMBSMLOps/ga_resources/week_1/data/v1/data.csv"
    df = pd.read_csv(url)
    assert df.shape[1] > 1  # must have features + target

def test_no_missing_values():
    url = "https://raw.githubusercontent.com/IITMBSMLOps/ga_resources/week_1/data/v1/data.csv"
    df = pd.read_csv(url)
    assert not df.isnull().values.any()
