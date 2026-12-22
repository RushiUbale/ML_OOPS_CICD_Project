import joblib
import pandas as pd

def test_model():

    model = joblib.load("model.pkl")
    input_data = pd.DataFrame({
        "hours":[5]
    })

    prediction = model.predict(input_data)

    assert prediction[0] > 0

    assert len(prediction) == 1