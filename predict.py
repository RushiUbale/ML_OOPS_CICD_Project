import joblib
import pandas as pd

model = joblib.load("model.pkl")

new_data = pd.DataFrame({
    "hours" :[9]
})

result = model.predict(new_data)

print("Predicted marks:",result[0])