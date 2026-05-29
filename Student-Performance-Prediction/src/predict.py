import joblib
import pandas as pd

model = joblib.load("../model.pkl")

sample = pd.DataFrame({
    "gender":[0],
    "race/ethnicity":[1],
    "parental level of education":[2],
    "lunch":[0],
    "test preparation course":[1],
    "reading score":[70],
    "writing score":[75]
})

prediction = model.predict(sample)

print("Predicted Math Score:", prediction[0])