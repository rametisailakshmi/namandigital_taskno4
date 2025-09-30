import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet

# Example dataset (replace with real Covid dataset)
df = pd.DataFrame({
    "ds": pd.date_range(start="2020-01-01", periods=30),
    "y": [i * 2 + (i % 5) * 5 for i in range(30)]
})

# Fit Prophet model
model = Prophet()
model.fit(df)

future = model.make_future_dataframe(periods=10)
forecast = model.predict(future)

# Plot forecast
fig = model.plot(forecast)
plt.title("Covid-19 Cases Forecast")
plt.show()
