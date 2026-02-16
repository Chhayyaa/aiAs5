import pandas as pd
import zipfile
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X = scaler.fit_transform(X)



df = pd.read_csv("dataset.csv")

# Select variables
X = df[['NumberCarsOwned']]
Y = df['YearlyIncome']

# Train model
model = LinearRegression()
model.fit(X, Y)

print("Intercept:", model.intercept_)
print("Slope:", model.coef_[0])

# Plot
plt.figure()
plt.scatter(X, Y)
plt.plot(X, model.predict(X))
plt.xlabel("Number of Cars Owned")
plt.ylabel("Yearly Income")
plt.title("Linear Regression")
plt.show()
