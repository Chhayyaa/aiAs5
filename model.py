import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("dataset.csv")

# Select variables
X = df[['NumberCarsOwned']]
Y = df['YearlyIncome']

# Split data (better practice)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Create Decision Tree model
model = DecisionTreeRegressor(random_state=42)

# Train model
model.fit(X_train, Y_train)

# Predict
predictions = model.predict(X_test)

print("R2 Score:", r2_score(Y_test, predictions))

# Plot
plt.figure()
plt.scatter(X, Y)
plt.plot(X, model.predict(X))
plt.xlabel("Number of Cars Owned")
plt.ylabel("Yearly Income")
plt.title("Decision Tree Regression")
plt.show()
