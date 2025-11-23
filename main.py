import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ------------------------------------
# 1. Load dataset
# ------------------------------------
data = pd.read_csv("house_prices.csv")

# Show first 5 rows
print("Dataset Preview:")
print(data.head())

# ------------------------------------
# 2. Separate features (X) and target (y)
# ------------------------------------
X = data[['Area', 'Bedrooms', 'Age']]
y = data['Price']

# ------------------------------------
# 3. Split into training & testing sets
# ------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------
# 4. Create and train the Linear Regression model
# ------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ------------------------------------
# 5. Predict on test data
# ------------------------------------
predictions = model.predict(X_test)

print("\nPredictions on Test Data:")
print(predictions)

# ------------------------------------
# 6. Model accuracy (R-squared score)
# ------------------------------------
accuracy = model.score(X_test, y_test)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# ------------------------------------
# 7. Predict price for a new house
# ------------------------------------
new_house = [[2000, 3, 5]]  # Area, Bedrooms, Age
predicted_price = model.predict(new_house)

print("\nPrice prediction for house (2000sqft, 3 bedrooms, 5 years old):")
print(predicted_price[0])
