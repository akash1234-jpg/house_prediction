import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

def predict_house_price(new_house_features, dataset_path="house_prices.csv"):
    """
    Predict house price using linear regression.
    
    Args:
        new_house_features: List of [area, bedrooms, age]
        dataset_path: Path to the CSV file containing training data (default: "house_prices.csv")
    
    Returns:
        Predicted price as a float
    """
    # 1. Load dataset
    data = pd.read_csv(dataset_path)
    print("Dataset Preview:")
    print(data.head())

    # 2. Separate features (X) and target (y)
    X = data[['Area', 'Bedrooms', 'Age']]
    y = data['Price']

    # 3. Split into training & testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Create and train the Linear Regression model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5. Predict on test data
    predictions = model.predict(X_test)
    print("\nPredictions on Test Data:")
    print(predictions)

    # 6. Model accuracy (R-squared score)
    accuracy = model.score(X_test, y_test)
    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

    # 7. Predict price for a new house
    predicted_price = model.predict([new_house_features])
    print(f"\nPrice prediction for house {new_house_features}:")
    print(predicted_price[0])
    return predicted_price[0]