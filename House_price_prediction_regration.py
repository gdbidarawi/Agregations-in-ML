# pip install scikit-learn pandas

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 1. Dataset Preparation
# We use a dictionary to simulate house data
data = {
    "size": [500, 800, 1200, 1500, 2000],
    "rooms": [1, 2, 3, 3, 4],
    "price": [150000, 200000, 300000, 350000, 500000]
}

df = pd.DataFrame(data)

# 2. Feature Selection
# X = Independent variables (input), y = Dependent variable (output)
X = df[["size", "rooms"]]
y = df["price"]

# 3. Data Splitting
# 20% of the data is reserved for testing the model's accuracy
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 4. Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Prediction
# Predicting the price for a 1000 sq ft house with 2 rooms
prediction = model.predict([[1000, 2]])
print(f"Predicted price for 1000sqft/2-rooms: ${prediction[0]:,.2f}")