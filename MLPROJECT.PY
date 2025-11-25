from google.colab import drive
drive.mount('/content/drive')


!pip install scikit-learn pandas
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


from google.colab import files
uploaded = files.upload()

import pandas as pd

df = pd.read_csv('calories.csv.txt')   # Use correct file name
df.head()

# Features and target
X = df[['steps', 'minutes', 'heart_rate']]  # Features
y = df['calories']                          # Target

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create linear regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Test the model
y_pred = model.predict(X_test)

# Check performance
mse = mean_squared_error(y_test, y_pred)
print("Mean Squared Error:", mse)

# Function to predict calories
def predict_calories(steps, minutes, heart_rate):
    prediction = model.predict([[steps, minutes, heart_rate]])
    return round(prediction[0], 2)

# Example
calories_burned = predict_calories(3000, 20, 100)
print("Estimated Calories Burned:", calories_burned)
