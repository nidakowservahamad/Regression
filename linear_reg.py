import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# 1. Load the Kaggle data
df = pd.read_csv('insurance.csv')

# 2. Prepare Data (Predicting 'charges' based on 'age')
X = df[['age']] 
y = df['charges']

# 3. Split: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Make predictions
predictions = model.predict(X_test)

# 6. Show results
print(f"Model Training Complete!")
print(f"Accuracy (R2 Score): {model.score(X_test, y_test):.2f}")

# 7. Visualize it (Crucial for your presentation!)
plt.scatter(X_test, y_test, color='gray', label='Actual Cost')
plt.plot(X_test, predictions, color='red', linewidth=2, label='Linear Prediction')
plt.xlabel('Age')
plt.ylabel('Charges')
plt.title('Insurance Cost Prediction')
plt.legend()
plt.show()