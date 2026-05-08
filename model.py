import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

data = pd.read_csv('advertising.csv')

if 'Unnamed: 0' in data.columns:
    data = data.drop(columns=['Unnamed: 0'])

print("Dataset loaded successfully!")
print(data.head())

print("\nDataset Info:")
print(data.info())
print("\nMissing values:", data.isnull().sum().sum())
print("\nStatistical summary:")
print(data.describe())

plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
sns.scatterplot(x=data['TV'], y=data['sales'])
plt.title('TV Advertising vs Sales')
plt.subplot(1, 3, 2)
sns.scatterplot(x=data['radio'], y=data['sales'])
plt.title('Radio Advertising vs Sales')
plt.subplot(1, 3, 3)
sns.scatterplot(x=data['newspaper'], y=data['sales'])
plt.title('Newspaper Advertising vs Sales')
plt.tight_layout()
plt.savefig('eda_plots.png')
print("\nEDA plots saved as 'eda_plots.png'")

correlation = data.corr()
print("\nCorrelation with Sales:")
print(correlation['sales'].sort_values(ascending=False))

X = data[['TV', 'radio', 'newspaper']]
y = data['sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining set size: {X_train.shape[0]} records")
print(f"Test set size: {X_test.shape[0]} records")

model = LinearRegression()
model.fit(X_train, y_train)
print("\nModel training completed!")

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse:.2f}")
print(f"R-squared Score: {r2:.3f}")
print("\nModel coefficients:")
print(f"TV coefficient: {model.coef_[0]:.3f}")
print(f"Radio coefficient: {model.coef_[1]:.3f}")
print(f"Newspaper coefficient: {model.coef_[2]:.3f}")
print(f"Intercept: {model.intercept_:.3f}")

joblib.dump(model, 'model.pkl')
print("\n✅ Model saved as 'model.pkl'")