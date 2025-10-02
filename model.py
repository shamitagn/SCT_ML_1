import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Sample dummy dataset
data = pd.DataFrame({
    'area': [1000, 1500, 2000, 2500, 3000],
    'bedrooms': [2, 3, 3, 4, 4],
    'bathrooms': [1, 2, 2, 3, 3],
    'price': [200000, 300000, 400000, 500000, 600000]
})

X = data[['area', 'bedrooms', 'bathrooms']]
y = data['price']

model = LinearRegression()
model.fit(X, y)

# Save the trained model
pickle.dump(model, open('model.pkl', 'wb'))

print("✅ Model trained and saved as model.pkl")
