from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

user_degree = st.slider('Polynomial Degree', min_value=1, max_value=15, value=2)

@st.cache_data
def load_data():
    return pd.read_csv('car-prices.csv')

df = load_data()

poly = PolynomialFeatures(degree=user_degree)

X = df[['age']]
X_poly = poly.fit_transform(X)

y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
st.subheader(f'Model Accuracy (R² Score): {score:.4f}')


fig, ax = plt.subplots()

# Plot all actual data points in blue
ax.scatter(X, y, color='blue', label='Actual Price', alpha=0.5)

y_pred = model.predict(X_test)

# To draw a smooth predicted curve, we create a continuous range of ages
X_smooth = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
# Transform the smooth ages into polynomial features
X_smooth_poly = poly.transform(X_smooth)
# Predict prices for the smooth ages
y_smooth_pred = model.predict(X_smooth_poly)

st.subheader("Estimate Your Car's Price")
# User input
specific_age = st.number_input("Enter your car's age (in years):", min_value=1, max_value=30, value=5)

# Transform the input and predict
age_transformed = poly.transform([[specific_age]])
predicted_price = model.predict(age_transformed)[0]

st.success(f"A {specific_age}-year-old car is worth approximately **${predicted_price:,.0f}**")

ax.plot(X_smooth, y_smooth_pred, color='red', label=f'Predicted Curve (Degree {user_degree})', linewidth=2)

ax.set_xlabel('Age')
ax.set_ylabel('Price')
ax.set_title('Used Car Price vs Age')
ax.legend()

# 9. Send the matplotlib figure to Streamlit
st.pyplot(fig)