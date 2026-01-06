# -*- coding: utf-8 -*-
"""
Created on Sat Jan  3

@author: josep

Using dataset provided by UCIrvine - https://archive.ics.uci.edu/dataset/242/energy+efficiency
"""

# Imports

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn import linear_model
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# input data cleaning

data = pd.read_excel("ENB2012_data.xlsx")
del data['Y2']

X = data[['X1','X2','X3','X4','X5','X6','X7','X8']]
y = data[['Y1']]

# Analyze input data

def input_plots(x_val):
    for column in x_val: # Heating Load Plots
        plt.figure()
        plt.scatter(data[column], data['Y1'])
        plt.xlabel(column)
        plt.ylabel('Heating Load (Y1)')
        plt.title(f'{column} vs Heating Load')
        plt.show()
    return
    
def correlation_heatmap(data):
    plt.figure(figsize=(10,8))
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.show()
    return

input_plots(X)
correlation_heatmap(data)


# ML Processing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create and Fit non-tuned model
#model = linear_model.LinearRegression()
#model = DecisionTreeRegressor(max_depth=5, random_state=42)
model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Evaluate Model's Performance
prediction = model.predict(X_test)
mse = mean_squared_error(y_test, prediction)
r2 = r2_score(y_test, prediction)

print(f'R2 Score: {r2:.3f}')
print(f'Mean Squared Error: {mse:.3f}')

plt.figure(figsize=(8,5))
plt.scatter(y_test, prediction, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')  # perfect prediction line
plt.xlabel('Actual Y1')
plt.ylabel('Predicted Y1')
plt.title('Actual vs Predicted Heating Load')
plt.show()