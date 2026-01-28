# Importing the dependencies

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics

import pandas as pd
Gold_dataset=pd.read_csv('/content/gld_price_data.csv')

#Printing the top 5 rows of the datset
Gold_dataset.head(5)

Gold_dataset.shape

#Extracting the year from the Datset
Gold_dataset.Date=pd.to_datetime(Gold_dataset.Date)
Gold_dataset['Year']=Gold_dataset['Date'].dt.year
Gold_dataset

Gold_dataset['Year'].value_counts()

#Checking the misssing value
Gold_dataset.isnull().sum()

#Getting the statistical measure of the dataset
Gold_dataset.describe()

# Correaltion

1)Positive Correlation

2)Negative Correlation

correlation = Gold_dataset.corr(numeric_only=True)

#Constructing the heatmap to understand the correlation
plt.figure(figsize=(8,8))
sns.heatmap(correlation,cbar=True,square=True,fmt='.1f',annot=True,annot_kws={'size':8},cmap='Blues')

#Correalation value for the GLD
print(correlation['GLD'])

#Checking the distribution for the GLD plot
sns.distplot(Gold_dataset['GLD'],color='green');

X=Gold_dataset.drop(['Date','GLD'],axis=1)
Y=Gold_dataset['GLD']

Splitting into training data and test data

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=2)

regressor=RandomForestRegressor(n_estimators=100)

regressor.fit(X_train,Y_train)

test_data_prediction = regressor.predict(X_test)

print(test_data_prediction)

# R squared error
error_score=metrics.r2_score(Y_test,test_data_prediction)
print("R squared error: ",error_score)

# Comparing the actual value and the predicted value

Y_test=list(Y_test)

plt.plot(Y_test,color='blue',label='Actual Value')
plt.plot(test_data_prediction,color='green',label='Predicted Value')
plt.title("Actualvalue vs Predicted Value")
plt.xlabel("Number of Observation")
plt.ylabel("GLD Price")
plt.legend()