from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split, cross_val_score
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("preProcessedData.csv.gz")

first_part, second_part = train_test_split(df, test_size=0.1, random_state=30)

training = first_part["log_price"]

location = ["neighbourhood_cleansed", "dist_center"]
rental = ["accommodates", "room_type"]

feature = {"Only feature location" : location, "Only rental": rental, "Both location and rental": location + rental}

five_fold = []

for i, j in feature.items():
    val = pd.get_dummies(first_part[j])
    rmse = -cross_val_score(LinearRegression(), val, training, cv = 5, scoring = "neg_root_mean_squared_error").mean()
    mae = -cross_val_score(LinearRegression(), val, training, cv = 5, scoring = "neg_mean_absolute_error").mean()
    r2 = cross_val_score(LinearRegression(), val, training, cv = 5, scoring = "r2").mean()
    five_fold.append((i, rmse, mae, r2))

frame = pd.DataFrame(five_fold, columns=["Specific model", "RMSE", "MAE", "R2"])
print(frame.to_string(index=False))

#data exploring is through the plots
#rmse to show improvement for k fold cross validation
#where for only location about 0.3 where distance/neighborhood have 0.3 change in price
#about 0.4 for rental
# with both features it is about 0.6
 
plt.bar(frame["Specific model"], frame["RMSE"])
plt.title("5-fold R Squared")
plt.ylabel("R Squared")
#adds to fact that listing matters more than location
plt.show()
