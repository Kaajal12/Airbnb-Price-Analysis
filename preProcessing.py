from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np

#picking the four features neighborhood, distance to the city which is location, room type, and rooms
columns = ["id", "price", "neighbourhood_cleansed", "latitude", "longitude", "room_type", "accommodates",]

#reading in the csv files
file_one = pd.read_csv("newYorkCity.csv", usecols=columns).assign(city="NYC")
file_two = pd.read_csv("jerseyCity.csv", usecols=columns).assign(city="Jersey City")

#make the dataframe
df = pd.concat([file_one, file_two], ignore_index=True).dropna()
df=df.drop_duplicates(subset=["id"])

#get rid of dollar sign in price
df["price"] = df["price"].str.replace("$", "", regex=False).str.replace(",", "", regex = False).astype(float)

#getting the distance values
df = df[df["price"].between(*df["price"].quantile([0.01, 0.99]))]
df["log_price"] = np.log(df["price"])

amt = df.groupby("city")[["latitude", "longitude"]].transform("median")
lat = (df["latitude"] - amt["latitude"]) * 111
long = (df["longitude"] - amt["longitude"]) * 85
df["dist_center"] = np.sqrt(lat**2 + long**2)

#baseline/testing and training split
# for each correct neighborhood in the correct city
first_part, second_part = train_test_split(df, test_size=0.1, random_state=30)
median = first_part.groupby(["city", "neighbourhood_cleansed"])["price"].median()

value = second_part.set_index(["city", "neighbourhood_cleansed"]).index.map(median)

# Handle neighborhoods that don't appear in the training data
value = value.fillna(first_part["price"].median())

print(df.head())
# evaluation
# using second part here because evalutating the baseline on the test data


# this shows if predictions are penalized for being off by a lot, in dollars
print("baseline rmse: ", mean_squared_error(second_part["price"], value) ** 0.5)
# this shows how much, if any, the predictions are off by on average, in dollars
print("baseline mae val: ", mean_absolute_error(second_part["price"], value))

# Model Building
# predicting the log of the price instead of the price itself, since the log of the price is more normally distributed
# considering only the median log price of the neighborhood in the city as a baseline model
median = first_part.groupby(["city", "neighbourhood_cleansed"])["log_price"].median()
value = second_part.set_index(["city", "neighbourhood_cleansed"]).index.map(median)

# if a neighborhood is not in the training data, use the median log price of the training data instead
value = pd.Series(value, index=second_part.index).fillna(first_part["log_price"].median())

print("baseline rmse log: ", mean_squared_error(second_part["log_price"], value) ** 0.5)
print("baseline mae log: ", mean_absolute_error(second_part["log_price"], value))

# baseline model results: predictions are off by $138 on average
# neighborhood median prices have a good starting point but we need to consider other features to improve our model

# Building a Linear Regression Model
# features 
X = df[["neighbourhood_cleansed", "room_type", "accommodates", "dist_center"]]
# target
y = df["log_price"]

# splitting data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=30)

categorical_features = ["neighbourhood_cleansed", "room_type"]
numerical_features = ["accommodates", "dist_center"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat",  OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", StandardScaler(), numerical_features),
    ])

# building the model
my_model = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())])

# training
my_model.fit(X_train, y_train)

# predicting
predictions = my_model.predict(X_test)

# Evaluation: these metrics are measuring errors in predicting log price
print("Linear Regression RMSE: ", mean_squared_error(y_test, predictions) ** 0.5)
print("Linear Regression MAE: ", mean_absolute_error(y_test, predictions))

# adding these features does improve the model these both result in lower errors 