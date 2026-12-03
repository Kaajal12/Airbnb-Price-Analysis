from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

#picking the four features neighborhood, distance to the city which is location, room type, and rooms
columns = ["price", "neighbourhood_cleansed", "latitude", "longitude", "room_type", "accommodates",]

#reading in the csv files
file_one = pd.read_csv("newYorkCity.csv", usecols=columns).assign(city="NYC")
file_two = pd.read_csv("jerseyCity.csv", usecols=columns).assign(city="Jersey City")

#make the dataframe
df = pd.concat([file_one, file_two]).dropna()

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

first_part, second_part = train_test_split(df, test_size=0.1, random_state=30)
median = first_part.groupby("neighbourhood_cleansed")["price"].median()

value = first_part["neighbourhood_cleansed"].map(median)

print("baseline rmse: ", mean_squared_error(first_part["price"], value) ** 0.5)
print("baseline mae val: ", mean_absolute_error(first_part["price"], value))
