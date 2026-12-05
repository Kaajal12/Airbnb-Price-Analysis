from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import numpy as np
import matplotlib.pyplot as plt

#picking the four features neighborhood, distance to the city which is location, room type, and rooms
columns = ["id", "price", "neighbourhood_cleansed", "latitude", "longitude", "room_type", "accommodates",]

#reading in the csv files
file_one = pd.read_csv("LA.csv", usecols=columns).assign(city="LA")
file_two = pd.read_csv("NYC.csv", usecols=columns).assign(city="NYC")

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

df.to_csv("preProcessedData.csv.gz", index = False)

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

# baseline model results: predictions are off by $275 on average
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
print("Linear Regression R^2: ", my_model.score(X_test, y_test))
# adding these features does improve the model these both result in lower errors 

# currently, we have 2 models
# Model 1: Baseline (neighborhood median prices)
# Model 2: Linear Regression (all four features: neighborhood, room type, accommodates, and distance to the city center)

# Model 3: Location-Only Regression Model
X_location = df[["neighbourhood_cleansed", "dist_center"]]
y_location = df["log_price"]

X_train_loc, X_test_loc, y_train_loc, y_test_loc = train_test_split(X_location, y_location, test_size=0.1, random_state=30)
categorical_features_loc = ["neighbourhood_cleansed"]
numerical_features_loc = ["dist_center"]

# creating a preprocessor for the location-only model
preprocessor_loc = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features_loc),
        ("num", StandardScaler(), numerical_features_loc),
    ])

# building the location-only model
model_location = Pipeline(steps=[("preprocessor", preprocessor_loc), ("regressor", LinearRegression())])

# training the model
model_location.fit(X_train_loc, y_train_loc)

# making predictions
predictions_loc = model_location.predict(X_test_loc)

print("Location-Only Regression RMSE: ", mean_squared_error(y_test_loc, predictions_loc) ** 0.5)
print("Location-Only Regression MAE: ", mean_absolute_error(y_test_loc, predictions_loc))
print("Location-Only Regression R^2: ", model_location.score(X_test_loc, y_test_loc))

# The R^2 value achieved is 0.29, meaning that the neighborhood and distance to the city center explain about 29% of the variance in log price. 
# This indicates that while location can be an important factor, there are other significant factors affecting the price that are not captured by this model.

# Model 4: Property-Only Regression Model
X_property = df[["room_type", "accommodates"]]
y_property = df["log_price"]

X_train_prop, X_test_prop, y_train_prop, y_test_prop = train_test_split(X_property, y_property, test_size=0.1, random_state=30)

categorical_features_prop = ["room_type"]
numerical_features_prop = ["accommodates"]

preprocessor_prop = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features_prop),
        ("num", StandardScaler(), numerical_features_prop),
    ])

# building the property-only model
model_property = Pipeline(steps=[("preprocessor", preprocessor_prop), ("regressor", LinearRegression())])

# training the model
model_property.fit(X_train_prop, y_train_prop)

# making predictions
predictions_prop = model_property.predict(X_test_prop)

print("Property-Only Regression RMSE: ", mean_squared_error(y_test_prop, predictions_prop) ** 0.5)
print("Property-Only Regression MAE: ", mean_absolute_error(y_test_prop, predictions_prop))
print("Property-Only Regression R^2: ", model_property.score(X_test_prop, y_test_prop))

# The model that performed the best was Model 2, the Linear Regression model that used all four features: neighborhood, room type, accommodates, and distance to the city center.
# The results are showing that property features are a stronger predictor of prices than location features
# Location-only R²: 28.64% — Neighborhood and distance explain 28.64% of price variation.
# Property-only R²: 41.94% — Room type and accommodates explain 41.94% of price variation.

plt.scatter(y_test, predictions, alpha = 0.2)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color = "red")
plt.xlabel("True value for price")
plt.ylabel("Predicted value for price")
plt.title("Model Price Predictions vs. True Test Values")
plt.show()

# model works well for average-priced items
# loses some accuracy at the low and high extremes 


# K-Means Clustering ML Algorthithm
X_property_cluster = df[["room_type", "accommodates"]]

preprocessor_cluster = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["room_type"]),
        ("num", StandardScaler(), ["accommodates"]),
    ])

X_processed = preprocessor_cluster.fit_transform(X_property_cluster)

# fidn the best number of clusters using silhouette score
silhouette_scores = []
for n_clusters in range(2, 11):
    kmeans = KMeans(n_clusters=n_clusters, random_state=30, n_init=10)
    cluster_labels = kmeans.fit_predict(X_processed)
    silhouette_avg = silhouette_score(X_processed, cluster_labels, sample_size=min(1000, len(X_processed)), random_state=30)
    silhouette_scores.append(silhouette_avg)

scores_df = pd.DataFrame({"K": list(range(2, 11)), "silhouette_score": silhouette_scores})

print("Silhouette Scores for Different K Values:")
print(scores_df)

# Plotting the silhouette scores to visualize the best number of clusters
plt.plot(scores_df["K"], scores_df["silhouette_score"], marker='o')
plt.title("Silhouette Scores for Different K Values")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(range(2, 11))
plt.grid()
plt.show()

# training the final KMeans model with the best number of clusters
best_k = scores_df.loc[scores_df["silhouette_score"].idxmax(), "K"]
kmeans_final = KMeans(n_clusters=int(best_k), random_state=30, n_init=10)
df["cluster"] = kmeans_final.fit_predict(X_processed)

# analyzing the prices across cluters
cluster_results = df.groupby("cluster")["price"].agg(["mean", "median", "count"]).reset_index()
print("Cluster Analysis Results:")
print(cluster_results)

room = pd.crosstab(df["cluster"], df["room_type"], normalize="index") * 100
print("Room Type Distribution Across Clusters (%):")
print(room)

# visualize median prices across clusters
plt.bar(cluster_results["cluster"], cluster_results["median"])
plt.title("Median Prices Across Clusters")
plt.xlabel("Cluster")
plt.ylabel("Median Price")
plt.show()

# average accomodation capacity
plt.figure(figsize=(10, 6))
plt.bar(cluster_results["cluster"], df.groupby("cluster")["accommodates"].mean())
plt.title("Average Accommodation Capacity Across Clusters")
plt.xlabel("Cluster")
plt.ylabel("Average Accommodates")
plt.show()