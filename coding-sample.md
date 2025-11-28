# Python Machine Learning Coding Sample

This sample shows selected Python code from a restaurant recommendation project.  
I implemented K-means clustering and linear regression to predict user ratings based on restaurant features,  
including location and review data. This demonstrates skills in feature engineering, geospatial clustering,  
and predictive modeling relevant to quantitative epidemiology.

```python
from random import sample

from abstractions import *
from data import ALL_RESTAURANTS, CATEGORIES, USER_FILES, load_user_file
from ucb import main
from utils import distance, mean, zip, enumerate
from visualize import draw_map

##################################
# Phase 2: Unsupervised Learning #
##################################


def find_closest(location, centroids):
    """Return the centroid in centroids that is closest to location.
    If multiple centroids are equally close, return the first one.
    """
    min_dist = distance(location, centroids[0])
    closest = centroids[0]

    for centroid in centroids:
        dist = distance(location, centroid)
        if dist < min_dist:
            min_dist = dist
            closest = centroid
    return closest


def group_by_key(pairs):
    """Given a list of [key, value] pairs, return a list that groups
    values by their key.
    """
    keys = []
    for key, _ in pairs:
        if key not in keys:
            keys.append(key)
    return [[v for k, v in pairs if k == key] for key in keys]


def group_by_centroid(restaurants, centroids):
    """Return a list of clusters, where each cluster contains all
    restaurants nearest to a corresponding centroid.
    """
    cent_rest_list = []

    for restaurant in restaurants:
        closest_centroid = find_closest(restaurant_location(restaurant), centroids)
        cent_rest_list.append([closest_centroid, restaurant])

    return group_by_key(cent_rest_list)


def find_centroid(cluster):
    """Return the centroid of the locations of the restaurants in cluster."""
    lats = []
    longs = []

    for restaurant in cluster:
        lats.append(restaurant_location(restaurant)[0])
        longs.append(restaurant_location(restaurant)[1])

    mean_of_lats = mean(lats)
    mean_of_longs = mean(longs)

    return [mean_of_lats, mean_of_longs]


def k_means(restaurants, k, max_updates=100):
    """Use k-means to group restaurants by location into k clusters."""
    assert len(restaurants) >= k, 'Not enough restaurants to cluster'
    previous_centroids = []
    n = 0
    centroids = [restaurant_location(r) for r in sample(restaurants, k)]

    while previous_centroids != centroids and n < max_updates:
        previous_centroids = centroids
        groups = group_by_centroid(restaurants, centroids)
        centroids = [find_centroid(cluster) for cluster in groups]
        n += 1
    return centroids


def find_predictor(user, restaurants, feature_fn):
    """Return a score predictor for a user by performing least-squares
    linear regression using feature_fn on the items in restaurants.
    Also return the R^2 value of this model.
    """
    reviews_by_user = {
        review_restaurant_name(review): review_score(review)
        for review in user_reviews(user).values()
    }

    xs = [feature_fn(r) for r in restaurants]
    ys = [reviews_by_user[restaurant_name(r)] for r in restaurants]

    s_xx = sum((x - mean(xs)) ** 2 for x in xs)
    s_yy = sum((y - mean(ys)) ** 2 for y in ys)
    s_xy = sum((x - mean(xs)) * (y - mean(ys)) for x, y in zip(xs, ys))

    b = s_xy / s_xx
    a = mean(ys) - b * mean(xs)
    r_squared = (s_xy ** 2) / (s_xx * s_yy)

    def predictor(restaurant):
        return b * feature_fn(restaurant)

    return predictor, r_squared


def best_predictor(user, restaurants, feature_fns):
    """Find the feature that gives the highest R^2 value for predicting
    scores by the user; return a predictor using that feature.
    """
    reviewed = user_reviewed_restaurants(user, restaurants)
    predictors = [find_predictor(user, reviewed, f) for f in feature_fns]
    best = max(predictors, key=lambda pair: pair[1])
    return best[0]


def rate_all(user, restaurants, feature_fns):
    """Return the predicted scores of restaurants by user using the best
    predictor based on a function from feature_fns.
    """
    predictor = best_predictor(user, ALL_RESTAURANTS, feature_fns)
    reviewed = user_reviewed_restaurants(user, restaurants)

    ratings = {}
    for restaurant in restaurants:
        name = restaurant_name(restaurant)
        if restaurant in reviewed:
            ratings[name] = user_score(user, name)
        else:
            ratings[name] = predictor(restaurant)
    return ratings
