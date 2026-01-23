import numpy as np
import numpy.ma as ma
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.model_selection import train_test_split
import tabulate
from recsysNN_utils import *

num_outputs = 32
tf.random.set_seed(1)
user_NN = tf.keras.models.Sequential([
    tf.keras.layers.Dense(256,activation = keras.activations.relu),
    tf.keras.layers.Dense(128,activation = keras.activations.relu),
    tf.keras.layers.Dense(num_outputs)
])
item_NN = tf.keras.models.Sequential([
    tf.keras.layers.Dense(256,activation = keras.activations.relu),
    tf.keras.layers.Dense(128,activation = keras.activations.relu),
    tf.keras.layers.Dense(num_outputs)
])
input_user = tf.keras.layers.Input(shape=(num_user_features))
vu = user_NN(input_user)
vu = tf.linalg.l2_normalize(vu,axis = 1)

input_item = tf.keras.layers.Input(shape=(num_item_features))
vm = item_NN(input_item)
vm = tf.linalg.l2_normalize(vm,axis=1)

output = tf.keras.layers.Dot(axes=1)([vu,vm])
model = tf.keras.Model([input_user,input_item],output)
model.summary()

def sq_dist(a,b):
    d = np.sum((a-b)**2)
    return d


