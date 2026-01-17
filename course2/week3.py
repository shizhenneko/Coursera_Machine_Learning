import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.activations import relu,linear
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.optimizers import Adam

def eval_mse(y,yhat):
    m = len(y)
    err = 0.0
    for i in range(m):
        err += (y[i] - yhat[i])**2
    return err/(2*m)

def eval_mse_vec(y,yhat):
    m = len(y)
    err = np.sum((y - yhat)**2)
    return err/(2*m)

def eval_cat_err(y,yhat):
    m = len(y)
    incorrect = 0 
    for i in range(m):
        if y[i] != yhat[i]:
            incorrect += 1
    cerr = incorrect/m
    return(cerr)

def eval_cat_err_vec(y,yhat):
    m = len(y)
    incorrect = np.sum(y != yhat)
    return incorrect/m

tf.random.set_seed(1234)
model = Sequential(
    [
        Dense(120,activation='relu'),
        Dense(40,activation='relu'),
        Dense(6,activation='linear')
    ],
    name = "my_model"
)
model.compile(
    optimizer=Adam(learning_rate=0.01),
    loss=SparseCategoricalCrossentropy(from_logits=True),
)

tf.random.set_seed(1234)
model_s = Sequential(
    [
        Dense(6,activation='relu'),
        Dense(6,activation='linear')
    ], name = "Simple"
)
model_s.compile(
    loss=SparseCategoricalCrossentropy(from_logits=True),
    optimizer=Adam(learning_rate=0.01),
)

tf.random.set_seed(1234)
model_r = Sequential(
    [
        Dense(120,activation='relu',kernel_regularizer=tf.keras.regularizers.l2(0.1)),
        Dense(40,activation='relu',kernel_regularizer=tf.keras.regularizers.l2(0.1)),
        Dense(6,activation='linear')
        
    ], name= None
)
model_r.compile(
    loss=SparseCategoricalCrossentropy(from_logits=True),
    optimizer=Adam(0.01),
)
