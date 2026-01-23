import time
from collections import deque,namedtuple
import gym
import numpy as np
import PIL.Image
import tensorflow as tf
import utils
from pyvirtualdisplay import Display
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense,Input
from tensorflow.keras.losses import MSE
from tensorflow.keras.optimizers import Adam
# Exercise 1: Build the Q-Network
q_network = Sequential([
    Input(state_size),
    Dense(64,activation = 'relu'),
    Dense(64,activation='relu'),
    Dense(num_actions)
])
target_q_network = Sequential([
    Input(state_size),
    Dense(64,activation = 'relu'),
    Dense(64,activation='relu'),
    Dense(num_actions)
])
optimizer = Adam(learning_rate=ALPHA)

# Exercise 2
def compute_loss(experiences,gamma,q_network,target_q_network):
    states, actions, rewards, next_states, dones = experiences
    max_qsa = tf.reduce_max(target_q_network(next_states),axis=-1)
    y_targets = rewards + gamma * max_qsa * (1 - done_vals)
    q_values = q_network(states)
    q_values = tf.gather_nd(q_values,tf.stack([tf.arange(q_values.shape[0]),tf.cast(actions, tf.int32)],axis=1))
    loss = MSE(y_targets,q_values)