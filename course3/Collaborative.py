import numpy as np
import tensorflow as tf
from tensorflow import keras

def cofi_cost_func(X, W, b, Y, R, lambda_):
    """
    Compute the cost function for collaborative filtering.
    
    Args:
    X: User features matrix of shape (num_users, num_features)
    W: Feature weights matrix of shape (num_features, num_movies)
    b: User biases vector of shape (num_users, 1)
    Y: Ratings matrix of shape (num_users, num_movies)
    R: Indicator matrix of shape (num_users, num_movies) indicating which ratings are available
    lambda_: Regularization parameter
    
    Returns:
        J(float) : Cost
    """
    nm,nu = Y.shape
    J = 0
    for i in range(nm):
        for j in range(nu):
            if R[i,j] == 1:
                J += (np.dot(W[j,:],X[i,:])+b[0,j]-Y[i,j])**2
    for j in range(nu):
        J+=lambda_ * np.sum(W[j,:]**2)
    for i in range(nm):
        J+= lambda_ * np.sum(X[i,:]**2)
    J/=2
    return float(J)

def cofi_cost_func_v(X,W,b,Y,R,lambda_):
    j = (tf.linalg.matmul(X,tf.transpose(W))+b-Y)*R
    J = 0.5 * tf.reduce_sum(j**2) + (lambda_/2) * (tf.reduce_sum(X**2) + tf.reduce_sum(W**2))
    return J