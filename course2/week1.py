import tensorflow as tf
import numpy as np
model = tf.keras.models.Sequential(
    [               
        tf.keras.Input(shape=(400,)),    #specify input size
        tf.keras.layers.Dense(25,activation='sigmoid'),
        tf.keras.layers.Dense(15,activation='sigmoid'),
        tf.keras.layers.Dense(1,activation='sigmoid'),
    ], name = "my_model" 
)                            

def my_dense(a_in, W, b, g):
    """
    Computes dense layer
    Args:
      a_in (ndarray (n, )) : Data, 1 example 
      W    (ndarray (n,j)) : Weight matrix, n features per unit, j units
      b    (ndarray (j, )) : bias vector, j units  
      g    activation function (e.g. sigmoid, relu..)
    Returns
      a_out (ndarray (j,))  : j units
    """
    units = W.shape[1]
    a_out = np.zeros(units)
    for j in range(units):
        W_j = W[:,j]
        tmp = np.dot(a_in,W_j)+b[j]
        a_out[j]=g(tmp)
    return(a_out)

def my_dense_vector(a_in,W,b,g):
    """
    Computes dense layer (vectorized version)
    Args:
      a_in (ndarray (n, )) : Data, 1 example 
      W    (ndarray (n,j)) : Weight matrix, n features per unit, j units
      b    (ndarray (j, )) : bias vector, j units  
      g    activation function (e.g. sigmoid, relu..)
    Returns
      a_out (ndarray (j,))  : j units
    """
    z1 = np.matmul(a_in, W) + b  
    a_out = g(z1)
    return a_out

# 多个样本
# A technique called broadcasting is used to vectorize the computation of the linear combination of inputs.
def my_dense_v(A_in, W, b, g):
    """
    Computes dense layer
    Args:
      A_in (ndarray (m,n)) : Data, m examples, n features each
      W    (ndarray (n,j)) : Weight matrix, n features per unit, j units
      b    (ndarray (1,j)) : bias vector, j units  
      g    activation function (e.g. sigmoid, relu..)
    Returns
      A_out (tf.Tensor or ndarray (m,j)) : m examples, j units
    """
    z1 = np.matmul(A_in,W)+b
    A_out = g(z1)
    return(A_out)