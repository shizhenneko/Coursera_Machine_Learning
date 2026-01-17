import numpy as np
def sigmoid(z):
    return 1 /(1+np.exp(-z))

def compute_cost(X,y,w,b,*argv):
    m,n = X.shape
    cost = 0.0
    for i in range(m):
        cost += -y[i]*np.log(sigmoid(X[i]@w+b))-(1-y[i])*np.log(1-sigmoid(X[i]@w+b))
    return cost/m

def compute_gradient(X,y,w,b,*argv):
    m,n = X.shape
    dj_dw = np.zeros(w.shape)
    dj_db = 0
    for i in range(m):
        dj_db += sigmoid(X[i]@w+b)-y[i]
        for j in range(n):
            dj_dw[j] += (sigmoid(X[i]@w+b)-y[i])*X[i][j]
    dj_dw /= m
    dj_db /= m
    return dj_dw, dj_db

def predict(X,w,b):
    m,n = X.shape
    p = np.zeros(m)
    for i in range(m):
        p[i] = sigmoid(X[i]@w+b)>=0.5
    return p

def compute_cost_reg(X,y,w,b,lambda_ = 1):
    m,n = X.shape
    cost_without_reg = compute_cost(X,y,w,b)
    reg_cost = 0
    for j in range(n):
        reg_cost+= lambda_/(2*m) *w[j]**2
    total_cost = cost_without_reg + reg_cost
    return total_cost

def compute_gradient_reg(X,y,w,b,lambda_=1):
    m,n = X.shape
    dj_dw,dj_db = compute_gradient(X,y,w,b)
    for j in range(n):
        dj_dw[j] += lambda_/m *w[j]
    return dj_dw,dj_db