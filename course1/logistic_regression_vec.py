import numpy as np
def sigmoid(z):
    return 1 /(1+np.exp(-z))

def compute_cost(X,y,w,b,*argv):
    m,n = X.shape
    # 向量化计算：一次性计算所有样本的预测值
    f_wb = sigmoid(X @ w + b)
    # 向量化计算成本函数
    cost = -np.sum(y * np.log(f_wb) + (1 - y) * np.log(1 - f_wb)) / m
    return cost

def compute_gradient(X,y,w,b,*argv):
    m,n = X.shape
    # 向量化计算：一次性计算所有样本的预测值
    f_wb = sigmoid(X @ w + b)
    # 向量化计算梯度
    dj_dw = (X.T @ (f_wb - y)) / m
    dj_db = np.sum(f_wb - y) / m
    return dj_dw, dj_db

def predict(X,w,b):
    # 向量化预测：一次性计算所有样本的预测值
    p = (sigmoid(X @ w + b) >= 0.5).astype(int)
    return p

def compute_cost_reg(X,y,w,b,lambda_ = 1):
    m,n = X.shape
    cost_without_reg = compute_cost(X,y,w,b)
    # 向量化计算正则化项：L2正则化
    reg_cost = lambda_ / (2 * m) * np.sum(w ** 2)
    total_cost = cost_without_reg + reg_cost
    return total_cost

def compute_gradient_reg(X,y,w,b,lambda_=1):
    m,n = X.shape
    dj_dw,dj_db = compute_gradient(X,y,w,b)
    # 向量化添加正则化项到梯度
    dj_dw += (lambda_ / m) * w
    return dj_dw,dj_db