# Exercise 1
def compute_cost(x,y,w,b):
    m = x.shape[0]
    f_wb = w * x + b  
    cost = sum((f_wb - y) ** 2) / (2 * m)
    return cost

# Exercise 2
def compute_gradient(x,y,w,b):
    m = x.shape[0]
    f_wb = w*x + b
    dj_dw = sum((f_wb - y) * x) / m
    dj_db = sum(f_wb - y) / m
    return dj_dw, dj_db
