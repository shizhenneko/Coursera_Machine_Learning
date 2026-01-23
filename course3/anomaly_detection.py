import numpy as np

def estimate_gaussian(X):
    m,n = X.shape
    mu = np.mean(X,axis=0)
    var = np.var(X,axis=0)

    return mu,var

def select_threshold(y_val,p_val):
    best_epsilon = 0
    best_F1 = 0
    F1 = 0
    step_size = (max(p_val)-min(p_val))/1000

    for epsilon in np.arange(min(p_val),max(p_val),step_size):
        tp = np.sum((p_val<epsilon) & (y_val==1))
        fp = np.sum((p_val<epsilon) & (y_val==0))
        fn = np.sum((p_val>=epsilon) & (y_val==1))
        precision = tp/(tp+fp)
        recall = tp/(tp+fn)
        F1 = 2*precision*recall/(precision+recall)

        if F1 > best_F1:
            best_F1 = F1
            best_epsilon = epsilon
    return best_epsilon,best_F1