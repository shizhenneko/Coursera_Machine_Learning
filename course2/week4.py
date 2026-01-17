import numpy as np
def compute_entropy(y):
    entropy= 0.
    if len(y) == 0:
        return entropy
    p_1 = np.sum(y==1)/len(y)
    if p_1 == 1. or p_1 == 0.:
        return entropy
    entropy = -p_1*np.log2(p_1)-(1-p_1)*np.log2(1-p_1)
    return entropy

def split_dataset(X,node_indices,feature):
    left_indices = []
    right_indices = []
    for node in node_indices:
        if X[node,feature] == 1:
            left_indices.append(node)
        else:
            right_indices.append(node)
    return left_indices,right_indices

def compute_information_gain(X,y,node_indices,feature):
    left_indices,right_indices = split_dataset(X,node_indices,feature)
    X_node,y_node = X[node_indices],y[node_indices]
    X_left,y_left = X[left_indices],y[left_indices]
    X_right,y_right = X[right_indices],y[right_indices]
    information_gain = 0
    node_entropy = compute_entropy(y_node)
    left_entropy = compute_entropy(y_left)
    right_entropy = compute_entropy(y_right)
    if len(X_node)!=0:
        w_left = len(X_left)/len(X_node) 
        w_right = len(X_right)/len(X_node)
        weighted_entropy = w_left * left_entropy + w_right * right_entropy
        information_gain = node_entropy - weighted_entropy
    else:
        return information_gain

def get_best_split(X,y,node_indices):
    num_features = X.shape[1]
    best_feature = -1
    best_information_gain = 0
    for feature in range(num_features):
        information_gain = compute_information_gain(X,y,node_indices,feature)
        if information_gain > best_information_gain:
            best_information_gain = information_gain
            best_feature = feature
    return best_feature