# Pandas库相关

`import pandas as pd`导入pandas库

`df=pd.read_csv("heart.csv")`使用pandas库的`read_csv()`函数读取名为`"heart.csv"`的`CSV`文件，并将其加载到一个`DataFrame`对象`df`中。

`df.head()`显示`DataFrame`的前5行数据。
```
cat_variables= ['Sex',
'ChestPainType',
'RestingECG',
'ExerciseAngina',
'ST_Slope'
] 
```
这部分是选择想要热编码的特征

`df =pd.get_dummies(data=df,prefix=cat_variables,columns=cat_variables)`
这一行完成了热编码功能

`feature=[x for x in df.columns if x not in 'HeartDisease']`
移除目标，选择特征


# sklearn库相关

```
from sklearn.tree import DecisionTreeClasssifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
```

首先我们要完成训练集的分割
`X_train,X_val,y_train,y_val = train_test_split(df[features],df['HeartDisease'],train_size=0.8,random_state = RANDOM_STATE)`

接着进行一个训练流程
```
min_samples_split_list = [2,10,30,50]
max_depth_list = [1,2,3,4]
```

```
accuracy_list_train = []
accuracy_list_val = []
for min_samples_split in min_samples_split_list:
    model = DecisionTreeClassifier(min_samples_split = min_samples_split,random_state = RANDOM_STATE).fit(X_train,y_train)
    predictions_train = model.predict(X_train)
    predictions_val = model.predict(X_val)
    accuracy_train = accuracy_score(predictions_train,y_train)
    accuracy_val = accuracy_score(predictions_val,y_val)
    accuracy_list_train.append(accuracy_train)
    accuracy_list_val.append(accuracy_val)
```
对于max_depth也是同理
```
accuracy_list_train = []
accuracy_list_val = []
for max_depth in max_depth_list:
    model = DecisionTreeClassifier(max_depth=max_depth,random_state = RANDOM_STATE).fit(X_train,y_train)
    predictions_train = model.predict(X_train)
    predictions_val = model.predict(X_val)
    accuracy_train = accuracy_score(predictions_train,y_train)
    accuracy_val = accuracy_score(predictions_val,y_val)
    accuracy_list_train.append(accuracy_train)
    accuracy_list_val.append(accuracy_val)
```

# Random Forest

流程大致相同，只要把DecisionTreeClassifier换为RandomForestClassifier

**随机森林多了一个可选的参数:n_estimators**可以选择决策树数量

# XGBoost

要分割一下
`n = int(len(X_train)*0.8)`
`X_train_fit,X_train_eval,y_train_fit,y_train_eval = X_train[:n],X_train[n:],y_train[:n],y_train[n:]`

然后
```
xgb_model = XGBClassifier(n_estimators=500,learning_rate = 0.1,verbosity = 1,random_state = RANDOM_STATE)
xgb_model.fit(X_train_fit,y_train_fit,eval_set=[(X_train_eval,y_train_eval)],early_stopping_rounds=10)
```
确定500棵决策树，学习率0.1,输出等级1警告及以上，种子可重复，然后训练集以及交叉测试集给定，10轮未提升停止训练

