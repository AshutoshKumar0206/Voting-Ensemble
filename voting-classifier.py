import pandas as pd
import numpy as np
from sklearn.datasets import load_iris

df = pd.read_csv("../Iris.csv")
# df = pd.DataFrame(df.data, columns=df.feature_names)
# print(df.head())

df = df.iloc[:,1:] # removed id column
# print(df)

from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()
df['Species'] = encoder.fit_transform(df['Species'])

import seaborn as sns
import matplotlib.pyplot as plt
# sns.pairplot(df, hue='Species')
# plt.show()

new_df = df[df['Species'] != 0][['SepalLengthCm', 'SepalWidthCm', 'Species']]
# print(new_df.head())
# print(new_df.shape)

from sklearn.model_selection import train_test_split
x = df.iloc[:,0:2]
y = df.iloc[:,-1]

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

model1 = LogisticRegression()
model2 = RandomForestClassifier()
model3 = KNeighborsClassifier()
estimators = [('lr', model1), ('rf', model2), ('knn', model3)]

for estimator in estimators:
    X = cross_val_score(estimator[1], x, y, cv=10, scoring="accuracy")
    # print(estimator[0], np.round(np.mean(X), 2))

from sklearn.ensemble import VotingClassifier

## Case of Hard voting which is the default case  
vote = VotingClassifier(estimators=estimators)

X1 = cross_val_score(vote, x, y, cv=10, scoring="accuracy")
# print(np.round(np.mean(X1), 2))

## Soft Voting 
vote1 = VotingClassifier(estimators=estimators, voting='soft')

X2 = cross_val_score(vote1, x, y, cv=10, scoring="accuracy")
# print(np.round(np.mean(X2), 2))


#can also assign weights to model, biggest weight makes a model more important than other models
# for i in range(1, 4):
#     for j in range(1, 4):
#         for k in range(1, 4):
#             vc = VotingClassifier(estimators=estimators, voting='soft', weights=[i, j, k])
#             X3 = cross_val_score(vc, x, y, cv=10, scoring="accuracy")
#             print("for i={}, j={}, k={}".format(i, j, k), np.round(np.mean(X3), 2))


from sklearn.svm import SVC
from sklearn.datasets import make_classification

X3, y = make_classification(n_samples=1000, n_features=20, n_informative=15, n_redundant=5, random_state=2)

svm1 = SVC(probability=True, kernel='poly', degree=1)
svm2 = SVC(probability=True, kernel='poly', degree=2)
svm3 = SVC(probability=True, kernel='poly', degree=3)
svm4 = SVC(probability=True, kernel='poly', degree=4)
svm5 = SVC(probability=True, kernel='poly', degree=5)

estimates = [('svm1',svm1),('svm2',svm2),('svm3',svm3),('svm4',svm4),('svm5',svm5)]

# for estimator in estimators:
#     x = cross_val_score(estimator[1],X,y,cv=10,scoring='accuracy')
#     print(estimator[0],np.round(np.mean(x),2))

vote2 = VotingClassifier(estimators=estimates, voting='soft')
X4 = cross_val_score(vote2, X3, y, cv=10, scoring='accuracy')
print(np.round(np.mean(X4),2))