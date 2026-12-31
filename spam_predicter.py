import pandas as pd 
from sklearn.model_selection import train_test_split,cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("spam.csv")
print(df.columns)

en = LabelEncoder()
df["label_num"] = en.fit_transform(df["label"])
X = df["message"]
y = df["label_num"]
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
ve = TfidfVectorizer(stop_words="english")
X_train_v = ve.fit_transform(X_train)
X_test_v = ve.transform(X_test)
model = MultinomialNB()
model.fit(X_train_v,y_train)
y_pred = model.predict(X_test_v)
ys_pred = model.predict(X_train_v)
print("test acc ",round(accuracy_score(y_test,y_pred)))
print("train acc",round(accuracy_score(y_train,ys_pred)))

model = LogisticRegression()
model.fit(X_train_v,y_train)
print(round(accuracy_score(y_train,model.predict(X_train_v)),3))
print(round(accuracy_score(y_test,model.predict(X_test_v)),3))


    