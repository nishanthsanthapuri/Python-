import pandas as pd

df = pd.DataFrame({
    "age":[22,25,None,35,40,28,None,45],
    "salary":[25000,30000,50000,None,80000,45000,55000,90000],
    "city":["Hyd","Hyd","Bang","Chennai","Bang","Hyd","Chennai","Bang"],
    "purchased":["No","No","Yes","Yes","Yes","No","Yes","Yes"]
})
df["age"] = df["age"].fillna(df["age"].mean())
df["salary"] = df["salary"].fillna(df["salary"].mean())
df["purchased"]=df["purchased"].map(lambda x:1 if x=="Yes" else 0)
df = pd.get_dummies(df, columns=["city"],dtype=int)
print(df)
x = df.drop("purchased", axis=1)
y=df["purchased"]   
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=LogisticRegression(max_iter=1000)
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print(accuracy_score(y_test,y_pred))
print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred))
print(df.corr())
print(df.corr()["purchased"])
corr=df.corr()["purchased"]
selected_features=corr[abs(corr)>0.5].index.drop("purchased")
print(selected_features)
print(df[list(selected_features)+["purchased"]])
