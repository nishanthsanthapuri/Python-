import pandas as pd

df = pd.DataFrame({
    "age":[22,25,30,35,40,28,32,45],
    "salary":[25000,30000,50000,60000,80000,45000,55000,90000]
})
x=df[["age"]]
y=df["salary"]
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
model=LinearRegression()
model.fit(x_train,y_train)
print(model.predict(pd.DataFrame({"age":[33]})))
print(model.coef_)
print(model.intercept_)
print(model.predict(x_test))
print(mean_squared_error(y_test,model.predict(x_test)))
print(r2_score(y_test,model.predict(x_test)))