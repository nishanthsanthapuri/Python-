import pandas as pd

df = pd.DataFrame({
    "age":[22,25,30,35,40,28,32,45],
    "salary":[25000,30000,50000,60000,80000,45000,55000,90000],
    "purchased":[0,0,1,1,1,0,1,1]
})
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix,roc_auc_score,r2_score,mean_squared_error,mean_absolute_error
x=df.drop("purchased",axis=1)
y=df["purchased"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model1=KNeighborsClassifier(n_neighbors=1)
model2=KNeighborsClassifier(n_neighbors=3)
model3=KNeighborsClassifier(n_neighbors=5)
# Why is scaling important for KNN?

# Answer:

# KNN is distance-based. Features with larger magnitudes 
#     dominate the distance calculation, so scaling ensures all features contribute equally.

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
model1.fit(x_train,y_train)
model2.fit(x_train,y_train)
model3.fit(x_train,y_train)
y_pred1=model1.predict(x_test)
y_pred2=model2.predict(x_test)
y_pred3=model3.predict(x_test)
acc1=accuracy_score(y_test,y_pred1)
acc2=accuracy_score(y_test,y_pred2)
acc3=accuracy_score(y_test,y_pred3)
if(acc1>acc2 and acc1>acc3):
    print("Best model is KNN with k=1", acc1)
elif(acc2>acc3):
    print("Best model is KNN with k=3", acc2)
else:
    print("Best model is KNN with k=5")

    import pandas as pd

# # Read Excel
# df = pd.read_excel("student_data.xlsx", sheet_name=0)  # sheet_name=0 means first sheet

# # Save as CSV
# df.to_csv("student_data.csv", index=False)

# print(df.shape)   # confirm rows & columns
# df.head()