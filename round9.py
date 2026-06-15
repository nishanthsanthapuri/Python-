import pandas as pd
# Step 1: Load Dataset

df=pd.read_csv("C:\\Users\\mounika chintakayala\\Downloads\\studentdata.csv",sep=',')
# print(df)

# Step 2: EDA & Summary Statistics

# print(df.describe())
# print(df.info())
# print(df.isnull().sum())
# print(df.select_dtypes(include=['int64', 'float64']).corr())

# Step 3: Data Cleaning

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
# print(df.columns)
l1=df["age"].quantile(0.25)
l3=df["age"].quantile(0.75)
IQR=l3-l1
lower_bound=l1-1.5*IQR
upper_bound=l3+1.5*IQR
outliers=df[(df["age"]<lower_bound) | (df["age"]>upper_bound)]
cleaned_df=df[(df["age"]>=lower_bound) & (df["age"]<=upper_bound)]
# print(df["age"].unique())
# print(outliers)
# print(cleaned_df)

# Step 4: Preprocessing
# print(df.iloc[:, 14:])
# print("schoolsup famsup paid activities nursery higher internet romantic")
df["schoolsup"]=df["schoolsup"].map(lambda x:1 if x=="yes" else 0)
df["famsup"]=df["famsup"].map(lambda x:1 if x=="yes" else 0)
df["paid"]=df["paid"].map(lambda x:1 if x=="yes" else 0)
df["activities"]=df["activities"].map(lambda x:1 if x=="yes" else 0)
df["nursery"]=df["nursery"].map(lambda x:1 if x=="yes" else 0)
df["higher"]=df["higher"].map(lambda x:1 if x=="yes" else 0)
df["internet"]=df["internet"].map(lambda x:1 if x=="yes" else 0)
df["romantic"]=df["romantic"].map(lambda x:1 if x=="yes" else 0)
# print(df.iloc[:, 14:])
# print(df.iloc[:, 7:14])
df=pd.get_dummies(df,columns=["Mjob","Fjob","reason","guardian"],dtype=int)
# print(df.head())
# print(round(df["age"].std(),2))
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
df[["age","Medu","Fedu","traveltime","studytime","failures","famrel","freetime","goout","Dalc","Walc","health","absences"]]=scaler.fit_transform(df[["age","Medu","Fedu","traveltime","studytime","failures","famrel","freetime","goout","Dalc","Walc","health","absences"]])
# print(df)

# Step 5: Feature Selection
# print(df.select_dtypes(include=['int64', 'float64']).corr()["G3"])
from sklearn.feature_selection import SelectKBest, f_regression
x=df.select_dtypes(include=['int64', 'float64']).drop("G3",axis=1)
y=df["G3"]
selector=SelectKBest(score_func=f_regression,k=10)
selector.fit_transform(x,y)
selected_features=x.columns[selector.get_support()]
# print(selected_features)
df_selected=df[selected_features.tolist()+["G3"]]
# print(df_selected)

# Step 6: Train-Test Split
df_selected.loc[:,"pass"]=df_selected["G3"].map(lambda x: 1 if x>10 else 0)
# print(df["pass"])
y=df_selected["pass"]
x=df_selected.drop(columns=["pass","G3"],axis=1)
from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

model=LogisticRegression()
model.fit(x_train,y_train)
pred=model.predict(x_test)
print(accuracy_score(y_test,pred))
from sklearn.metrics import confusion_matrix, classification_report

print(confusion_matrix(y_test,pred))
print(classification_report(y_test,pred))

# Step 7a: Regression Models — train all 4
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor


# Step 7b: Classification Models — train all 4
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Step 8: Prediction
model1=LinearRegression()
model2=Ridge()
model3=SVR()
model4=RandomForestClassifier()
model5=LogisticRegression()
model6=KNeighborsClassifier()
model7=DecisionTreeClassifier()
model8=RandomForestClassifier()

model1.fit(x_train,y_train)
model2.fit(x_train,y_train)
model3.fit(x_train,y_train)
model4.fit(x_train,y_train)
model5.fit(x_train,y_train)
model6.fit(x_train,y_train)
model7.fit(x_train,y_train)
model8.fit(x_train,y_train)


# Step 8: Prediction
pred1=model1.predict(x_test)
pred2=model2.predict(x_test)
pred3=model3.predict(x_test)
pred4=model4.predict(x_test)
pred5=model5.predict(x_test)
pred6=model6.predict(x_test)
pred7=model7.predict(x_test)
pred8=model8.predict(x_test)


# # Step 9: Regression Evaluation
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# # Report MAE, RMSE, R² for each regression model
# print(mean_absolute_error(y_test,pred2)," ",mean_squared_error(y_test,pred3)," ",r2_score(y_test,pred1))


# # Step 10: Classification Evaluation
# from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
# print(accuracy_score(y_test,pred8)," ",f1_score(y_test,pred8)," ",roc_auc_score(y_test,pred8)," ",classification_report(y_test,pred8))

# # Step 11: Visualizations
# # Regression  → scatter(actual vs predicted), residual plot

# import matplotlib.pyplot as plt
# import seaborn as sn
# import numpy as np
# # plt.scatter(y_test, pred3)
# # plt.show()
# # sn.residplot(x=y_test,y=pred1,lowess=True, color="g")
# # plt.show()

# # Classification → confusion matrix heatmap, ROC curve
# from sklearn.metrics import roc_curve
# # c=confusion_matrix(y_test,pred7)
# # print(c)
# # sn.heatmap(c, xticklabels="auto", yticklabels="G2")
# # fpr, tpr, thresholds = roc_curve(y_test, pred7, pos_label=2)
# # plt.plot(fpr,tpr,thresholds)
# # plt.xlabel("False Positive Rate")
# # plt.ylabel("True Positive Rate")
# # plt.title("ROC Curve")
# # plt.legend()
# # plt.show()

# # Step 12: Model Comparison
# # Bar chart — R² for all regression models

# # r2_scores = [
# #     r2_score(y_test, pred1),
# #     r2_score(y_test, pred2),
# #     r2_score(y_test, pred3)
# # ]
# # models = [
# #     "Linear Regression",
# #     "Ridge",
# #     "SVR"
# # ]
# # print(r2_scores)
# # plt.bar(models,r2_scores)
# # plt.show()

# # Bar chart — F1 / AUC for all classification models
# from sklearn.metrics import f1_score
# f1_scores=[f1_score(y_test,pred4),f1_score(y_test,pred6),f1_score(y_test,pred7),f1_score(y_test,pred8)]
# models=[
#     "RandomForestClassifier","KNeighborsClassifier",
#     "DecisionTreeClassifier","RandomForestClassifier"
# ]
# plt.bar(models,f1_scores)
# plt.show()

# Step 13: Model Tuning
from sklearn.model_selection import GridSearchCV
# Tune best regression model (e.g. RandomForest: n_estimators, max_depth)
# Tune best classification model

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

model_params = {

    'svm': {
        'model': SVC(gamma='auto'),
        'params': {
            'C': [1, 10, 20],
            'kernel': ['rbf', 'linear']
        }
    },

    'random_forest': {
        'model': RandomForestClassifier(),
        'params': {
            'n_estimators': [1, 5, 10]
        }
    },

    'logistic_regression': {
    'model': LogisticRegression(
        solver='liblinear',
        max_iter=1000
    ),
    'params': {
        'C': [1,5,10]
    }
}
}
scores = []

for model_name, mp in model_params.items():

    clf = GridSearchCV(
        mp['model'],
        mp['params'],
        cv=5,
        return_train_score=False
    )

    clf.fit(x_train, y_train)

    scores.append({
        'model': model_name,
        'best_score': clf.best_score_,
        'best_params': clf.best_params_
    })
df_results = pd.DataFrame(scores)
print(df_results)

# Step 14: Save & Load
import joblib
joblib.dump(clf.best_estimator_, "student_model.pkl")
loaded_model = joblib.load("student_model.pkl")
# Verify: loaded_model.predict(X_test[:5])
pred = loaded_model.predict(x_test[:5])
print(pred)