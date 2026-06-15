import pandas as pd

df = pd.DataFrame({
    "name":["A","B","C","D","E","F"],
    "department":["IT","HR","IT","HR","IT","HR"],
    "salary":[25000,30000,50000,60000,80000,45000],
    "experience":[1,2,3,4,5,6]
})
print(df.groupby("department")["salary"].mean().reset_index())
print(df.groupby("department")["salary"].max().reset_index())
print(df.groupby("department")["experience"].sum().reset_index())
df["salary_per_year"]=df["salary"]/df["experience"]
print(df.sort_values(by="salary_per_year",ascending=False))
print(df.loc[df.groupby("department")["salary"].idxmax()])
