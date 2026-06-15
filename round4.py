import pandas as pd

df = pd.DataFrame({
    "name":["A","B","C","D","E"],
    "age":[22,25,30,35,40],
    "salary":[25000,30000,50000,60000,80000],
    "city":["Hyd","Hyd","Bang","Chennai","Bang"]
})
print(df[:3])
print(df[["name","salary"]])
print(df[df["salary"]>40000])
df["tax"]=df["salary"]*0.1
print(df)
print(df.groupby("city").agg({"salary":"mean"}))
print(df.sort_values(by="salary",ascending=False))
print(df[df["salary"]==df["salary"].max()])
df.loc[df["salary"].idxmax()]