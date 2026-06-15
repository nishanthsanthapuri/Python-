import numpy as np

arr = np.array([
    [10,20,30],
    [40,50,60],
    [70,80,90]
])
print(arr.shape)
print(arr.ndim)
print(arr.size)
print(arr[1][1],arr[1][2])
# for row in arr:
#     print(row.mean())
# arr1=arr.T
# for row in arr1:
#     print(row.mean())
print(arr.mean(axis=1))
print(arr.mean(axis=0))
print(arr.reshape(1,9))
# arr2=list(map(lambda c:-1 if c>50 else c,arr.flatten()))
arr2=arr.copy()
arr2[arr2>50]=-1
print(arr2)