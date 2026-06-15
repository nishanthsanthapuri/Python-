nums = [2, 5, 8, 11, 14, 17]
even = list(filter(lambda x:x%2==0,nums))
print(even)
s=list(map(lambda x:x**2,nums))
print(s)
import functools
from functools import reduce
s1=reduce(lambda x,y:x+y,nums)
print(s1)
def is_prime(n):
    if n<=1:
        return False
    for i in range(2,n//2+1):
        if(n%i==0):
            return False
    return True
print(is_prime(11))