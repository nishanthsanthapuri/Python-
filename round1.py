def sorting(nums):
    for i in range(len(nums)-1):
        for j in range(len(nums)-i-1):
            swap=False
            if(nums[j]>nums[j+1]):
                nums[j],nums[j+1] = nums[j+1],nums[j]
                swap=True
        if(swap==False):
            break
    return nums
nums = [4, 7, 2, 9, 1, 5]     
nums=sorting(nums)
print("Largest =",nums[-1],"\nSecond Largest = ",nums[-2],"\nSmallest = ",nums[0])