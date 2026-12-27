# ============================================
# NumPy Basics – Detailed & Beautified Program
# ============================================

# Importing NumPy library
import numpy as np

# ------------------------------------------------
# 1. ARRAY CREATION
# ------------------------------------------------
print("\n========== 1. ARRAY CREATION ==========")

# 1D Array
arr1 = np.array([1, 2, 3, 4, 5])
print("1D Array:", arr1)

# 2D Array (Matrix)
arr2 = np.array([[1, 2, 3],
                 [4, 5, 6],
                 [7, 8, 9]])
print("\n2D Array:\n", arr2)

# 3D Array (Tensor)
arr3 = np.array([
    [[1, 2, 3], [4, 5, 6]],
    [[7, 8, 9], [10, 11, 12]]
])
print("\n3D Array:\n", arr3)

# Creating array with minimum dimensions
min_dim_array = np.array([1, 2, 3, 4], ndmin=5)
print("\nArray with minimum 5 dimensions:\n", min_dim_array)

# ------------------------------------------------
# 2. ARRAY ATTRIBUTES
# ------------------------------------------------
print("\n========== 2. ARRAY ATTRIBUTES ==========")

print("Shape of arr2:", arr2.shape)      # Rows × Columns
print("Total elements in arr1:", arr1.size)
print("Number of dimensions of arr3:", arr3.ndim)
print("Data type of arr1:", arr1.dtype)

# ------------------------------------------------
# 3. SPECIAL ARRAYS
# ------------------------------------------------
print("\n========== 3. SPECIAL ARRAYS ==========")

zeros_array = np.zeros((2, 3))   # Array filled with 0s
ones_array = np.ones((3, 3))     # Array filled with 1s
arange_array = np.arange(0, 10, 2)   # Start, Stop, Step
linspace_array = np.linspace(0, 1, 5) # Equal intervals

print("Zeros Array:\n", zeros_array)
print("Ones Array:\n", ones_array)
print("Arange Array:", arange_array)
print("Linspace Array:", linspace_array)

# ------------------------------------------------
# 4. INDEXING & SLICING
# ------------------------------------------------
print("\n========== 4. INDEXING & SLICING ==========")

arr = np.array([10, 20, 30, 40, 50, 60])

print("Element at index 0:", arr[0])
print("Elements from index 1 to 3:", arr[1:4])
print("Every second element:", arr[::2])

# 2D indexing
matrix = np.array([[1, 2, 3],
                   [4, 5, 6]])
print("\n2D Matrix:\n", matrix)
print("Element at row 0, column 1:", matrix[0, 1])

# ------------------------------------------------
# 5. RESHAPING & TRANSPOSE
# ------------------------------------------------
print("\n========== 5. RESHAPING & TRANSPOSE ==========")

reshaped = matrix.reshape(3, 2)
print("Reshaped Matrix (3x2):\n", reshaped)

transposed = reshaped.T
print("Transposed Matrix:\n", transposed)

# ------------------------------------------------
# 6. MATHEMATICAL OPERATIONS
# ------------------------------------------------
print("\n========== 6. MATHEMATICAL OPERATIONS ==========")

nums = np.array([1, 2, 3, 4, 5])

print("Original Array:", nums)
print("Add 2:", nums + 2)
print("Multiply by 3:", nums * 3)
print("Square:", nums ** 2)
print("Square Root:", np.sqrt(nums))

# Statistical operations
print("Sum:", np.sum(nums))
print("Mean:", np.mean(nums))
print("Maximum:", np.max(nums))
print("Minimum:", np.min(nums))
print("Standard Deviation:", np.std(nums))

# ------------------------------------------------
# 7. ARRAY MANIPULATION
# ------------------------------------------------
print("\n========== 7. ARRAY MANIPULATION ==========")

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# Concatenation
concat = np.concatenate((a, b))
print("Concatenated Array:", concat)

# Splitting array
split_array = np.array_split(concat, 3)
print("Split into 3 parts:", split_array)

# Deleting element
deleted = np.delete(concat, 2)
print("After deleting index 2:", deleted)

# ------------------------------------------------
# 8. BROADCASTING
# ------------------------------------------------
print("\n========== 8. BROADCASTING ==========")

# Broadcasting allows operations on arrays of different shapes
x = np.array([1, 2, 3])        # Shape (3,)
y = np.array([[1], [2], [3]])  # Shape (3,1)

result = x + y
print("Array x:\n", x)
print("Array y:\n", y)
print("Broadcasted Result:\n", result)

# ------------------------------------------------
# 9. LOGICAL & BOOLEAN OPERATIONS
# ------------------------------------------------
print("\n========== 9. LOGICAL OPERATIONS ==========")

logical_arr = nums > 2
print("Elements greater than 2:", logical_arr)

print("All elements > 0:", np.all(nums > 0))
print("Any element > 4:", np.any(nums > 4))

# ------------------------------------------------
# 10. COPY vs VIEW
# ------------------------------------------------
print("\n========== 10. COPY vs VIEW ==========")

original = np.array([10, 20, 30, 40])

# View (shares memory)
view_arr = original.view()
view_arr[0] = 99


print("Original after view change:", original)

# Copy (separate memory)
copy_arr = original.copy()
copy_arr[1] = 77

print("Original after copy change:", original)
print("Copied Array:", copy_arr)

# ------------------------------------------------
# END OF PROGRAM
# ------------------------------------------------
print("\n========== PROGRAM COMPLETED SUCCESSFULLY ==========")



#cumulative sum???
a = np.arange(6).reshape(2,3)
print(a)
print("sum along axis 0:\n", np.sum(a, axis=0))
print("sum along axis 1:\n", np.sum(a, axis=1))
print("cumulative sum column-wise:\n", np.cumsum(a, axis=0))
print("cumulative sum row-wise:\n", np.cumsum(a, axis=1))
print("Flattening the array:\n", a.flatten())
print("Transpose of the array:\n", a.transpose())

#Array operators
a = np.array([[1,2,3],[4,5,6]])
b = np.array([[1,2,3],[4,5,6]])

print(a-b) #Subtraction
print(a**2) #raise to power
print(a*b) #element wise multiplication
a = np.arange(6).reshape(2,3)
print(a.ndim) #number of dimensions
b = np.arange(10, 22, 2).reshape(3,2) #create another array
print(b.ndim) #number of dimensions
print(b@a) #matrix multiplication
print(a.dot(b)) #matrix multiplication using dot function
