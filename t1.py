import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler

iris = load_iris()

X = iris.data

scaler = MinMaxScaler()
X = scaler.fit_transform(X)

tensor = np.array(X, dtype=np.float32)

print("IRIS TENSOR")
print("Shape:", tensor.shape)
print("Data Type:", tensor.dtype)
print("Memory Size:", tensor.nbytes, "bytes")

print("\nSample Data:")
print(tensor[:5])
