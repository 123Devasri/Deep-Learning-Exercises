import numpy as np
import pandas as pd

data = pd.read_csv("sample.csv")

values = data.iloc[:, 1].values
values = values.astype(np.float32)

window_size = 12

X = []

for i in range(len(values) - window_size):
    X.append(values[i:i + window_size])

tensor = np.array(X, dtype=np.float32)

tensor = tensor.reshape(tensor.shape[0], window_size, 1)

print("TIME SERIES TENSOR")
print("Shape:", tensor.shape)
print("Data Type:", tensor.dtype)
print("Memory Size:", tensor.nbytes, "bytes")

print("\nSample Data:")
print(tensor[0])