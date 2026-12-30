import numpy as np
import cv2
import glob
import matplotlib.pyplot as plt

image_files = glob.glob("images/*")

images = []

for file in image_files[:10]:

    img = cv2.imread(file)

    img = cv2.resize(img, (64, 64))

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    images.append(img)

tensor = np.array(images, dtype=np.uint8)

print("IMAGE TENSOR")
print("Shape:", tensor.shape)
print("Data Type:", tensor.dtype)
print("Memory Size:", tensor.nbytes, "bytes")

# Display sample images

plt.figure(figsize=(10, 4))

for i in range(len(tensor)):

    plt.subplot(2, 5, i + 1)
    plt.imshow(tensor[i])
    plt.axis("off")

plt.show()