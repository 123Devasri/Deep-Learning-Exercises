import numpy as np
import cv2
import matplotlib.pyplot as plt

video = cv2.VideoCapture("samp.mp4")

frames = []
count = 0

while True:

    ret, frame = video.read()

    if not ret:
        break

    if count % 10 == 0:

        frame = cv2.resize(frame, (64, 64))

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frames.append(frame)

    count += 1

video.release()

frames = np.array(frames, dtype=np.uint8)

# Group frames into sequences of 5

sequence_length = 5

samples = []

for i in range(0, len(frames) - sequence_length + 1, sequence_length):

    samples.append(frames[i:i + sequence_length])

tensor = np.array(samples, dtype=np.uint8)

print("VIDEO TENSOR")
print("Shape:", tensor.shape)
print("Data Type:", tensor.dtype)
print("Memory Size:", tensor.nbytes, "bytes")

# Display sample frames

if len(tensor) > 0:

    plt.figure(figsize=(12, 3))

    for i in range(5):

        plt.subplot(1, 5, i + 1)
        plt.imshow(tensor[0, i])
        plt.axis("off")

    plt.show()