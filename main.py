import cv2
import numpy as np
import copy

def findPixel(row):
    """
    Finds the leftmost and rightmost white pixels (value 255) in a 1D array (row).

    @param row A 1D NumPy array representing a row of a grayscale image.

    @return A tuple (left, right) where:
        - left is the index of the first white pixel, or -1 if none found.
        - right is the index of the last white pixel, or -1 if none found.
    """
    left = -1
    right = 0
    for i in range(row.size):
        if row[i] == 255:
            right = i
            if left == -1:
                left = i

    return left, right

def findAveragedMiddle(frame, N):
    """
    @brief Computes the average horizontal middle of white pixels over the bottom N rows of an image.

    @param frame A 2D NumPy array representing a grayscale image.
    @param N The number of bottom rows to consider for averaging.

    @return The average horizontal middle (float) of white pixels over the bottom N rows.
    """
    truncated = frame[-N:, :]
    leftSum = 0
    rightSum = 0
    for i in range(N):
        left, right = findPixel(truncated[i, :])
        leftSum += left
        rightSum += right
    return (leftSum/N + rightSum/N)/2    

if __name__ == '__main__':

    video_path = 'raw_video_feed.mp4'
    cap = cv2.VideoCapture(video_path)

    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame) # H x W x BGR

    cap.release()
    
    filtered = []

    for frame in frames:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([80, 110, 0]), np.array([[120, 200, 255]])) # brute forced color pick
        filtered.append(cv2.bitwise_and(frame, frame, mask=mask)) 
    
    line = []

    for frame in filtered:
        edge = cv2.Canny(frame, 100, 200)
        line.append(edge)

    radius = 20
    color = (0, 0, 255)
    line_thickness = -1

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter('output.mp4', fourcc, 30, (frames[0].shape[1], frames[0].shape[0]))
    
    output = copy.deepcopy(frames)

    for x in range(len(output)):
        center_pt = (round(findAveragedMiddle(line[x], 10)), 240)
        cv2.circle(output[x], center_pt, radius, color, line_thickness)
        out.write(output[x])

    out.release()
