import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=2)

offset = 20
imgSize = 300
folder="Data/Z"
counter = 0

while True:
    success, img = cap.read()
    if not success:
        break

    # Find hands in the frame
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]  # Take the first hand
        x, y, w, h = hand['bbox']  # Bounding box for the hand

        # Create a white background image
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255

        # Crop the hand region with some margin
        y1, y2 = max(0, y - offset), min(img.shape[0], y + h + offset)
        x1, x2 = max(0, x - offset), min(img.shape[1], x + w + offset)
        imgCrop = img[y1:y2, x1:x2]

        # Resize and center the cropped image onto the white canvas
        imgCropShape = imgCrop.shape
        aspectRatio = h / w  # Calculate aspect ratio of the cropped hand

        if aspectRatio > 1:  # If hand is taller than wide
            k = imgSize / h
            wCal = int(w * k)
            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            wGap = (imgSize - wCal) // 2
            imgWhite[:, wGap:wGap + wCal] = imgResize
        else:  # If hand is wider than tall
            k = imgSize / w
            hCal = int(h * k)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            hGap = (imgSize - hCal) // 2
            imgWhite[hGap:hGap + hCal, :] = imgResize

        # Show the cropped hand and resized canvas
        cv2.imshow("ImageCrop", imgCrop)
        cv2.imshow("ImgWhite", imgWhite)

    # Show the original webcam feed
    cv2.imshow("Image", img)
    key=cv2.waitKey(1)
    if key == ord("s"):
        counter += 1
        cv2.imwrite(f'{folder}/Image_{time.time()}.jpg',imgWhite)
        print(counter)


