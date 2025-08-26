import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math
import time


cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)
classifier= Classifier("Model/keras_model.h5","Model/labels.txt")

offset = 20
imgSize = 300
folder="Data/Z"
counter = 0

labels = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M","N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]

while True:
    success, img = cap.read()
    imgOutput = img.copy()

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
            prediction,index = classifier.getPrediction(imgWhite,draw=False)
            print(prediction,index)
            
        else:  # If hand is wider than tall
            k = imgSize / w
            hCal = int(h * k)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            hGap = (imgSize - hCal) // 2
            imgWhite[hGap:hGap + hCal, :] = imgResize
            prediction,index = classifier.getPrediction(imgWhite,draw=False)

        cv2.putText(imgOutput,labels[index],(x,y-20),cv2.FONT_HERSHEY_COMPLEX,2,(255,0,255),2)
        cv2.rectangle(imgOutput,(x,y),(x+w,y+h),(255,0,255),4)
        # Show the cropped hand and resized canvas
        cv2.imshow("ImageCrop", imgCrop)
        cv2.imshow("ImgWhite", imgWhite)

    # Show the original webcam feed
    cv2.imshow("Image", imgOutput)
    cv2.waitKey(1)
    

