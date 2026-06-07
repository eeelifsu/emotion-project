from cvzone.FaceMeshModule import FaceMeshDetector
import cv2
import numpy as np
import csv

videopath = 'happy.mp4'

# Try camera index 0 first, then 1
cap = None
for index in [0, 1]:
    temp_cap = cv2.VideoCapture(index)
    if temp_cap.isOpened():
        cap = temp_cap
        print(f"Webcam successfully opened at index {index}")
        break

if cap is None or not cap.isOpened():
    print("Error: Could not open webcam at index 0 or 1.")
    exit(1)

FMD = FaceMeshDetector()
class_name = 'sad'

# Columns = ['Class']
# for val in range(1,468+1):
#     Columns += ['x{}'.format(val),'y{}'.format(val)]

# print(Columns)


# with open('data.csv','w',newline='') as f:
#     csv_writer = csv.writer(f,delimiter = ',')
#     csv_writer.writerow(Columns)


while cap.isOpened():
    rt,frame = cap.read()
    frame = cv2.resize(frame,(720,480))
    img , faces = FMD.findFaceMesh(frame)

    if faces:
        face = faces[0]
        face_data = list(np.array(face).flatten())
        face_data.insert(0,class_name)

        # print(face_data)
        # print(len(face_data))
        # print(face_data)

        with open('data.csv','a',newline='') as f:
            csv_writer = csv.writer(f,delimiter = ',')
            csv_writer.writerow(face_data)

    cv2.imshow('frame',frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()