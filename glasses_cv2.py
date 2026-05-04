import cv2 
import mediapipe as mp
import numpy as np
# print(mediapipe.__file__)
mp_face_mesh=mp.solutions.face_mesh

# used for drawing landmarks
mp_drawing=mp.solutions.drawing_utils

face_mesh=mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
glasses=cv2.imread("a-black-frame-sunglasses-png.webp",cv2.IMREAD_UNCHANGED)
cap=cv2.VideoCapture(0)
while True:
    flag, frame =cap.read()
    if not flag:
        break
    # mediapipe expects rgb
    rgb_frame=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # process frame through Mediapipe model
    results = face_mesh.process(rgb_frame)
    # drawing landmarks
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
           h,w,_=frame.shape
           #left eye 33
           #right eye 263
           left_eye=face_landmarks.landmark[33]
           right_eye=face_landmarks.landmark[263]
           #Convert normalised coordinates-> Pixel coordinates
           x1,y1=int(left_eye.x*w),int(right_eye.y*h)+5
           x2,y2=int(right_eye.x*w),int(left_eye.y*h)+5
           #calculate size of glasses
           glass_width=int(np.hypot(x2-x1,y2-y1))+60
           glass_height=int(glass_width*0.4)

           
           resized_glasses=cv2.resize(glasses,(glass_width,glass_height))

           #centre between eyes
           x_centre=(x1+x2)//2
           y_centre=(y1+y2)//2
            
           #Top left corner of overlay
           x_offset=int(x_centre-glass_width/2)
           y_offset=int(y_centre-glass_height/2)

           #Split channels
           overlay_img=resized_glasses[:,:,:3]
           mask=resized_glasses[:,:,3]

           mask_inv=cv2.bitwise_not(mask)

           #ROI (Region of Interest) on frame
           roi=frame[y_offset:y_offset+glass_height,
                     x_offset:x_offset+glass_width]
           
           bg=cv2.bitwise_and(roi,roi,mask=mask_inv)
           fg=cv2.bitwise_and(overlay_img,overlay_img,mask=mask)
           combined=cv2.add(fg,bg)
           frame[y_offset:y_offset+glass_height,
                     x_offset:x_offset+glass_width]=combined
    cv2.imshow("MediaPipe",frame)
    key=cv2.waitKey(1) & 0xFF
    if key==27:
        break
cap.release()
cv2.destroyAllWindows()
