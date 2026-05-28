import cv2
import mediapipe as mp
import os

Base_option=mp.tasks.BaseOptions
face_detec=mp.tasks.vision.FaceDetector
face_detect_option=mp.tasks.vision.FaceDetectorOptions
prog_run_mode=mp.tasks.vision.RunningMode


model_para = face_detect_option(
    base_options=Base_option(
        model_asset_path="blaze_face_full_range.tflite"
    ),
    running_mode=prog_run_mode.IMAGE,
    min_detection_confidence=0.4
)

detector = face_detec.create_from_options(model_para)

image = "sample.jpeg"
img=cv2.imread(image)
rgb_img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
mp_img=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb_img)
result = detector.detect(mp_img)
os.makedirs("faces",exist_ok=True)
if result.detections:
    # print(result.detections)
    print("Faces detected:", len(result.detections))

    for i, detection in enumerate(result.detections):
        bbox = detection.bounding_box
        x = bbox.origin_x 
        y = bbox.origin_y
        w = bbox.width
        h = bbox.height

        cv2.rectangle(img,(x, y),(x + w, y + h),(0, 255, 0),2)
        score = round(
            detection.categories[0].score,
            2
        )

else:
    print("No faces")

cv2.imwrite("output.jpg", img)
detector.close()