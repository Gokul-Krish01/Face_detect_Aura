from fastapi import FastAPI , File , UploadFile 
from fastapi.responses import FileResponse
import os 
import mediapipe as mp
import cv2
import numpy as np



base_option=mp.tasks.BaseOptions
face_detect=mp.tasks.vision.FaceDetector
face_detect_option=mp.tasks.vision.FaceDetectorOptions
run_mode=mp.tasks.vision.RunningMode

model_needs=face_detect_option(base_options=base_option(model_asset_path='blaze_face_full_range.tflite'),
                               running_mode=run_mode.IMAGE ,
                               min_detection_confidence=0.4)
detector=face_detect.create_from_options(model_needs)



app=FastAPI()
@app.post("/compare")
async def compare(img1:UploadFile=File(...)):
    content=await img1.read() 
    nparr=np.frombuffer(content,np.uint8)
    img=cv2.imdecode(nparr,cv2.IMREAD_COLOR)
    rgb_img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    mp_img=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb_img)
    result = detector.detect(mp_img)

    if result.detections:
    # print(result.detections)
    #  print("Faces detected:", len(result.detections))
    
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
      output='output.jpg'
      cv2.imwrite(output,img)

    else:
     print("No faces")
     

    return{
      "status":"success",
      "count":len(result.detections),
      # "Image":FileResponse('output.jpg')
    }

@app.get("/result")
def result():
  return FileResponse('output.jpg')