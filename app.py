from fastapi import FastAPI, File, UploadFile
import mediapipe as mp
import cv2,os,time
import numpy as np
import onnxruntime as ort

app =FastAPI()

session=ort.InferenceSession("glintr100.onnx")
input_name=session.get_inputs()[0].name

base_option=mp.tasks.BaseOptions
face_detect=mp.tasks.vision.FaceDetector
face_detect_option=mp.tasks.vision.FaceDetectorOptions
run_mode=mp.tasks.vision.RunningMode

model_need=face_detect_option(base_options=base_option(model_asset_path='blaze_face_full_range.tflite'),
                               running_mode=run_mode.IMAGE ,
                               min_detection_confidence=0.4)
detector=face_detect.create_from_options(model_need)

def cosine(emb1,emb2):
    dot=np.dot(emb1,emb2)
    mag=np.linalg.norm(emb1) * np.linalg.norm(emb2)
    score = dot/mag
    return float(score)

def emb_get(img):

     img_resize=cv2.resize(img,(112,112))

     img_rgb=cv2.cvtColor(img_resize,cv2.COLOR_BGR2RGB)
     img_array=img_rgb.astype(np.float32)
     img_norm=(img_array/255.0 - 0.5) / 0.5
     img_arrange_CHW=np.transpose(img_norm,(2,0,1))
     img_batch=np.expand_dims(img_arrange_CHW,axis=0)
     embedding=session.run( None,
        {input_name:img_batch})[0]
     return embedding[0]
def crop(content):
     nparr=np.frombuffer(content,np.uint8)
     img= cv2.imdecode(nparr,cv2.IMREAD_COLOR)
     rgb_img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
     mp_image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb_img)
     result=detector.detect(mp_image)
     if not result.detections:
        return None
     detection = result.detections[0]
     bbox=detection.bounding_box
     x=bbox.origin_x
     y=bbox.origin_y
     w=bbox.width
     h=bbox.height
     pad=20
     face=img[y:y+h,x:x+w]
     return face

@app.post("/count")
async def count(img1:UploadFile=File(...)):
    start=time.time()
    
    content= await img1.read()
    nparr=np.frombuffer(content,np.uint8)
    img= cv2.imdecode(nparr,cv2.IMREAD_COLOR)
    rgb_img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    mp_image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb_img)
    result=detector.detect(mp_image)

    if result.detections:
        count=len(result.detections)
    else:
        count=0
    end=time.time()
    return {
        "status":"success",
        "count":count,
        "time":end-start
    }

@app.post("/verify")
async def verify(img1:UploadFile=File(...),img2:UploadFile=File(...)):
    st=time.time()
    content1= await img1.read()
    content2=await img2.read()
    face1=crop(content1)
    face2=crop(content2)      

    if face1 is None or face2 is None:
        return{
            "status":"failed",
            "ouput":"NO face"
        }

    emb1=emb_get(face1)
    emb2=emb_get(face2)

    sim=cosine(emb1,emb2)
 
    if sim > 0.4:
     verification="Matched"
    else:
     verification="Not Matched"
    end=time.time()
    return{
       "status":"success",
       "match":verification,
       "similarity":sim*100,
       "time":end-st
    }