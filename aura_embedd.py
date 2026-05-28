import onnxruntime as ort
import cv2
import numpy as np
import mediapipe as mp

def cosine(emb1,emb2):
    dot= np.dot(emb1,emb2)
    norm_a=np.linalg.norm(emb1)
    norm_b=np.linalg.norm(emb2)
    score=dot/(norm_a*norm_b)
    return float(score)

session = ort.InferenceSession("glintr100.onnx")
input_name=session.get_inputs()[0].name

def emb_get(img_path):
 img=cv2.imread(img_path)
 img_resize=cv2.resize(img,(112,112))

 img_rgb=cv2.cvtColor(img_resize,cv2.COLOR_BGR2RGB)
 img_array=img_rgb.astype(np.float32)
 img_norm=(img_array/255.0 - 0.5) / 0.5
 img_arrange_CHW=np.transpose(img_norm,(2,0,1))
 img_batch=np.expand_dims(img_arrange_CHW,axis=0)
 embedding=session.run( None,
    {input_name:img_batch})[0]
 return embedding[0]
# print(embedding[0])

emb1=emb_get("faces/faceinc20main.jpg")
emb2=emb_get("faces/faceinc20new.jpg")

sim=cosine(emb1,emb2)
print("similarity -- ",sim)
if sim > 0.4:
    print("match")
else:
    print("not matched")





