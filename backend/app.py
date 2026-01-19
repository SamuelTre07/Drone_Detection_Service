from typing import List
from fastapi import FastAPI, File, UploadFile
from PIL import Image

from predict import detect
from post_inference import prediction
from config import CONF_THRESHOLD, IOU_THRESHOLD

import numpy as np
import uvicorn
from pydantic import BaseModel

# data validation
class PathInput(BaseModel):
    path: str

class BoxesOutput(BaseModel):
    pred_boxes: List[List[float]]

app = FastAPI(title="Drone Detection API")

@app.post("/detect/fromfile", response_model=BoxesOutput)
def predict_file(img: UploadFile = File(...)):
    # load image
    pil_img = Image.open(img.file)

    # preprocessing and inference
    output, scale, new_shape = detect(img=pil_img)
    pred_boxes = prediction(output=output, scale=scale, new_shape=new_shape, confidence_threshold=CONF_THRESHOLD, iou_threshold=IOU_THRESHOLD)

    # convert the predicted boxes, a numpy array to list for JSON serialization
    pred_boxes_list = pred_boxes.tolist() if pred_boxes is not None else []

    return BoxesOutput(pred_boxes=pred_boxes_list)

@app.post("/detect/frompath", response_model=BoxesOutput)
def predict_path(input: PathInput):
    # preprocessing and inference
    output, scale, new_shape = detect(filepath=input.path)
    pred_boxes = prediction(output=output, scale=scale, new_shape=new_shape, confidence_threshold=CONF_THRESHOLD, iou_threshold=IOU_THRESHOLD)

    # convert the predicted boxes, a numpy array to list for JSON serialization
    pred_boxes_list = pred_boxes.tolist() if pred_boxes is not None else []

    return BoxesOutput(pred_boxes=pred_boxes_list)

if __name__ == "__main__":
    uvicorn.run(app, host='0.0.0.0', port=9012)