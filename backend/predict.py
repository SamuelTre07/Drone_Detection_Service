import onnxruntime as ort
import os

from config import MODEL_HASH

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, f"{MODEL_HASH}.onnx")

from preprocessing import preprocess

session = ort.InferenceSession(MODEL_PATH)

def detect(*, filepath=None, img=None):
    if (filepath is None) == (img is None):
        raise ValueError("Provide exactly one of filepath or img")

    if filepath is not None:
        preprocessed_img, scale, new_shape = preprocess(filepath=filepath)
    else:
        preprocessed_img, scale, new_shape = preprocess(img=img)
        
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: preprocessed_img})
    return outputs, scale, new_shape