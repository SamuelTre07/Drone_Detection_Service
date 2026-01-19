import os
from PIL import Image
import numpy as np

def load_image(file_path=None, img=None):
    """Load an image from a file path and convert to RGB."""

    if img is not None:
        if not isinstance(img, Image.Image):
            raise ValueError(f"{img} is not a valid image")
        
        try:
            img = img.convert("RGB")
            return img
        
        except Exception as e:
            raise ValueError(f"Could not open image")

    elif file_path is not None:
        if not os.path.isfile(file_path):
            raise ValueError(f"{file_path} is not a valid file")

        try:
            img = Image.open(file_path)
            img = img.convert("RGB")  # Ensure 3 channels
            return img
        
        except Exception as e:
            raise ValueError(f"Could not open image {file_path}: {e}")


def resize_and_letterbox(img, target_size=640):
    """Resize image with letterboxing to keep aspect ratio."""

    # get original size
    w, h = img.size
    scale = target_size / max(w, h)
    new_w, new_h = int(w*scale), int(h*scale)
    img_resized = img.resize((new_w, new_h))

     # Create new square image with padding
    new_img = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    new_img.paste(img_resized, ((target_size - new_w)//2, (target_size - new_h)//2))
    return new_img, scale, (new_w, new_h)  # return scale info for post inference processing

def to_numpy(img):
    """Convert PIL Image to NumPy array and reorder channels."""
    arr = np.array(img).astype(np.float32)
    # HWC  -> CHW
    arr = arr.transpose(2, 0, 1)
    return arr

def normalize(img_array):
    """Normalize pixel values to [0,1]."""
    return img_array / 255.0

def add_batch_dimension(img_array):
    """Add batch dimension: (C,H,W) -> (1,C,H,W)."""
    return np.expand_dims(img_array, axis=0)

def preprocess(filepath=None, img=None, target_size=640):
    img = load_image(file_path=filepath, img=img)
    img, scale, new_shape = resize_and_letterbox(img=img, target_size=target_size)
    img_array = to_numpy(img=img)
    img_array_norm = normalize(img_array=img_array)
    img_array_norm_batch = add_batch_dimension(img_array_norm)
    return img_array_norm_batch, scale, new_shape