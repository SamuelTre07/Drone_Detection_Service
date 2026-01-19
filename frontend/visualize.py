from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os

# def visualizer(img_path, pred_boxes, save_path=None, show_conf_score=False):
#     img = Image.open(img_path).convert("RGB")
#     draw = ImageDraw.Draw(img)
    
#     cx, cy, w, h, conf = pred_boxes.T
#     x1 = cx - w / 2
#     y1 = cy - h / 2
#     x2 = cx + w / 2
#     y2 = cy + h / 2

#     try:
#         font = ImageFont.truetype("arial.ttf", 16)
#     except:
#         font = ImageFont.load_default()

#     for i in range(len(pred_boxes)):
#         draw.rectangle([x1[i], y1[i], x2[i], y2[i]], outline="red", width=2)
#         if show_conf_score:
#             draw.text((x1[i], y1[i] - 12), f"{conf[i]:.2f}", fill="black", font=font)

#     if save_path is None:
#         base, ext = os.path.splitext(img_path)
#         save_path = f"{base}_annotated{ext}"
#         img.save(save_path)

#     else:
#         img.save(save_path)

#     return print(f"Image saved successfully at {save_path}!")

def draw_boxes(img, pred_boxes, show_conf_score=False):
    if img.mode != "RGB":
        img = img.convert("RGB")

    draw = ImageDraw.Draw(img)
    
    if len(pred_boxes) == 0:
        return img

    else:
        cx, cy, w, h, conf = pred_boxes.T
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2

        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except:
            font = ImageFont.load_default()

        for i in range(len(pred_boxes)):
            draw.rectangle([x1[i], y1[i], x2[i], y2[i]], outline="red", width=2)
            if show_conf_score:
                draw.text((x1[i], y1[i] - 12), f"{conf[i]:.2f}", fill="black", font=font)

        return img