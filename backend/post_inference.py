import numpy as np

def reshape(output):
    # converts the 4D tensor into a 2D tensor with each row a predicted box
    boxes = output[0][0].T
    if boxes.ndim != 2 or boxes.shape[1] < 5:
        return np.empty((0, 5), dtype=np.float32)
    return boxes

def batch_iou(box, boxes):
    """
    box: (4,) -> [cx, cy, w, h]
    boxes: (N, 4)
    returns: (N,)
    """

    cx, cy, w, h = box
    cx2, cy2, w2, h2 = boxes.T # vectorized boxes

    # Convert to corner format
    box_x1 = cx - w / 2
    box_y1 = cy - h / 2
    box_x2 = cx + w / 2
    box_y2 = cy + h / 2

    boxes_x1 = cx2 - w2 / 2
    boxes_y1 = cy2 - h2 / 2
    boxes_x2 = cx2 + w2 / 2
    boxes_y2 = cy2 + h2 / 2

    # Intersection
    xi1 = np.maximum(box_x1, boxes_x1)
    yi1 = np.maximum(box_y1, boxes_y1)
    xi2 = np.minimum(box_x2, boxes_x2)
    yi2 = np.minimum(box_y2, boxes_y2)

    inter_w = np.maximum(0, xi2 - xi1)
    inter_h = np.maximum(0, yi2 - yi1)
    inter_area = inter_w * inter_h

    # Areas
    box_area = w * h
    boxes_area = w2 * h2

    union = box_area + boxes_area - inter_area

    return inter_area / union


def nms(boxes, confidence_threshold, iou_threshold):
    if boxes is None or boxes.ndim != 2 or boxes.shape[0] == 0:
        return np.empty((0, 5), dtype=np.float32)
     
    else:   
        # to sort the boxes by confidence score thresholding
        sorted_boxes = boxes[boxes[:, 4] >= confidence_threshold]
        # sort by descending confidence
        sorted_boxes_idx = np.argsort(sorted_boxes[:, 4])[::-1]
        sorted_boxes = sorted_boxes[sorted_boxes_idx]

        # kept boxes
        new_best_boxes = []

        while len(sorted_boxes) > 0:
            best = sorted_boxes[0]
            new_best_boxes.append(best)

            if len(sorted_boxes) == 1:
                break
            
            rest = sorted_boxes[1:]
            # vectorised 
            ious = batch_iou(best[:4], rest[:, :4])
            sorted_boxes = rest[ious < iou_threshold]

        return np.array(new_best_boxes)

def resize_pred_box(boxes, scale, new_shape, target_size=640):
    """
    boxes: (N,5) array [cx, cy, w, h, conf] in letterboxed 640x640 space
    scale: scale factor used to resize original image
    new_shape: (new_w, new_h) of the resized image before padding
    """
    if boxes is None or boxes.size == 0:
        return np.empty((0, 5), dtype=np.float32)
    
    else:
        # for original img
        new_w, new_h = new_shape
        pad_x = (target_size - new_w) / 2
        pad_y = (target_size - new_h) / 2

        boxes_orig = boxes.copy()
        # undo padding first, then divide by scale
        boxes_orig[:, 0] = (boxes[:, 0] - pad_x) / scale  # cx
        boxes_orig[:, 1] = (boxes[:, 1] - pad_y) / scale  # cy
        boxes_orig[:, 2] = boxes[:, 2] / scale           # w
        boxes_orig[:, 3] = boxes[:, 3] / scale           # h

        return boxes_orig

def prediction(output, scale, new_shape, confidence_threshold, iou_threshold):
    boxes = reshape(output)
    boxes = nms(boxes, confidence_threshold=confidence_threshold, iou_threshold=iou_threshold)
    boxes = resize_pred_box(boxes, scale=scale, new_shape=new_shape)
    return boxes