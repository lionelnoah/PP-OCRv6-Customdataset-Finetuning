import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
import openvino as ov
from ppocr.postprocess.db_postprocess import DBPostProcess

# Load dict
chars = []
with open("configs/rec/keyboard_dict.txt", "r", encoding="utf-8") as f:
    for l in f:
        c = l.strip("\r\n")
        if c:
            chars.append(c)
chars.append(" ")

core = ov.Core()
det_compiled = core.compile_model(core.read_model("output/inference/det/det_openvino.xml"), "CPU")
rec_compiled = core.compile_model(core.read_model("output/inference/rec/rec_openvino.xml"), "CPU")
rec_input_layer = rec_compiled.input(0)
rec_output_layer = rec_compiled.output(0)

im = cv2.imread("exampledata/1.png")
h, w = im.shape[:2]

# Det preprocessing
target_h, target_w = 640, 640
resized = cv2.resize(im, (target_w, target_h)).astype(np.float32) / 255.0
resized -= np.array([0.485, 0.456, 0.406])
resized /= np.array([0.229, 0.224, 0.225])
det_inp = np.expand_dims(np.transpose(resized, (2, 0, 1)), 0)

det_out = det_compiled([det_inp])[det_compiled.output(0)]
post = DBPostProcess(thresh=0.3, box_thresh=0.5, unclip_ratio=1.4)
boxes = post({"maps": det_out}, shape_list=[(h, w, target_h / h, target_w / w)])[0]["points"]

print(f"Detected {len(boxes)} boxes. Running recognition...")

def get_rotate_crop_image(img, points):
    points = np.array(points, dtype=np.float32)
    img_crop_width = int(
        max(
            np.linalg.norm(points[0] - points[1]),
            np.linalg.norm(points[2] - points[3]),
        )
    )
    img_crop_height = int(
        max(
            np.linalg.norm(points[0] - points[3]),
            np.linalg.norm(points[1] - points[2]),
        )
    )
    pts_std = np.float32(
        [
            [0, 0],
            [img_crop_width, 0],
            [img_crop_width, img_crop_height],
            [0, img_crop_height],
        ]
    )
    M = cv2.getPerspectiveTransform(points, pts_std)
    dst_img = cv2.warpPerspective(
        img,
        M,
        (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_REPLICATE,
        flags=cv2.INTER_CUBIC,
    )
    dst_img_height, dst_img_width = dst_img.shape[0:2]
    if dst_img_height * 1.0 / dst_img_width >= 1.5:
        dst_img = np.rot90(dst_img)
    return dst_img

def preprocess_rec(img_crop, target_shape=(3, 48, 160)):
    c, th, tw = target_shape
    cr_h, cr_w = img_crop.shape[:2]
    ratio = cr_w / float(cr_h)
    resized_w = int(th * ratio)
    if resized_w > tw:
        resized_w = tw
    resized_img = cv2.resize(img_crop, (resized_w, th))
    resized_img = resized_img.astype(np.float32) / 255.0
    resized_img -= 0.5
    resized_img /= 0.5
    padded_img = np.zeros((th, tw, c), dtype=np.float32)
    padded_img[:, :resized_w, :] = resized_img
    transposed = np.transpose(padded_img, (2, 0, 1))
    return np.expand_dims(transposed, axis=0)

def decode_ctc(preds):
    preds_idx = preds.argmax(axis=2)
    preds_prob = preds.max(axis=2)
    text = ""
    conf_list = []
    last_idx = -1
    for t in range(len(preds_idx[0])):
        idx = preds_idx[0][t]
        prob = preds_prob[0][t]
        if idx > 0 and idx != last_idx and (idx - 1) < len(chars):
            text += chars[idx - 1]
            conf_list.append(prob)
        last_idx = idx
    conf = float(np.mean(conf_list)) if conf_list else 0.0
    return text, conf

for i, box in enumerate(boxes[:15]):
    crop = get_rotate_crop_image(im, box)
    if crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
        continue
    blob = preprocess_rec(crop)
    res = rec_compiled([blob])[rec_output_layer]
    txt, conf = decode_ctc(res)
    pts = np.array(box, dtype=np.int32)
    cx = int((pts[:, 0].min() + pts[:, 0].max()) / 2)
    cy = int((pts[:, 1].min() + pts[:, 1].max()) / 2)
    print(f"Box {i:2d} at ({cx:4d}, {cy:4d}): text='{txt}' (conf={conf:.2f})")
