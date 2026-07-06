import json
import os
import subprocess
import time
import pika
import argparse
import copy
import os.path as osp
import ast
import base64
from datetime import datetime
import numpy as np
from mmengine import dump
import cv2

import torch
from mmengine import Config, load
from mmengine.dataset import Compose, pseudo_collate
from mmengine.runner import load_checkpoint
from mmengine.registry import init_default_scope

from mmyolo.utils import register_all_modules

register_all_modules(init_default_scope=True)
init_default_scope('mmyolo')

import mmyolo.models.data_preprocessors.data_preprocessor
import mmyolo.models.detectors.single_stage_mono3d
import mmyolo.models.dense_heads.rtmdet_det3d_head
import mmyolo.models.backbones.dla
import mmyolo.models.necks.dla_neck
import mmyolo.models.losses.onebin_loss
import mmyolo.models.losses.simple_uncertain_l1Loss

from mmdet3d.registry import MODELS


AMQP_URL = os.getenv("AMQP_URL", "amqp://detector:detector123@rabbitmq:5672/%2F'")
QUEUE_NAME = os.getenv("QUEUE_NAME", "camera-stream")

MODEL_CONFIG = "configs/rtmdet/TableVI_line2.py"
MODEL_CHECKPOINT = "work_dirs/TableVI_line2/epoch_125.pth"
MODEL_DEVICE = os.getenv("MODEL_DEVICE", "cuda:0")
DEFAULT_CAM_TYPE = os.getenv("DEFAULT_CAM_TYPE", "CAM2")
OUTPUT_QUEUE_NAME = os.getenv("OUTPUT_QUEUE_NAME", "camera-detections")

total_infer_time = 0.0
num_infers = 0
warmup_skips = 5

def connect():
    params = pika.URLParameters(AMQP_URL)
    params.heartbeat = 600
    params.blocked_connection_timeout = 300
    for attempt in range(5):
        try:
            return pika.BlockingConnection(params)
        except pika.exceptions.AMQPConnectionError:
            print(f"RabbitMQ not ready, retry {attempt+1}/30")
            time.sleep(2)
    raise RuntimeError("Cannot connect to RabbitMQ")

def ensure_serializable(obj):
    if obj is None:
        return None

    if isinstance(obj, (str, int, float, bool)):
        return obj

    if isinstance(obj, dict):
        return {k: ensure_serializable(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return [ensure_serializable(v) for v in obj]

    if hasattr(obj, 'items') and callable(obj.items):
        try:
            return {k: ensure_serializable(v) for k, v in obj.items()}
        except Exception:
            pass

    if hasattr(obj, 'tensor'):
        return ensure_serializable(obj.tensor)

    if hasattr(obj, 'detach'):
        obj = obj.detach()

    if hasattr(obj, 'cpu'):
        obj = obj.cpu()

    if hasattr(obj, 'numpy'):
        return obj.numpy().tolist()

    return str(obj)

def build_model(cfg, checkpoint, device):
    cfg = copy.deepcopy(cfg)
    cfg.model.train_cfg = None

    model = MODELS.build(cfg.model)
    load_checkpoint(model, checkpoint, map_location="cpu", strict=False)
    model.cfg = cfg
    model.to(device)
    model.eval()
    return model


def build_single_data(cfg, ann_file, image_path, cam_type):
    ann = load(ann_file)

    if not isinstance(ann, dict):
        raise TypeError(f'ann file must load to dict, got {type(ann)}')

    if 'data_list' not in ann:
        raise KeyError('ann file must contain key: data_list')

    if not isinstance(ann['data_list'], list):
        raise TypeError(f"ann['data_list'] must be list, got {type(ann['data_list'])}")

    if len(ann['data_list']) != 1:
        raise ValueError(
            f"ann['data_list'] must contain exactly 1 sample, got {len(ann['data_list'])}"
        )

    data_info = copy.deepcopy(ann['data_list'][0])

    if 'images' not in data_info:
        raise KeyError('single sample must contain images')

    if cam_type not in data_info['images']:
        raise KeyError(
            f"camera {cam_type} not found in images, got {list(data_info['images'].keys())}"
        )

    stem = osp.splitext(osp.basename(image_path))[0]
    cam_info = data_info['images'][cam_type]

    cam_info['img_path'] = image_path

    data_info['img_path'] = image_path
    data_info['img_id'] = stem
    data_info['cam2img'] = cam_info['cam2img']

    if 'height' in cam_info:
        data_info['height'] = cam_info['height']
    if 'width' in cam_info:
        data_info['width'] = cam_info['width']
    if 'lidar2cam' in cam_info:
        data_info['lidar2cam'] = cam_info['lidar2cam']
    if 'lidar2img' in cam_info:
        data_info['lidar2img'] = cam_info['lidar2img']

    if 'sample_idx' not in data_info:
        try:
            data_info['sample_idx'] = int(stem)
        except ValueError:
            data_info['sample_idx'] = stem

    pipeline_cfg = copy.deepcopy(cfg.test_dataloader.dataset.pipeline)
    pipeline = Compose(pipeline_cfg)
    data = pipeline(data_info)

    if 'inputs' not in data or 'data_samples' not in data:
        raise KeyError(
            f"pipeline output keys are {list(data.keys())}, expected inputs and data_samples"
        )

    return pseudo_collate([data])

def extract_prediction(result):
    if isinstance(result, list) and len(result) == 1:
        result = result[0]

    if hasattr(result, 'pred_instances_3d'):
        pred = result.pred_instances_3d
        out = {}

        if hasattr(pred, 'bboxes_3d'):
            b = pred.bboxes_3d
            if hasattr(b, 'tensor'):
                out['bboxes_3d'] = ensure_serializable(b.tensor)
            else:
                out['bboxes_3d'] = ensure_serializable(b)

        if hasattr(pred, 'scores_3d'):
            out['scores_3d'] = ensure_serializable(pred.scores_3d)

        if hasattr(pred, 'labels_3d'):
            out['labels_3d'] = ensure_serializable(pred.labels_3d)

        if hasattr(pred, 'attr_labels'):
            out['attr_labels'] = ensure_serializable(pred.attr_labels)

        return out

    return ensure_serializable(result)



def parse_camera_matrix(raw_value):
    if isinstance(raw_value, list):
        mat = raw_value
    elif isinstance(raw_value, str):
        text = raw_value.strip()

        try:
            mat = json.loads(text)
        except Exception:
            try:
                mat = ast.literal_eval(text)
            except Exception as e:
                raise ValueError(f"camera_calibration_mtx parse error: {e}")
    else:
        raise TypeError(f"Unsupported camera_calibration_mtx type: {type(raw_value)}")

    arr = np.array(mat, dtype=float)
    if arr.shape != (3, 3):
        raise ValueError(f"camera_calibration_mtx must be 3x3, got {arr.shape}")

    return arr


def decode_base64_image(image_b64, out_path):
    os.makedirs(osp.dirname(out_path), exist_ok=True)

    if "," in image_b64 and image_b64.strip().startswith("data:"):
        image_b64 = image_b64.split(",", 1)[1]

    image_bytes = base64.b64decode(image_b64)
    with open(out_path, "wb") as f:
        f.write(image_bytes)


def build_single_ann_from_message(message, image_path, cam_type="CAM2", metainfo=None):
    metadata = message.get("metadata", {})
    raw_k = metadata.get("camera_calibration_mtx")
    if raw_k is None:
        raise KeyError("metadata.camera_calibration_mtx is required")

    k = parse_camera_matrix(raw_k)

    height = metadata.get("image_height")
    width = metadata.get("image_width")

    if height is None or width is None:
        try:
            from PIL import Image
            with Image.open(image_path) as img:
                width, height = img.size
        except Exception:
            height = None
            width = None

    cam2img = np.eye(4, dtype=float)
    cam2img[:3, :3] = k

    sample_id = message.get("timestamp") or datetime.utcnow().isoformat()
    sensor_id = message.get("sensor_id", "camera")
    img_name = osp.basename(image_path)

    data_info = {
        "sample_idx": sample_id,
        "img_id": osp.splitext(img_name)[0],
        "images": {
            cam_type: {
                "img_path": image_path,
                "cam2img": cam2img.tolist(),
            }
        },
        "img_path": image_path,
        "cam2img": cam2img.tolist(),
    }

    if width is not None:
        data_info["width"] = width
        data_info["images"][cam_type]["width"] = width

    if height is not None:
        data_info["height"] = height
        data_info["images"][cam_type]["height"] = height

    data_info["images"][cam_type]["sensor_id"] = sensor_id

    if "position" in metadata:
        data_info["position"] = metadata["position"]

    if "heading" in metadata:
        data_info["heading"] = metadata["heading"]

    if "speed" in metadata:
        data_info["speed"] = metadata["speed"]

    if "camera_calibration" in metadata:
        data_info["camera_calibration"] = metadata["camera_calibration"]

    single_info = {
        "metainfo": metainfo or {},
        "data_list": [data_info],
    }

    return single_info


def create_single_ann_pkl_from_message(message, out_dir, image_filename=None, ann_filename=None, cam_type="CAM2", metainfo=None):
    os.makedirs(out_dir, exist_ok=True)

    timestamp = message.get("timestamp", datetime.utcnow().isoformat()).replace(":", "-")
    sensor_id = message.get("sensor_id", "camera")

    if image_filename is None:
        image_filename = f"{sensor_id}_{timestamp}.png"
    if ann_filename is None:
        ann_filename = f"{sensor_id}_{timestamp}_info.pkl"

    image_path = osp.join(out_dir, image_filename)
    ann_path = osp.join(out_dir, ann_filename)

    image_b64 = message.get("data", {}).get("image1")
    if not image_b64:
        raise KeyError("data.image1 is required")

    decode_base64_image(image_b64, image_path)

    single_info = build_single_ann_from_message(
        message=message,
        image_path=image_path,
        cam_type=cam_type,
        metainfo=metainfo,
    )

    dump(single_info, ann_path)

    return image_path, ann_path, single_info

cfg = Config.fromfile(MODEL_CONFIG)
model = build_model(cfg, MODEL_CHECKPOINT, MODEL_DEVICE)
print("Model loaded and kept in memory.")





def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.asarray(x)

def get_cam2img_from_sample(data_sample):
    meta = getattr(data_sample, "metainfo", {}) or {}

    if "cam2img" in meta and meta["cam2img"] is not None:
        cam2img = _to_numpy(meta["cam2img"])
    elif "img2cam" in meta and meta["img2cam"] is not None:
        img2cam = _to_numpy(meta["img2cam"])
        cam2img = np.linalg.inv(img2cam)
    else:
        raise KeyError("Neither 'cam2img' nor 'img2cam' found in data_sample.metainfo")

    cam2img = np.asarray(cam2img, dtype=np.float32)

    if cam2img.shape == (4, 4):
        return cam2img
    if cam2img.shape == (3, 4):
        out = np.eye(4, dtype=np.float32)
        out[:3, :] = cam2img
        return out
    if cam2img.shape == (3, 3):
        out = np.eye(4, dtype=np.float32)
        out[:3, :3] = cam2img
        return out

    raise ValueError(f"Unexpected camera matrix shape: {cam2img.shape}")


def project_points_to_image(points_3d, cam2img, min_depth=0.1):
    points_3d = np.asarray(points_3d, dtype=np.float32)
    cam2img = np.asarray(cam2img, dtype=np.float32)

    if cam2img.shape == (4, 4):
        proj = cam2img[:3, :]
    elif cam2img.shape == (3, 4):
        proj = cam2img
    elif cam2img.shape == (3, 3):
        proj = np.concatenate(
            [cam2img, np.zeros((3, 1), dtype=np.float32)],
            axis=1
        )
    else:
        raise ValueError(f"cam2img must be 3x3, 3x4, or 4x4, got {cam2img.shape}")

    ones = np.ones((points_3d.shape[0], 1), dtype=np.float32)
    pts_h = np.concatenate([points_3d, ones], axis=1)   # (N, 4)
    proj_pts = pts_h @ proj.T                            # (N, 3)

    depths = proj_pts[:, 2]
    valid = depths > min_depth

    pts_2d = np.full((points_3d.shape[0], 2), np.nan, dtype=np.float32)
    pts_2d[valid, 0] = proj_pts[valid, 0] / depths[valid]
    pts_2d[valid, 1] = proj_pts[valid, 1] / depths[valid]

    return pts_2d, valid, depths


def draw_3d_boxes_on_image(
    image_path,
    boxes3d,
    cam2img,
    scores=None,
    labels=None,
    out_path=None,
    color=(0, 255, 0),
    thickness=2,
    min_depth=0.1
):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    h, w = img.shape[:2]
    boxes3d = np.asarray(boxes3d, dtype=np.float32)

    if boxes3d.ndim == 1:
        boxes3d = boxes3d[None, :]

    if boxes3d.size == 0:
        if out_path is None:
            stem, ext = osp.splitext(image_path)
            out_path = f"{stem}_3d_boxes{ext}"
        ok = cv2.imwrite(out_path, img)
        if not ok:
            raise ValueError(f"Could not write image: {out_path}")
        return out_path

    corners_3d_all = boxes3d_to_corners(boxes3d)

    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7)
    ]

    for i, corners_3d in enumerate(corners_3d_all):
        pts_2d, valid, depths = project_points_to_image(
            corners_3d, cam2img, min_depth=min_depth
        )

        if not np.all(valid):
            continue

        pts_2d[:, 0] = np.clip(pts_2d[:, 0], 0, w - 1)
        pts_2d[:, 1] = np.clip(pts_2d[:, 1], 0, h - 1)
        pts_2d = np.round(pts_2d).astype(np.int32)

        for a, b in edges:
            p1 = tuple(pts_2d[a])
            p2 = tuple(pts_2d[b])
            cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)

        front = pts_2d[:4]
        center = np.mean(front, axis=0).astype(np.int32)
        cv2.circle(img, tuple(center), 3, (0, 0, 255), -1)

        text_parts = []
        if labels is not None and i < len(labels):
            text_parts.append(f"id={labels[i]}")
        if scores is not None and i < len(scores):
            text_parts.append(f"{float(scores[i]):.2f}")

        if text_parts:
            anchor = pts_2d[np.argmin(pts_2d[:, 1])]
            cv2.putText(
                img,
                " ".join(text_parts),
                (int(anchor[0]), max(0, int(anchor[1]) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA
            )

    if out_path is None:
        stem, ext = osp.splitext(image_path)
        out_path = f"{stem}_3d_boxes{ext}"

    os.makedirs(osp.dirname(out_path), exist_ok=True)
    ok = cv2.imwrite(out_path, img)
    if not ok:
        raise ValueError(f"Could not write image: {out_path}")

    return out_path

def select_top_score_box(boxes3d, scores=None, labels=None):
    if boxes3d is None:
        return None, None, None

    boxes3d = np.asarray(boxes3d, dtype=np.float32)
    if boxes3d.ndim == 1:
        boxes3d = boxes3d[None, :]

    if boxes3d.shape[0] == 0:
        return None, None, None

    if scores is None:
        idx = 0
        top_score = None
    else:
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if scores.shape[0] == 0:
            return None, None, None
        idx = int(np.argmax(scores))
        top_score = float(scores[idx])

    top_box = boxes3d[idx]

    top_label = None
    if labels is not None:
        labels = np.asarray(labels).reshape(-1)
        if idx < labels.shape[0]:
            top_label = labels[idx].item() if hasattr(labels[idx], "item") else labels[idx]

    return top_box, top_score, top_label

def project_boxes3d_to_2d(boxes3d, cam2img, img_shape=None, min_depth=0.1, clip=True):
    if boxes3d is None:
        return []

    boxes3d = np.asarray(boxes3d, dtype=np.float32)
    if boxes3d.ndim == 1:
        boxes3d = boxes3d[None, :]

    if boxes3d.shape[0] == 0:
        return []

    cam2img = np.asarray(cam2img, dtype=np.float32)

    if cam2img.shape == (4, 4):
        proj_mat = cam2img[:3, :]
    elif cam2img.shape == (3, 4):
        proj_mat = cam2img
    elif cam2img.shape == (3, 3):
        proj_mat = np.concatenate(
            [cam2img, np.zeros((3, 1), dtype=np.float32)],
            axis=1
        )
    else:
        raise ValueError(f"cam2img must be 3x3, 3x4, or 4x4, got {cam2img.shape}")

    corners_3d = boxes3d_to_corners(boxes3d)  # (N, 8, 3)

    num_boxes = corners_3d.shape[0]
    ones = np.ones((num_boxes, 8, 1), dtype=np.float32)
    corners_h = np.concatenate([corners_3d, ones], axis=2)  # (N, 8, 4)

    proj = corners_h @ proj_mat.T  # (N, 8, 3)
    depths = proj[..., 2]

    boxes2d = []

    img_h, img_w = None, None
    if img_shape is not None:
        img_h, img_w = int(img_shape[0]), int(img_shape[1])

    for i in range(num_boxes):
        valid = depths[i] > min_depth
        if not np.any(valid):
            boxes2d.append(None)
            continue

        pts = proj[i, valid]
        xs = pts[:, 0] / pts[:, 2]
        ys = pts[:, 1] / pts[:, 2]

        x1 = float(xs.min())
        y1 = float(ys.min())
        x2 = float(xs.max())
        y2 = float(ys.max())

        if clip and img_w is not None and img_h is not None:
            x1 = float(np.clip(x1, 0, img_w - 1))
            y1 = float(np.clip(y1, 0, img_h - 1))
            x2 = float(np.clip(x2, 0, img_w - 1))
            y2 = float(np.clip(y2, 0, img_h - 1))

        if x2 <= x1 or y2 <= y1:
            boxes2d.append(None)
        else:
            boxes2d.append([x1, y1, x2, y2])

    return boxes2d

def boxes3d_to_corners(boxes3d):
    corners_all = []
    for box in boxes3d:
        x, y, z, dx, dy, dz, yaw = box

        xs = np.array([ dx/2,  dx/2, -dx/2, -dx/2,  dx/2,  dx/2, -dx/2, -dx/2])
        ys = np.array([ dy/2, -dy/2, -dy/2,  dy/2,  dy/2, -dy/2, -dy/2,  dy/2])
        zs = np.array([ dz/2,  dz/2,  dz/2,  dz/2, -dz/2, -dz/2, -dz/2, -dz/2])

        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, 0, s],
                        [0, 1, 0],
                        [-s, 0, c]])

        corners = rot @ np.vstack([xs, ys, zs])
        corners[0, :] += x
        corners[1, :] += y
        corners[2, :] += z
        corners_all.append(corners.T)
    return np.array(corners_all)

def draw_2d_boxes_on_image(
    image_path,
    boxes2d,
    scores=None,
    labels=None,
    out_path=None,
    color=(0, 255, 0),
    thickness=2
):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    for i, box in enumerate(boxes2d if boxes2d is not None else []):
        if box is None:
            continue
        box = np.asarray(box).reshape(-1)
        if box.shape[0] != 4 or np.any(np.equal(box, None)):
            continue

        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

        text_parts = []
        if labels is not None and i < len(labels):
            text_parts.append(f"id={labels[i]}")
        if scores is not None and i < len(scores):
            text_parts.append(f"{scores[i]:.2f}")

        if text_parts:
            text = " ".join(text_parts)
            cv2.putText(
                img,
                text,
                (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA
            )

    if out_path is None:
        stem, ext = osp.splitext(image_path)
        out_path = f"{stem}_2d_boxes{ext}"

    os.makedirs(osp.dirname(out_path), exist_ok=True)
    ok = cv2.imwrite(out_path, img)
    if not ok:
        raise ValueError(f"Could not write image: {out_path}")

    return out_path

CLASS_NAMES = {
    0: "pedestrian",
    1: "cyclist",
    2: "car"
}
def build_detection_message(input_job, prediction, boxes2d, image_size_wh, processed_at=None):
    processed_at = processed_at or datetime.utcnow().isoformat()

    bboxes_3d = prediction.get("bboxes_3d") or []
    scores_3d = prediction.get("scores_3d") or []
    labels_3d = prediction.get("labels_3d") or []

    detections = []
    n = min(len(bboxes_3d), len(scores_3d), len(labels_3d), len(boxes2d))

    for i in range(n):
        box3d = bboxes_3d[i]
        score = float(scores_3d[i])
        label = int(labels_3d[i])
        box2d = boxes2d[i]

        if box2d is None:
            continue

        box3d = [float(v) for v in box3d[:7]]
        box2d = [int(round(float(v))) for v in box2d]

        detections.append({
            "class": CLASS_NAMES.get(label, str(label)),
            "confidence": score,
            "bbox_2d": box2d,
            "location": box3d[0:3],
            "dimensions": box3d[3:6],
            "bbox_3d": box3d,
            "rotation_y": box3d[6]
        })

    in_meta = input_job.get("metadata", {})

    out = {
        "vehicle_id": input_job.get("vehicle_id", "demo-vehicle"),
        "timestamp": input_job.get("timestamp", datetime.utcnow().isoformat()),
        "detections": detections,
        "metadata": {
            "image_size": [int(image_size_wh[0]), int(image_size_wh[1])],
            "num_detections": len(detections),
            "position": in_meta.get("position"),
            "heading": in_meta.get("heading")
        },
        "processed_at": processed_at
    }

    return out

def publish_output(channel, output_message):
    channel.basic_publish(
        exchange="",
        routing_key=OUTPUT_QUEUE_NAME,
        body=json.dumps(output_message),
        properties=pika.BasicProperties(
            delivery_mode=2,
            content_type="application/json"
        )
    )

def on_message(ch, method, properties, body):
    try:
        job = json.loads(body.decode("utf-8"))

        image_path, ann_path, _ = create_single_ann_pkl_from_message(
            message=job,
            out_dir="./runtime_inputs",
            cam_type="CAM2",
            metainfo={}
        )

        batch = build_single_data(cfg, ann_path, image_path, "CAM2")
        global total_infer_time, num_infers
        if torch.cuda.is_available() and "cuda" in str(MODEL_DEVICE):
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            result = model.test_step(batch)

        if torch.cuda.is_available() and "cuda" in str(MODEL_DEVICE):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        result = extract_prediction(result)

        data_sample = batch["data_samples"][0]
        cam2img = get_cam2img_from_sample(data_sample)

        img_shape = data_sample.metainfo.get("img_shape", None)
        if img_shape is None:
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Could not read image for shape: {image_path}")
            img_h, img_w = img.shape[:2]
        else:
            img_h, img_w = int(img_shape[0]), int(img_shape[1])

        boxes2d = project_boxes3d_to_2d(
            boxes3d=result.get("bboxes_3d"),
            cam2img=cam2img,
            img_shape=img_shape
        )
        output_message = build_detection_message(
            input_job=job,
            prediction=result,
            boxes2d=boxes2d,
            image_size_wh=(img_w, img_h),
            processed_at=datetime.utcnow().isoformat()
        )
        publish_output(ch, output_message)
        #top_box, top_score, top_label = select_top_score_box(
            #boxes3d=result.get("bboxes_3d"),
            #scores=result.get("scores_3d"),
            #labels=result.get("labels_3d")
        #)
        #if top_box is not None:
            #boxed_image_path = draw_3d_boxes_on_image(
                #image_path=image_path,
                #boxes3d=np.asarray([top_box], dtype=np.float32),
                #cam2img=cam2img,
                #scores=[top_score] if top_score is not None else None,
                #labels=[top_label] if top_label is not None else None,
                #out_path=image_path.replace(".png", "_top1_3d_box.png")
            #)
            #print(f"Processed image, saved top-score 3D box image to: {boxed_image_path}")
        #else:
            #print("No 3D boxes to draw")
        #print(f"Processed image, saved boxed image to: {boxed_image_path}")
        if num_infers >= warmup_skips:
            total_infer_time += elapsed
        avg_infer = total_infer_time / max(1, num_infers - warmup_skips) if num_infers >= warmup_skips else 0.0

        num_infers += 1
        print(f"inference: {elapsed * 1000:.2f} ms | avg: {avg_infer * 1000:.2f} ms")

        ch.basic_ack(delivery_tag=method.delivery_tag)

    except Exception as e:
        print(f"Job failed: {e}")
        ch.basic_nack(delivery_tag=method.delivery_tag, requeue=False)

    finally:
        os.remove(image_path)
        os.remove(ann_path)


connection = connect()
channel = connection.channel()
channel.queue_declare(queue=QUEUE_NAME, durable=True)
channel.queue_declare(queue=OUTPUT_QUEUE_NAME, durable=True)
channel.basic_qos(prefetch_count=1)
channel.basic_consume(queue=QUEUE_NAME, on_message_callback=on_message)
channel.start_consuming()