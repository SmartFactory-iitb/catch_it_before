#!/usr/bin/env python3
"""
triton_yolo.py  --  drop-in replacement for ultralytics.YOLO that runs inference on Triton.

Your application calls:
    result = model.predict(source=frame, conf=..., iou=..., imgsz=..., device=..., half=..., verbose=False)[0]
and then reads  result.names  and  result.boxes.xyxy / .cls / .conf  (each via .detach().cpu().numpy()).

TritonYOLO.predict() accepts the same arguments and returns an object with exactly those fields,
so the rest of the application does not change. Only WHERE the network runs changes:
    before:  your PC's GPU/CPU through ultralytics
    after :  the Triton server (HTTP call) -> the server's GPU

Steps inside predict():
    1. letterbox the frame to the model's square input size (keeps aspect ratio, gray padding)
    2. BGR -> RGB, HWC -> CHW, scale to 0..1, send to Triton
    3. decode the raw output [4+classes, anchors] into boxes
    4. keep boxes above `conf`, run class-aware NMS with `iou`
    5. map boxes back to the ORIGINAL frame's pixel coordinates
"""
import threading
from pathlib import Path


import cv2
import numpy as np
import tritonclient.http as httpclient


class ServerOffline(Exception):
    """Raised when Triton cannot be reached (server down, network cable out, timeout)."""


class _Arr:
    """Tiny stand-in for a torch tensor: supports .detach().cpu().numpy() and len()."""

    def __init__(self, a: np.ndarray):
        self.a = a

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)


class _Boxes:
    def __init__(self, xyxy, cls, conf):
        self.xyxy, self.cls, self.conf = _Arr(xyxy), _Arr(cls), _Arr(conf)

    def __len__(self):
        return len(self.xyxy)


class _Result:
    def __init__(self, names, boxes):
        self.names, self.boxes = names, boxes


class TritonYOLO:
    def __init__(self, model_name: str, names_file=None, url: str = "localhost:8000", timeout: float = 10.0):
        self.model_name = model_name
        self.url, self.timeout = url, timeout
        self._local = threading.local()      # one client per thread (the gevent HTTP client is not thread-safe)
        self.client = self._client()
        try:
            ready = self.client.is_model_ready(model_name)
        except Exception as e:
            raise ServerOffline(f"cannot reach Triton at {url}: {e}") from e
        if not ready:
            raise RuntimeError(f"Triton model '{model_name}' is not ready at {url}. "
                               f"Check: curl {url}/v2/models/{model_name}")
        # The model's input size comes from Triton, so it always matches the exported model.
        meta = self.client.get_model_metadata(model_name)
        shape = meta["inputs"][0]["shape"]
        self.size = int(shape[1] if meta["inputs"][0]["datatype"] == "UINT8" else shape[-1])  # square input
        self.input_name = meta["inputs"][0]["name"]               # "images_u8" or "images"
        self.u8 = meta["inputs"][0]["datatype"] == "UINT8"        # uint8 NHWC (small) or float32 NCHW
        self.output_name = meta["outputs"][0]["name"]             # normally "output0"
        if names_file:
            class_names = Path(names_file).read_text().splitlines()
        else:   # no names file given (e.g. the backup person model): numbers are enough
            class_names = [str(i) for i in range(int(meta["outputs"][0]["shape"][1]) - 4)]
        self.names = {i: n for i, n in enumerate(class_names)}    # same shape as ultralytics result.names
        print(f"[triton] model '{model_name}' ready at {url}: input {self.size}x{self.size}, "
              f"{len(class_names)} classes")

    def _client(self):
        """The Triton client of the CURRENT thread (Flask runs every request in its own thread)."""
        c = getattr(self._local, "client", None)
        if c is None:
            c = httpclient.InferenceServerClient(self.url, connection_timeout=self.timeout,
                                                 network_timeout=self.timeout)
            self._local.client = c
        return c

    # ---- the same signature your app already uses ---------------------------------------------
    def predict(self, source, conf: float = 0.25, iou: float = 0.45, imgsz=None, device=None,
                half=None, verbose=False, classes=None, **_ignored) -> "list[_Result]":
        frame = source
        h, w = frame.shape[:2]
        S = self.size

        # 1) letterbox
        r = min(S / h, S / w)
        nw, nh = round(w * r), round(h * r)
        px, py = (S - nw) // 2, (S - nh) // 2
        canvas = np.full((S, S, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh))

        # 2) to network input
        if self.u8:   # model does BGR->RGB, /255 and NHWC->NCHW itself: send the raw BGR uint8 picture
            x = np.ascontiguousarray(canvas[None])
            inp = httpclient.InferInput(self.input_name, list(x.shape), "UINT8")
        else:         # older float32 model: do that preprocessing here
            x = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
            inp = httpclient.InferInput(self.input_name, list(x.shape), "FP32")
        inp.set_data_from_numpy(x, binary_data=True)              # raw bytes, not JSON (much faster)
        try:
            out = self._client().infer(self.model_name, [inp]).as_numpy(self.output_name)[0]   # [4+C, anchors]
        except Exception as e:      # network down, server stopped, timeout ...
            raise ServerOffline(f"Triton call failed: {e}") from e

        # 3) decode
        preds = out.T                                             # [anchors, 4+C]
        scores_all = preds[:, 4:]
        scores = scores_all.max(axis=1)
        cls = scores_all.argmax(axis=1)
        keep = scores >= conf
        if classes is not None:                                   # same meaning as ultralytics classes=[0]
            keep &= np.isin(cls, list(classes))
        preds, scores, cls = preds[keep], scores[keep], cls[keep]
        if len(preds) == 0:
            return [_Result(self.names, _Boxes(np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                                               np.zeros(0, np.float32)))]

        cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        # boxes in letterboxed pixels, corner format
        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2

        # 4) class-aware NMS: shift each class far apart so boxes of different classes never suppress each other
        off = cls.astype(np.float32) * (S * 2)
        nms_boxes = np.stack([x1 + off, y1 + off, bw, bh], axis=1)
        idx = np.array(cv2.dnn.NMSBoxes(nms_boxes.tolist(), scores.tolist(), float(conf), float(iou))).flatten()
        idx = idx.astype(int)

        # 5) back to original frame coordinates (undo padding and scale), clip to the frame
        xyxy = np.stack([(x1[idx] - px) / r, (y1[idx] - py) / r, (x2[idx] - px) / r, (y2[idx] - py) / r], axis=1)
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        return [_Result(self.names, _Boxes(xyxy.astype(np.float32), cls[idx].astype(np.float32),
                                           scores[idx].astype(np.float32)))]
