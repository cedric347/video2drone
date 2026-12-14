"""Détection de personnes / véhicules (YOLOX-S ONNX, OpenCV DNN, CPU)."""
import numpy as np, cv2, os
COCO_KEEP = {0: 'personne', 1: 'vélo', 2: 'voiture', 3: 'moto', 5: 'bus', 7: 'camion', 16: 'chien', 17: 'cheval'}
class Detector:
    def __init__(self, path, size=640):
        self.net = cv2.dnn.readNet(path); self.size = size
        hs = []; st = []
        for s in (8, 16, 32):
            n = size // s; yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
            hs.append(np.stack([xv, yv], -1).reshape(-1, 2)); st.append(np.full((n * n, 1), s))
        self.grid = np.concatenate(hs).astype(np.float32); self.stride = np.concatenate(st).astype(np.float32)
    def __call__(self, img, conf=0.35, nms=0.45):
        h, w = img.shape[:2]; r = min(self.size / h, self.size / w)
        pad = np.full((self.size, self.size, 3), 114, np.uint8)
        pad[:int(h * r), :int(w * r)] = cv2.resize(img, (int(w * r), int(h * r)))
        blob = pad.transpose(2, 0, 1)[None].astype(np.float32)
        self.net.setInput(blob); d = self.net.forward()[0]
        xy = (d[:, :2] + self.grid) * self.stride; wh = np.exp(d[:, 2:4]) * self.stride
        sc = d[:, 4:5] * d[:, 5:]; cls = sc.argmax(1); s = sc.max(1)
        keep = (s > conf) & np.isin(cls, list(COCO_KEEP))
        if not keep.any(): return []
        b = np.c_[xy[keep] - wh[keep] / 2, wh[keep]] / r
        idx = cv2.dnn.NMSBoxes(b.tolist(), s[keep].tolist(), conf, nms)
        idx = np.array(idx).ravel()
        return [(int(cls[keep][i]), float(s[keep][i]), *[float(v) for v in b[i]]) for i in idx]
