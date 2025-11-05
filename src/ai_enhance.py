# src/ai_enhance.py
import torch
import torch.nn as nn
import cv2
import numpy as np
from pathlib import Path

class DCEBlock(nn.Module):
    def __init__(self, in_channels=3, feat=32):
        super().__init__()
        self.c1 = nn.Conv2d(in_channels, feat, 3, 1, 1)
        self.c2 = nn.Conv2d(feat, feat, 3, 1, 1)
        self.c3 = nn.Conv2d(feat, feat, 3, 1, 1)
        self.c4 = nn.Conv2d(feat, feat, 3, 1, 1)
        self.c5 = nn.Conv2d(feat*2, feat, 3, 1, 1)
        self.c6 = nn.Conv2d(feat*2, feat, 3, 1, 1)
        self.c7 = nn.Conv2d(feat*2, 24, 3, 1, 1)  # 8*3
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        x1 = self.relu(self.c1(x))
        x2 = self.relu(self.c2(x1))
        x3 = self.relu(self.c3(x2))
        x4 = self.relu(self.c4(x3))
        x5 = self.relu(self.c5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.c6(torch.cat([x2, x5], 1)))
        x7 = self.c7(torch.cat([x1, x6], 1))
        return x7

class ZeroDCEPP(nn.Module):
    def __init__(self): super().__init__(); self.net = DCEBlock()
    def forward(self, x):
        A = torch.tanh(self.net(x))          # [B,24,H,W]
        A = torch.split(A, 3, dim=1)         # 8 tensors of [B,3,H,W]
        y = x
        for t in range(8):
            y = y + A[t] * (y*y - y)
        return torch.clamp(y, 0, 1)

# ------- Loader + API (CPU) -------
_model = None
def _get_model(weights_path="weights/zero_dcepp.pth"):
    global _model
    if _model is None:
        dev = torch.device("cpu")
        m = ZeroDCEPP().to(dev).eval()
        w = Path(weights_path)
        if not w.exists():
            raise FileNotFoundError(
                f"AI weights not found: {w}. Place a Zero-DCE++ checkpoint there."
            )
        state = torch.load(str(w), map_location=dev)
        if isinstance(state, dict) and "state_dict" in state:
            state = {k.replace("module.", ""): v for k,v in state["state_dict"].items()}
        m.load_state_dict(state, strict=False)
        _model = m
    return _model

def apply_ai_enhance(img_bgr: np.ndarray, weights_path="weights/zero_dcepp.pth") -> np.ndarray:
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Empty image")
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).float().div(255.0).permute(2,0,1).unsqueeze(0)  # [1,3,H,W]
    m = _get_model(weights_path)
    with torch.no_grad():
        out = m(t).squeeze(0).permute(1,2,0).cpu().numpy()
    out_u8 = np.clip(out*255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)
