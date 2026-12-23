#!/usr/bin/env python3
"""골든 이미지를 ref_vision.py와 동일하게 smart_resize+Lanczos한 raw RGB로 덤프한다.

출력 형식: u32 height(LE) | u32 width(LE) | HWC uint8 바이트.
사용: python3 dump_rgb.py /tmp/vision_golden/test_rect.png /tmp/vision_golden/test_rect_rgb.bin
"""
import struct
import sys

sys.path.insert(0, "/tmp/vision_golden")
import numpy as np
from PIL import Image
from ref_vision import CFG, smart_resize

src, dst = sys.argv[1], sys.argv[2]
img = Image.open(src).convert("RGB")
w, h = img.size
th, tw = smart_resize(h, w, patch_size=CFG["patch_size"] * CFG["merge_size"], max_tokens=4096)
if (tw, th) != (w, h):
    img = img.resize((tw, th), Image.LANCZOS)
arr = np.asarray(img, dtype=np.uint8)
with open(dst, "wb") as f:
    f.write(struct.pack("<II", th, tw))
    f.write(arr.tobytes())
print(f"{src}: {w}x{h} -> {tw}x{th} ({dst})")
