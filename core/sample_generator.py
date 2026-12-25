"""內建範例圖與標準浮水印產生器。

所有圖片皆由程式即時繪製，不需要任何外部圖檔。
"""
import cv2
import numpy as np

SIZE = 512
WATERMARK_SIZE = 32


def _vertical_gradient(top, bottom, h=SIZE, w=SIZE):
    t = np.linspace(0, 1, h)[:, None, None]
    grad = (1 - t) * np.array(top, float) + t * np.array(bottom, float)
    return np.repeat(grad, w, axis=1).astype(np.uint8)


def landscape():
    """風景：平滑漸層、紋理與銳利邊緣並存，適合濾波與浮水印。"""
    rng = np.random.default_rng(7)
    img = _vertical_gradient((70, 130, 200), (245, 205, 160))
    cv2.circle(img, (385, 130), 44, (255, 236, 170), -1, cv2.LINE_AA)
    x = np.arange(SIZE)
    layers = [
        (285, 38, 90, 0.4, (108, 124, 158)),
        (335, 30, 60, 2.1, (72, 98, 118)),
        (392, 18, 42, 4.0, (44, 82, 72)),
    ]
    for base, amp, period, phase, color in layers:
        y = base + amp * np.sin(x / period + phase) + amp * 0.35 * np.sin(x / (period / 3.7))
        pts = np.vstack([np.column_stack([x, y]), [[SIZE - 1, SIZE], [0, SIZE]]]).astype(np.int32)
        cv2.fillPoly(img, [pts], color, cv2.LINE_AA)
    cv2.rectangle(img, (110, 350), (210, 440), (214, 190, 160), -1)
    cv2.fillPoly(img, [np.array([[96, 352], [160, 296], [224, 352]], np.int32)], (116, 34, 30), cv2.LINE_AA)
    cv2.rectangle(img, (146, 390), (174, 440), (92, 60, 42), -1)
    for wx in (120, 184):
        cv2.rectangle(img, (wx, 368), (wx + 18, 386), (250, 232, 150), -1)
    texture = rng.normal(0, 5, (SIZE, SIZE, 1))
    return np.clip(img + texture, 0, 255).astype(np.uint8)


def geometry():
    """幾何圖形：高對比邊緣，適合觀察 Sobel / Laplacian。"""
    img = np.full((SIZE, SIZE, 3), 238, np.uint8)
    cv2.rectangle(img, (50, 50), (220, 210), (32, 96, 150), -1)
    cv2.circle(img, (375, 135), 88, (216, 92, 58), -1, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[60, 455], [150, 285], [240, 455]], np.int32)], (46, 138, 98), cv2.LINE_AA)
    for i in range(6):
        for j in range(6):
            if (i + j) % 2 == 0:
                cv2.rectangle(img, (295 + i * 28, 290 + j * 28), (322 + i * 28, 317 + j * 28), (28, 28, 34), -1)
    return img


def road():
    """道路：清楚的直線與虛線，適合霍夫直線偵測。"""
    rng = np.random.default_rng(3)
    img = _vertical_gradient((150, 186, 214), (206, 218, 222))
    img[230:] = (104, 128, 88)
    cv2.fillPoly(img, [np.array([[232, 230], [280, 230], [500, 511], [12, 511]], np.int32)], (74, 76, 82), cv2.LINE_AA)
    cv2.line(img, (236, 230), (40, 511), (244, 244, 240), 7, cv2.LINE_AA)
    cv2.line(img, (276, 230), (472, 511), (244, 244, 240), 7, cv2.LINE_AA)
    for y0, y1, w in ((250, 275, 3), (300, 340, 5), (375, 430, 7), (470, 511, 9)):
        cv2.line(img, (256, y0), (256, y1), (244, 206, 72), w, cv2.LINE_AA)
    cv2.rectangle(img, (40, 90), (130, 229), (138, 112, 104), -1)
    cv2.rectangle(img, (385, 60), (470, 229), (112, 118, 136), -1)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def noisy_text():
    """文字與雜訊：細筆畫加上高斯與椒鹽雜訊，適合比較去噪效果。"""
    rng = np.random.default_rng(11)
    img = _vertical_gradient((250, 246, 236), (206, 208, 214))
    cv2.putText(img, "DIGITAL", (46, 130), cv2.FONT_HERSHEY_DUPLEX, 3.0, (36, 44, 64), 6, cv2.LINE_AA)
    cv2.putText(img, "IMAGE", (92, 240), cv2.FONT_HERSHEY_DUPLEX, 3.0, (170, 58, 44), 6, cv2.LINE_AA)
    for i, scale in enumerate((1.3, 1.0, 0.75, 0.5)):
        cv2.putText(img, "Convolution 3x3 Kernel", (28, 315 + i * 50), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (40, 50, 70), 2 if scale > 0.6 else 1, cv2.LINE_AA)
    out = np.clip(img + rng.normal(0, 14, img.shape), 0, 255).astype(np.uint8)
    r = rng.random((SIZE, SIZE))
    out[r < 0.008] = 0
    out[r > 0.992] = 255
    return out


SAMPLES = {
    "風景（漸層與紋理）": landscape,
    "幾何圖形（高對比邊緣）": geometry,
    "道路（直線結構）": road,
    "文字與雜訊": noisy_text,
}


def standard_watermark():
    """32×32 二值浮水印（值為 0/1）：外框加上字母 IP。"""
    wm = np.zeros((WATERMARK_SIZE, WATERMARK_SIZE), np.uint8)
    wm[1:3, 1:31] = wm[29:31, 1:31] = 1
    wm[1:31, 1:3] = wm[1:31, 29:31] = 1
    wm[7:25, 7:11] = 1                      # I
    wm[7:25, 14:18] = 1                     # P 的直筆
    wm[7:10, 14:25] = wm[14:17, 14:25] = 1  # P 的兩條橫筆
    wm[7:17, 22:25] = 1                     # P 的右側
    return wm
