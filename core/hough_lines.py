"""霍夫直線偵測：Canny 邊緣 → 手刻 (ρ, θ) 累加器 → 峰值 → 線段。"""
import cv2
import numpy as np

from .conv_engine import to_gray


def canny_edges(img, low, high):
    """先以 5×5 高斯平滑再做 Canny 雙門檻邊緣偵測。"""
    low, high = sorted((int(low), int(high)))
    return cv2.Canny(cv2.GaussianBlur(to_gray(img), (5, 5), 0), low, high)


def hough_accumulator(edges, theta_step=1.0):
    """參數空間投票：每個邊緣點對所有 θ 計算 ρ = x·cosθ + y·sinθ 並投一票。

    回傳 (累加器, ρ 陣列, θ 陣列[弧度])；累加器列為 ρ、行為 θ。
    """
    h, w = edges.shape
    thetas = np.deg2rad(np.arange(0, 180, theta_step))
    diag = int(np.ceil(np.hypot(h, w)))
    rhos = np.arange(-diag, diag + 1)
    acc = np.zeros((len(rhos), len(thetas)), np.int32)
    ys, xs = np.nonzero(edges)
    if len(xs):
        for t, theta in enumerate(thetas):
            rho = np.rint(xs * np.cos(theta) + ys * np.sin(theta)).astype(int) + diag
            acc[:, t] = np.bincount(rho, minlength=len(rhos))
    return acc, rhos, thetas


def find_peaks(acc, rhos, thetas, threshold, max_lines=30, rho_gap=8, theta_gap=4):
    """取出票數 ≥ threshold 的峰值，並抑制鄰近的重複峰值（非極大值抑制）。

    (ρ, θ) 與 (−ρ, θ±180°) 是同一條線，因此 θ 接近 0° 與 180° 的峰值也要一起比較。
    回傳 [(rho, theta, votes), ...]，依票數由高到低。
    """
    rows, cols = np.nonzero(acc >= max(1, threshold))
    order = np.argsort(-acc[rows, cols], kind="stable")
    n_theta = len(thetas)
    peaks, taken = [], []
    for i in order:
        r, t = rhos[rows[i]], cols[i]
        duplicate = False
        for pr, pt in taken:
            dt = abs(t - pt)
            if (dt <= theta_gap and abs(r - pr) <= rho_gap) or \
               (n_theta - dt <= theta_gap and abs(r + pr) <= rho_gap):
                duplicate = True
                break
        if duplicate:
            continue
        taken.append((r, t))
        peaks.append((int(r), float(thetas[t]), int(acc[rows[i], t])))
        if len(peaks) >= max_lines:
            break
    return peaks


def extract_segments(edges, peaks, min_length, max_gap, tolerance=1.5):
    """沿每條峰值直線蒐集邊緣點，依間隙切段，只保留夠長的線段。"""
    ys, xs = np.nonzero(edges)
    segments = []
    for rho, theta, _ in peaks:
        c, s = np.cos(theta), np.sin(theta)
        near = np.abs(xs * c + ys * s - rho) <= tolerance
        if not near.any():
            continue
        pos = np.sort(-xs[near] * s + ys[near] * c)      # 點在直線方向上的位置
        breaks = np.nonzero(np.diff(pos) > max(max_gap, 1.5))[0]
        starts = np.r_[pos[0], pos[breaks + 1]]
        ends = np.r_[pos[breaks], pos[-1]]
        for a, b in zip(starts, ends):
            if b - a >= min_length:
                p1 = (int(round(rho * c - a * s)), int(round(rho * s + a * c)))
                p2 = (int(round(rho * c - b * s)), int(round(rho * s + b * c)))
                segments.append((p1, p2))
    return segments


def draw_segments(img, segments, color=(255, 40, 40), thickness=3):
    """把線段疊加在原圖上。"""
    out = img.copy() if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
    for p1, p2 in segments:
        cv2.line(out, p1, p2, color, thickness, cv2.LINE_AA)
    return out
