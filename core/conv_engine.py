"""捲積引擎：以 NumPy 手刻 padding、捲積、數值處理與 Kernel 庫。"""
import numpy as np

PADDING_MODES = ("Zero", "Replicate", "Reflect")
KERNEL_NAMES = ("均值模糊", "高斯模糊", "Sobel X", "Sobel Y", "Laplacian", "銳化")
SIGNED_KERNELS = ("Sobel X", "Sobel Y", "Laplacian")  # 結果含負值的濾波器


def to_gray(img):
    """RGB → 灰階（ITU-R BT.601），輸出 uint8。"""
    if img.ndim == 2:
        return img
    return np.clip(np.rint(img[..., :3] @ np.array([0.299, 0.587, 0.114])), 0, 255).astype(np.uint8)


def _pad_index(n, p, mode):
    """算出填充後每個位置要取用原陣列的哪個索引。"""
    idx = np.arange(-p, n + p)
    if mode == "Reflect" and n > 1:
        period = 2 * (n - 1)
        idx = np.abs(idx) % period
        return np.where(idx >= n, period - idx, idx)
    return np.clip(idx, 0, n - 1)


def pad_image(img, p, mode="Zero"):
    """邊界填充。Zero 補 0；Replicate 複製邊緣；Reflect 以邊緣為軸鏡射（不重複邊緣像素）。"""
    if mode not in PADDING_MODES:
        raise ValueError(f"未知的填充模式：{mode}")
    if p < 0:
        raise ValueError("填充寬度不可為負")
    if p == 0:
        return img.copy()
    h, w = img.shape[:2]
    if mode == "Zero":
        out = np.zeros((h + 2 * p, w + 2 * p) + img.shape[2:], img.dtype)
        out[p:p + h, p:p + w] = img
        return out
    return img[_pad_index(h, p, mode)][:, _pad_index(w, p, mode)]


def output_size(n, k, p, s):
    """輸出邊長公式：floor((N + 2P − K) / S) + 1"""
    return (n + 2 * p - k) // s + 1


def convolve(img, kernel, stride=1, pad=0, mode="Zero", flip=False):
    """二維捲積，回傳尚未截斷的 float64 結果。

    flip=False 為影像處理與 CNN 慣用的「互相關」；flip=True 先將 Kernel 旋轉 180°，
    即數學定義的捲積。寫法是把 K×K 次「平移後乘上權重」累加，等同逐格滑動視窗。
    """
    kernel = np.asarray(kernel, float)
    if flip:
        kernel = kernel[::-1, ::-1]
    kh, kw = kernel.shape
    src = pad_image(img, pad, mode).astype(float)
    oh = output_size(img.shape[0], kh, pad, stride)
    ow = output_size(img.shape[1], kw, pad, stride)
    if oh < 1 or ow < 1:
        raise ValueError("影像比 Kernel 還小，請增加 Padding 或縮小 Kernel")
    out = np.zeros((oh, ow) + img.shape[2:])
    for i in range(kh):
        for j in range(kw):
            if kernel[i, j] != 0:
                out += kernel[i, j] * src[i:i + (oh - 1) * stride + 1:stride,
                                          j:j + (ow - 1) * stride + 1:stride]
    return out


def conv_step(img, kernel, row, col, stride=1, flip=False):
    """單步示範：取出第 (row, col) 個輸出所對應的視窗、權重、逐項乘積與總和。"""
    kernel = np.asarray(kernel, float)
    if flip:
        kernel = kernel[::-1, ::-1]
    k = kernel.shape[0]
    y, x = row * stride, col * stride
    region = img[y:y + k, x:x + k].astype(float)
    if region.shape != kernel.shape:
        raise ValueError("視窗超出影像範圍")
    products = region * kernel
    return region, kernel, products, float(products.sum())


def to_uint8(raw, method="Clip"):
    """把運算結果轉回可顯示的 0–255。

    Clip：小於 0 變 0、大於 255 變 255。Abs：取絕對值後線性縮放，使最大值為 255。
    """
    if method == "Clip":
        return np.clip(np.rint(raw), 0, 255).astype(np.uint8)
    mag = np.abs(raw)
    peak = mag.max()
    # 浮點誤差造成的極小值視為 0，避免平坦影像被放大成雜訊
    if peak < 1e-6:
        return np.zeros(raw.shape, np.uint8)
    return np.rint(mag / peak * 255).astype(np.uint8)


def get_kernel(name, size=3):
    """取得預設 Kernel（3×3 或 5×5）。"""
    if size not in (3, 5):
        raise ValueError("Kernel 尺寸僅支援 3 或 5")
    binom = np.array([1, 2, 1] if size == 3 else [1, 4, 6, 4, 1], float)
    gauss = np.outer(binom, binom) / binom.sum() ** 2
    if name == "均值模糊":
        return np.full((size, size), 1 / size ** 2)
    if name == "高斯模糊":
        return gauss
    if name in ("Sobel X", "Sobel Y"):
        deriv = np.array([-1, 0, 1] if size == 3 else [-1, -2, 0, 2, 1], float)
        kx = np.outer(binom, deriv)
        return kx if name == "Sobel X" else kx.T
    if name == "Laplacian":
        if size == 3:
            return np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], float)
        return np.array([[0, 0, 1, 0, 0], [0, 1, 2, 1, 0], [1, 2, -16, 2, 1],
                         [0, 1, 2, 1, 0], [0, 0, 1, 0, 0]], float)
    if name == "銳化":
        if size == 3:
            return np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], float)
        sharp = -gauss                  # 反銳化遮罩：2×原圖 − 高斯模糊
        sharp[2, 2] += 2
        return sharp
    raise ValueError(f"未知的 Kernel：{name}")


def histogram(img):
    """灰階直方圖（256 個 bin）。"""
    return np.bincount(to_gray(img).ravel(), minlength=256)
