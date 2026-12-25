"""數位浮水印：空間域 LSB 與頻率域 DCT，附攻擊模擬與評估指標。

浮水印為 0/1 矩陣，會重複嵌入整張影像，萃取時以多數決還原。
"""
import cv2
import numpy as np

BLOCK = 8
COEF_A, COEF_B = (3, 2), (2, 3)     # 一對中頻係數：以兩者大小關係表示 0/1


# ---------- 空間域 LSB ----------
def embed_lsb(img, wm, plane=0):
    """把浮水印平鋪後寫入藍色通道的第 plane 個位元平面（0 為最低位元）。"""
    out = img.copy()
    h, w = img.shape[:2]
    rows, cols = np.arange(h) % wm.shape[0], np.arange(w) % wm.shape[1]
    tiled = wm[rows][:, cols].astype(np.uint8)
    mask = np.uint8(255 - (1 << plane))
    out[..., 2] = (out[..., 2] & mask) | (tiled << plane)
    return out


def extract_lsb(img, shape, plane=0):
    """讀出位元平面，並對所有重複的副本做多數決。"""
    bits = (img[..., 2] >> plane) & 1
    h, w = bits.shape
    rows = np.arange(h)[:, None] % shape[0]
    cols = np.arange(w)[None, :] % shape[1]
    index = (rows * shape[1] + cols).ravel()
    ones = np.bincount(index, bits.ravel(), minlength=shape[0] * shape[1])
    count = np.bincount(index, minlength=shape[0] * shape[1])
    return (ones * 2 > count).astype(np.uint8).reshape(shape)


# ---------- 頻率域 DCT ----------
def _dct_matrix(n=BLOCK):
    """正交 DCT-II 轉換矩陣 D，使 F = D·f·Dᵀ、f = Dᵀ·F·D。"""
    k, x = np.mgrid[0:n, 0:n]
    d = np.sqrt(2 / n) * np.cos((2 * x + 1) * k * np.pi / (2 * n))
    d[0] = np.sqrt(1 / n)
    return d


_D = _dct_matrix()


def _luma(img):
    return img.astype(float) @ np.array([0.299, 0.587, 0.114])


def _blocks(y):
    """把亮度平面切成 (列數, 行數, 8, 8) 的區塊；不足 8 的邊緣不處理。"""
    bh, bw = y.shape[0] // BLOCK, y.shape[1] // BLOCK
    return y[:bh * BLOCK, :bw * BLOCK].reshape(bh, BLOCK, bw, BLOCK).transpose(0, 2, 1, 3)


def dct_capacity(img):
    """影像可嵌入的位元數（每個 8×8 區塊 1 位元）。"""
    return (img.shape[0] // BLOCK) * (img.shape[1] // BLOCK)


def embed_dct(img, wm, alpha=25.0):
    """在每個 8×8 區塊的亮度 DCT 係數中嵌入 1 位元。

    位元 1 要求 A − B ≥ α，位元 0 要求 A − B ≤ −α；未滿足時才平均調整兩個係數，
    因此 α 越大越耐攻擊，但失真也越大。
    """
    if dct_capacity(img) < wm.size:
        raise ValueError(f"影像太小：至少需要 {wm.size} 個 8×8 區塊才能嵌入浮水印")
    coef = _D @ _blocks(_luma(img)) @ _D.T
    bh, bw = coef.shape[:2]
    bits = np.resize(wm.ravel(), bh * bw).reshape(bh, bw)
    sign = np.where(bits == 1, 1.0, -1.0)
    diff = coef[..., COEF_A[0], COEF_A[1]] - coef[..., COEF_B[0], COEF_B[1]]
    move = np.maximum(alpha - sign * diff, 0) * sign / 2
    delta = np.zeros_like(coef)
    delta[..., COEF_A[0], COEF_A[1]] = move
    delta[..., COEF_B[0], COEF_B[1]] = -move
    change = (_D.T @ delta @ _D).transpose(0, 2, 1, 3).reshape(bh * BLOCK, bw * BLOCK)
    out = img.astype(float)
    out[:bh * BLOCK, :bw * BLOCK] += change[..., None]   # 三通道同加，亮度恰好改變 change
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def extract_dct(img, shape):
    """盲萃取（不需要原圖）：累加各副本的 A − B，正值判為 1。"""
    coef = _D @ _blocks(_luma(img)) @ _D.T
    diff = (coef[..., COEF_A[0], COEF_A[1]] - coef[..., COEF_B[0], COEF_B[1]]).ravel()
    size = shape[0] * shape[1]
    # 限幅避免單一強紋理區塊主導投票
    limit = max(float(np.median(np.abs(diff))) * 2, 1e-6)
    votes = np.bincount(np.arange(diff.size) % size, np.clip(diff, -limit, limit), minlength=size)
    return (votes > 0).astype(np.uint8).reshape(shape)


# ---------- 攻擊模擬 ----------
def attack_jpeg(img, quality):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG 編碼失敗")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def attack_gaussian(img, sigma, seed=0):
    noise = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(np.rint(img + noise), 0, 255).astype(np.uint8)


def attack_salt_pepper(img, ratio, seed=0):
    r = np.random.default_rng(seed).random(img.shape[:2])
    out = img.copy()
    out[r < ratio / 2] = 0
    out[r > 1 - ratio / 2] = 255
    return out


# ---------- 評估指標 ----------
def psnr(a, b):
    """峰值信噪比（dB）；完全相同時為無限大。"""
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255 ** 2 / mse))


def bit_error_rate(a, b):
    """位元錯誤率：0 為完全正確，約 0.5 等同隨機猜測。"""
    return float(np.mean(a != b))


def amplified_diff(a, b, gain=50):
    """差異放大圖 |a − b| × gain。"""
    return np.clip(np.abs(a.astype(int) - b.astype(int)) * gain, 0, 255).astype(np.uint8)
