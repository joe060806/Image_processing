"""影像處理教學模擬平台（Image_processing）— Streamlit 主程式。

本檔只負責介面：參數控制、版面、防呆與下載；所有運算都在 core/ 內。
執行方式：streamlit run Image_processing.py
"""
import io

import cv2
import numpy as np
import streamlit as st
from matplotlib.figure import Figure
from PIL import Image, ImageOps

from core import conv_engine as ce
from core import hough_lines as hl
from core import sample_generator as sg
from core import watermark as wmk

MAX_SIDE = 512                 # 運算用的最大邊長，兼顧畫質與即時性
MIN_SIDE = 16
Image.MAX_IMAGE_PIXELS = 60_000_000

st.set_page_config(page_title="影像處理教學模擬平台", page_icon="🔬", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1400px;}
    .mat {border-collapse: collapse; margin: .25rem auto; font-variant-numeric: tabular-nums;}
    .mat td {border: 1px solid rgba(128,128,128,.45); padding: .5rem .35rem; min-width: 3.9rem;
             text-align: center; font-size: 1rem;}
    .mat-title {text-align: center; font-weight: 600; margin-bottom: .2rem;}
    .op {text-align: center; font-size: 1.9rem; padding-top: 4.2rem;}
    .total {text-align: center; font-size: 2.3rem; font-weight: 700; color: #0b7a75; padding-top: 3.2rem;}
    .total small {display: block; font-size: .9rem; font-weight: 400; opacity: .75;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ======================================================================
# 共用工具
# ======================================================================
@st.cache_data(show_spinner=False)
def load_sample(name):
    return sg.SAMPLES[name]()


def decode_image(data):
    """把上傳或拍照的位元組解碼成 RGB uint8；內容不合法時丟出 ValueError。"""
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Image.DecompressionBombError as exc:
        raise ValueError("圖片像素過多，請先縮小後再上傳。") from exc
    except Exception as exc:
        raise ValueError("無法解讀這個檔案，請確認它是完整的 PNG 或 JPG 圖片。") from exc
    im = ImageOps.exif_transpose(im)
    if im.mode.startswith("I") or im.mode == "F":          # 16 位元灰階
        arr = np.asarray(im, float)
        im = Image.fromarray(np.clip(arr / max(arr.max(), 1) * 255, 0, 255).astype(np.uint8))
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")                            # 透明處鋪白底
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    im = im.convert("RGB")
    if min(im.size) < MIN_SIDE:
        raise ValueError(f"圖片太小（{im.width}×{im.height}），寬與高至少需要 {MIN_SIDE} 像素。")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        if min(im.size) < MIN_SIDE:
            raise ValueError("圖片過於細長，請裁切後再上傳。")
    return np.asarray(im).copy()


def to_png(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


def as_rgb(img):
    return np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img


def side_by_side(images, height=512, gap=12):
    """把多張圖縮放到同高後水平並排，供「對照圖」下載。"""
    cells = []
    for i, im in enumerate(images):
        if i:
            cells.append(np.full((height, gap, 3), 255, np.uint8))
        im = as_rgb(im)
        w = max(1, round(im.shape[1] * height / im.shape[0]))
        interp = cv2.INTER_NEAREST if im.shape[0] < height else cv2.INTER_AREA
        cells.append(cv2.resize(im, (w, height), interpolation=interp))
    return np.hstack(cells)


def enlarge(img, target=512):
    """以最近鄰放大，讓每個像素清楚可見。"""
    s = max(1, target // max(img.shape[:2]))
    return np.repeat(np.repeat(img, s, axis=0), s, axis=1)


def download_row(result, compare, filename):
    st.divider()
    a, b, _ = st.columns([1, 1, 2])
    a.download_button("⬇️ 下載處理結果 PNG", to_png(result), f"{filename}.png", "image/png",
                      key=f"dl_{filename}", width="stretch")
    b.download_button("⬇️ 下載前後對照 PNG", to_png(side_by_side(compare)), f"{filename}_compare.png",
                      "image/png", key=f"dlc_{filename}", width="stretch")


def show(col, img, title, caption=None):
    col.markdown(f"**{title}**")
    col.image(img, caption=caption, width="stretch")


# 圖表內文字使用英文，避免雲端主機缺少中文字型而出現方框
def kernel_heatmap(kernel):
    fig = Figure(figsize=(4, 4), layout="constrained")
    ax = fig.subplots()
    lim = max(np.abs(kernel).max(), 1e-9)
    im = ax.imshow(kernel, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for (i, j), v in np.ndenumerate(kernel):
        ax.text(j, i, f"{v:.3g}", ha="center", va="center", fontsize=15 if len(kernel) == 3 else 10,
                color="white" if abs(v) > 0.6 * lim else "black")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.75)
    return fig


def histogram_figure(before, after):
    fig = Figure(figsize=(10, 2.8), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, img, title, color in ((axes[0], before, "Before", "#5b6b7a"), (axes[1], after, "After", "#0b7a75")):
        ax.fill_between(np.arange(256), ce.histogram(img), step="mid", color=color)
        ax.set(title=title, xlabel="Intensity", xlim=(0, 255))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Pixels")
    # 以 99% 分位數決定上限，避免單一尖峰把其他分布壓扁
    counts = np.r_[ce.histogram(before), ce.histogram(after)]
    axes[0].set_ylim(0, max(np.percentile(counts, 99) * 1.3, 1))
    return fig


def accumulator_figure(acc, rhos, thetas, peaks):
    fig = Figure(figsize=(5, 5), layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(np.log1p(acc), cmap="inferno", aspect="auto",
                   extent=[0, 180, rhos[-1], rhos[0]])
    if peaks:
        ax.scatter([np.rad2deg(p[1]) for p in peaks], [p[0] for p in peaks], s=70,
                   facecolors="none", edgecolors="#3df5e6", linewidths=1.6)
    ax.set(xlabel=r"$\theta$ (degree)", ylabel=r"$\rho$ (pixel)")
    fig.colorbar(im, ax=ax, label="log(1 + votes)", shrink=0.8)
    return fig


def matrix_html(m, title, fmt="{:.4g}", tint="11,122,117"):
    lim = max(np.abs(m).max(), 1e-9)
    rows = "".join(
        "<tr>" + "".join(
            f'<td style="background:rgba({tint if v >= 0 else "214,84,48"},{0.32 * abs(v) / lim:.2f})">'
            + fmt.format(v) + "</td>" for v in row) + "</tr>" for row in m)
    return f'<div class="mat-title">{title}</div><table class="mat">{rows}</table>'


# ======================================================================
# 模組 1：捲積基礎與單步示範
# ======================================================================
PRESETS = {
    "均值模糊": [[1 / 9] * 3] * 3,
    "恆等（輸出不變）": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
    "Sobel X（垂直邊緣）": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    "Laplacian": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
    "銳化": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
}


def _apply_preset():
    for i, row in enumerate(PRESETS[st.session_state.m1_preset]):
        for j, v in enumerate(row):
            st.session_state[f"m1_w{i}{j}"] = float(round(v, 4))


def _move_window(delta, cols, rows):
    pos = st.session_state.m1_y * cols + st.session_state.m1_x + delta
    pos = min(max(pos, 0), rows * cols - 1)
    st.session_state.m1_y, st.session_state.m1_x = divmod(pos, cols)


def module_convolution(img, panel):
    if "m1_w00" not in st.session_state:
        st.session_state.m1_preset = "均值模糊"
        _apply_preset()
    size = panel.select_slider("掃描解析度（長邊像素數）", [16, 24, 32, 48, 64], 32, key="m1_size",
                               help="縮小影像，讓 3×3 視窗在畫面上清楚可見。")
    stride = panel.slider("步幅 Stride", 1, 3, 1, key="m1_stride")
    scale = size / max(img.shape[:2])
    dims = [max(7, round(n * scale)) for n in img.shape[:2]]
    gray = cv2.resize(ce.to_gray(img), (dims[1], dims[0]), interpolation=cv2.INTER_AREA)
    rows, cols = (ce.output_size(n, 3, 0, stride) for n in gray.shape)

    # 解析度或步幅改變後，舊座標可能超出範圍，先修正再建立滑桿
    st.session_state.m1_x = min(st.session_state.get("m1_x", int(cols * 0.2)), cols - 1)
    st.session_state.m1_y = min(st.session_state.get("m1_y", int(rows * 0.7)), rows - 1)
    panel.slider("視窗座標 x（輸出圖的第幾欄）", 0, cols - 1, key="m1_x")
    panel.slider("視窗座標 y（輸出圖的第幾列）", 0, rows - 1, key="m1_y")
    b1, b2 = panel.columns(2)
    b1.button("◀ 上一步", on_click=_move_window, args=(-1, cols, rows), width="stretch")
    b2.button("下一步 ▶", on_click=_move_window, args=(1, cols, rows), width="stretch")

    panel.selectbox("快速填入權重", list(PRESETS), key="m1_preset", on_change=_apply_preset)
    panel.caption("3×3 權重（可直接手動修改）")
    kernel = np.zeros((3, 3))
    for i in range(3):
        for j, c in enumerate(panel.columns(3)):
            v = c.number_input(f"w{i}{j}", -100.0, 100.0, step=0.1, format="%.4g", key=f"m1_w{i}{j}",
                               label_visibility="collapsed")
            kernel[i, j] = 0.0 if v is None else v
    flip = panel.checkbox("先旋轉 Kernel 180°（數學定義的捲積）", key="m1_flip",
                          help="影像處理與 CNN 通常不旋轉（互相關）；對稱的 Kernel 兩者結果相同。")

    col, row = st.session_state.m1_x, st.session_state.m1_y
    region, weights, products, total = ce.conv_step(gray, kernel, row, col, stride, flip)
    full = ce.to_uint8(ce.convolve(gray, kernel, stride=stride, flip=flip), "Clip")
    value = int(ce.to_uint8(np.array([total]))[0])

    zoom = max(1, 512 // max(gray.shape))
    marked = as_rgb(enlarge(gray)).copy()
    x0, y0 = col * stride * zoom, row * stride * zoom
    cv2.rectangle(marked, (x0, y0), (x0 + 3 * zoom - 1, y0 + 3 * zoom - 1), (255, 60, 40), 3)

    # 尚未掃描到的輸出以淡色表示，呈現逐格填滿的過程
    done = np.arange(rows * cols).reshape(rows, cols) <= row * cols + col
    progress = np.where(done[..., None], as_rgb(full), np.array([226, 234, 238])).astype(np.uint8)
    oz = max(1, 512 // max(full.shape))
    progress = enlarge(progress).copy()
    cv2.rectangle(progress, (col * oz, row * oz), ((col + 1) * oz - 1, (row + 1) * oz - 1), (255, 60, 40), 3)

    c1, c2, c3 = st.columns(3)
    show(c1, marked, "① 原圖與目前視窗", f"輸入 {gray.shape[1]}×{gray.shape[0]}，紅框為正在掃描的 3×3 區域")
    show(c2, progress, "② 掃描過程", f"已完成 {row * cols + col + 1} / {rows * cols} 格")
    show(c3, enlarge(full), "③ 完整輸出", f"輸出 {cols}×{rows}（步幅 {stride}，無 Padding）")

    st.subheader("這一格是怎麼算出來的")
    a, o1, b, o2, c, o3, d = st.columns([3, .5, 3, .5, 3, .5, 2.2])
    a.markdown(matrix_html(region, "像素矩陣", "{:.0f}", "91,107,122"), unsafe_allow_html=True)
    o1.markdown('<div class="op">×</div>', unsafe_allow_html=True)
    b.markdown(matrix_html(weights, "權重矩陣" + ("（已旋轉）" if flip else "")), unsafe_allow_html=True)
    o2.markdown('<div class="op">=</div>', unsafe_allow_html=True)
    c.markdown(matrix_html(products, "逐項乘積", "{:.1f}"), unsafe_allow_html=True)
    o3.markdown('<div class="op">Σ</div>', unsafe_allow_html=True)
    note = f"總和 {total:.2f}" + ("，截斷到 0–255" if not 0 <= total <= 255 else "，四捨五入")
    d.markdown(f'<div class="total">{value}<small>{note}</small></div>', unsafe_allow_html=True)
    terms = " + ".join(f"({p:.0f}×{w:.4g})" for p, w in zip(region.ravel(), weights.ravel()))
    st.code(f"輸出({col}, {row}) = {terms} = {total:.2f}", language=None, wrap_lines=True)
    download_row(enlarge(full), [marked, progress, enlarge(full)], "1_convolution")


# ======================================================================
# 模組 2：影像矩陣邊界與數值處理
# ======================================================================
def module_padding(img, panel):
    mode = panel.radio("邊界填充模式", ce.PADDING_MODES, key="m2_mode",
                       captions=["補 0，外圍變黑", "複製最邊緣的像素", "以邊緣為軸鏡射"])
    name = panel.selectbox("運算 Kernel", ["均值模糊", "Laplacian", "Sobel X"], key="m2_kernel")
    if name == "均值模糊":
        k = panel.slider("Kernel 尺寸 K", 3, 41, 31, step=2, key="m2_k")
        kernel = np.full((k, k), 1 / k ** 2)
    else:
        k = panel.select_slider("Kernel 尺寸 K", [3, 5], 3, key="m2_k_small")
        kernel = ce.get_kernel(name, k)
    pad = panel.slider("填充寬度 P", 0, 60, 15, key="m2_pad", help="P = (K − 1) / 2 時，輸出與輸入同尺寸。")
    method = panel.radio("數值截斷方式", ["Clip", "Abs"], key="m2_method", horizontal=True,
                         format_func={"Clip": "Clip 截斷", "Abs": "絕對值正規化"}.get)

    gray = ce.to_gray(img)
    if min(gray.shape) + 2 * pad < k:
        st.warning("影像加上 Padding 後仍比 Kernel 小，請增加填充寬度或縮小 Kernel。", icon="⚠️")
        return
    padded = ce.pad_image(gray, pad, mode)
    raw = ce.convolve(gray, kernel, pad=pad, mode=mode)
    out = ce.to_uint8(raw, method)

    h, w = gray.shape
    c1, c2, c3 = st.columns(3)
    show(c1, gray, "① 原圖（灰階）", f"{w}×{h}")
    show(c2, padded, f"② {mode} 填充後", f"{padded.shape[1]}×{padded.shape[0]}")
    show(c3, out, "③ 運算結果", f"{out.shape[1]}×{out.shape[0]}")

    st.subheader("矩陣維度變化")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("輸入 N", f"{w}×{h}")
    m2.metric("填充後 N + 2P", f"{padded.shape[1]}×{padded.shape[0]}")
    m3.metric("輸出 N + 2P − K + 1", f"{out.shape[1]}×{out.shape[0]}")
    m4.metric("運算後原始數值範圍", f"{raw.min():.0f} ～ {raw.max():.0f}")
    same = (k - 1) // 2
    if pad == same:
        st.success(f"P = (K − 1) / 2 = {same}，輸出與輸入同尺寸（same convolution）。")
    else:
        st.info(f"目前輸出{'縮小' if pad < same else '放大'}了。若要維持原尺寸，請將 P 設為 (K − 1) / 2 = {same}。")
    outside = np.mean((raw < 0) | (raw > 255)) * 100
    if outside > 0.005:
        st.caption(f"有 {outside:.1f}% 的像素超出 0–255："
                   + ("Clip 會把負值全部變成 0，因此只留下一個方向的變化。" if method == "Clip"
                      else "絕對值正規化保留了正、負兩個方向的變化。"))

    st.subheader("三種填充策略的邊緣差異（左上角放大）")
    crop = max(8, min(2 * pad + 20, *padded.shape))
    zoomed = []
    for c, m in zip(st.columns(3), ce.PADDING_MODES):
        res = ce.to_uint8(ce.convolve(gray, kernel, pad=pad, mode=m), method)[:crop, :crop]
        zoomed.append(cv2.resize(res, (384, 384), interpolation=cv2.INTER_NEAREST))
        show(c, zoomed[-1], m + ("（目前選用）" if m == mode else ""))
    with st.expander("查看填充後的左上角實際數值"):
        n = 4
        p = min(pad, 3)
        corner = ce.pad_image(gray[:32, :32], p, mode)[:p + n, :p + n]
        st.markdown(matrix_html(corner.astype(float), f"{mode}：左側與上方各 {p} 格為填充值", "{:.0f}"),
                    unsafe_allow_html=True)
    download_row(out, [gray, padded, out], "2_padding")


# ======================================================================
# 模組 3：預設 Kernel 濾波器庫
# ======================================================================
KERNEL_NOTES = {
    "均值模糊": "每個鄰居權重相同，能抑制雜訊，但邊緣也會變糊。",
    "高斯模糊": "越靠近中心權重越大，模糊效果比均值自然。",
    "Sobel X": "水平方向的一階微分，凸顯「垂直」邊緣。",
    "Sobel Y": "垂直方向的一階微分，凸顯「水平」邊緣。",
    "Laplacian": "二階微分，各方向邊緣都有反應，對雜訊也最敏感。",
    "銳化": "原圖加上邊緣細節，讓輪廓更清楚。",
}


def module_filters(img, panel):
    name = panel.selectbox("濾波器", ce.KERNEL_NAMES, index=2, key="m3_name")
    size = panel.radio("Kernel 尺寸", [3, 5], format_func=lambda s: f"{s}×{s}", horizontal=True, key="m3_size")
    times = panel.slider("重複套用次數", 1, 5, 1, key="m3_times",
                         help="連續套用同一個濾波器；模糊會越來越明顯。邊緣濾波器固定為 1 次。",
                         disabled=name in ce.SIGNED_KERNELS)
    use_gray = panel.checkbox("以灰階處理", key="m3_gray", disabled=name in ce.SIGNED_KERNELS)
    signed = name in ce.SIGNED_KERNELS
    kernel = ce.get_kernel(name, size)
    src = ce.to_gray(img) if signed or use_gray else img
    out = src
    for _ in range(1 if signed else times):
        out = ce.to_uint8(ce.convolve(out, kernel, pad=size // 2, mode="Reflect"), "Abs" if signed else "Clip")

    st.info(KERNEL_NOTES[name], icon="💡")
    c1, c2, c3 = st.columns(3)
    show(c1, src, "① 原圖")
    c2.markdown("**② Kernel 權重熱力圖**")
    c2.pyplot(kernel_heatmap(kernel), width="stretch")
    c2.caption(f"權重總和 = {kernel.sum():.4g}（{'0：平坦區域輸出為 0' if signed else '1：整體亮度不變'}）")
    show(c3, out, "③ 濾波結果", "取絕對值並正規化到 0–255" if signed else None)

    st.subheader("像素直方圖變化")
    st.pyplot(histogram_figure(src, out), width="stretch")
    g0, g1 = ce.to_gray(src).astype(float), ce.to_gray(out).astype(float)
    m1, m2 = st.columns(2)
    m1.metric("平均亮度", f"{g1.mean():.1f}", f"{g1.mean() - g0.mean():+.1f}", delta_color="off")
    m2.metric("標準差（對比）", f"{g1.std():.1f}", f"{g1.std() - g0.std():+.1f}", delta_color="off")
    download_row(out, [src, out], "3_filter")


# ======================================================================
# 模組 4：霍夫變換直線偵測
# ======================================================================
@st.cache_data(show_spinner=False, max_entries=20)
def cached_accumulator(edges):
    return hl.hough_accumulator(edges)


def module_hough(img, panel):
    low, high = panel.slider("Canny 雙門檻值（低、高）", 0, 400, (50, 150), step=5, key="m4_canny")
    threshold = panel.slider("霍夫投票門檻", 10, 300, 80, step=5, key="m4_vote",
                             help="同一條直線上至少要有多少個邊緣點投票。")
    min_len = panel.slider("最小線段長度", 5, 200, 50, step=5, key="m4_len")
    max_gap = panel.slider("最大間隙", 1, 60, 10, key="m4_gap", help="間隙小於此值的線段會接成一段。")

    edges = hl.canny_edges(img, low, high)
    acc, rhos, thetas = cached_accumulator(edges)
    peaks = hl.find_peaks(acc, rhos, thetas, threshold)
    segments = hl.extract_segments(edges, peaks, min_len, max_gap)
    result = hl.draw_segments(img, segments)

    c1, c2, c3 = st.columns(3)
    show(c1, edges, "① Canny 邊緣圖", f"共 {np.count_nonzero(edges):,} 個邊緣點參與投票")
    c2.markdown("**② (ρ, θ) 參數空間投票**")
    c2.pyplot(accumulator_figure(acc, rhos, thetas, peaks), width="stretch")
    c2.caption("圓圈為超過門檻的峰值，每個峰值對應一條直線")
    show(c3, result, "③ 原圖疊加偵測直線", f"偵測到 {len(segments)} 條線段")

    m1, m2, m3 = st.columns(3)
    m1.metric("最高票數", int(acc.max()))
    m2.metric("峰值（直線）數", f"{len(peaks)}" + ("（已達上限）" if len(peaks) >= 30 else ""))
    m3.metric("線段數", len(segments))
    if not np.any(edges):
        st.warning("沒有偵測到任何邊緣，請降低 Canny 門檻值。", icon="⚠️")
    elif not segments:
        st.warning("沒有符合條件的線段，請降低投票門檻、縮短最小線段長度或加大最大間隙。", icon="⚠️")
    if peaks:
        with st.expander("查看偵測到的直線參數"):
            st.dataframe([{"編號": i + 1, "ρ（像素）": r, "θ（度）": round(float(np.rad2deg(t)), 1), "票數": v}
                          for i, (r, t, v) in enumerate(peaks)], hide_index=True, width="stretch")
    download_row(result, [img, edges, result], "4_hough")


# ======================================================================
# 模組 5：數位浮水印與強健性測試
# ======================================================================
ATTACKS = ["無攻擊", "JPEG 壓縮", "高斯雜訊", "椒鹽雜訊"]


@st.cache_data(show_spinner=False, max_entries=10)
def jpeg_sweep(lsb_img, dct_img, plane):
    """不同 JPEG 品質下，兩種方法的位元錯誤率（%）。"""
    wm = sg.standard_watermark()
    qualities = list(range(10, 101, 10))
    lsb, dct = [], []
    for q in qualities:
        lsb.append(wmk.bit_error_rate(wm, wmk.extract_lsb(wmk.attack_jpeg(lsb_img, q), wm.shape, plane)) * 100)
        dct.append(wmk.bit_error_rate(wm, wmk.extract_dct(wmk.attack_jpeg(dct_img, q), wm.shape)) * 100)
    return qualities, lsb, dct


def sweep_figure(qualities, lsb, dct):
    fig = Figure(figsize=(10, 3), layout="constrained")
    ax = fig.subplots()
    ax.plot(qualities, lsb, "o-", color="#d65430", label="LSB")
    ax.plot(qualities, dct, "s-", color="#0b7a75", label="DCT")
    ax.axhline(50, color="gray", lw=1, ls="--")
    ax.text(100, 51.5, "random guess", color="gray", fontsize=9, ha="right")
    ax.set(xlabel="JPEG quality", ylabel="Bit error rate (%)", ylim=(-3, 65))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="center right")
    return fig


def module_watermark(img, panel):
    method = panel.radio("嵌入模式", ["DCT", "LSB"], key="m5_method",
                         format_func={"DCT": "頻率域 DCT", "LSB": "空間域 LSB"}.get,
                         captions=["藏在 8×8 區塊的中頻係數", "藏在像素的低位元"])
    if method == "DCT":
        alpha = panel.slider("嵌入強度因子 α", 5, 100, 30, step=5, key="m5_alpha",
                             help="越大越耐攻擊，但畫質下降越多。")
        plane = 0
    else:
        alpha = 30
        plane = panel.slider("嵌入強度因子 α（第幾個位元平面）", 1, 5, 1, key="m5_plane",
                             help="1 為最低位元，像素最多只差 1；越高越明顯。") - 1
    attack = panel.selectbox("攻擊測試", ATTACKS, index=1, key="m5_attack")
    if attack == "JPEG 壓縮":
        q = panel.slider("JPEG 品質", 5, 100, 50, step=5, key="m5_q")
    elif attack == "高斯雜訊":
        sigma = panel.slider("雜訊標準差 σ", 1, 50, 15, key="m5_sigma")
    elif attack == "椒鹽雜訊":
        ratio = panel.slider("受損像素比例（%）", 1, 30, 5, key="m5_ratio")

    wm = sg.standard_watermark()
    if wmk.dct_capacity(img) < wm.size:       # 小圖先放大，確保放得下 32×32 浮水印
        s = np.sqrt(wm.size * 64 / (img.shape[0] * img.shape[1])) * 1.05
        dims = [int(np.ceil(n * s / 8)) * 8 for n in img.shape[:2]]
        img = cv2.resize(img, (dims[1], dims[0]), interpolation=cv2.INTER_CUBIC)
        st.info(f"圖片較小，已先放大為 {dims[1]}×{dims[0]} 以容納浮水印。")

    lsb_img, dct_img = wmk.embed_lsb(img, wm, plane), wmk.embed_dct(img, wm, alpha)
    marked = dct_img if method == "DCT" else lsb_img
    if attack == "JPEG 壓縮":
        attacked, label = wmk.attack_jpeg(marked, q), f"JPEG 品質 {q}"
    elif attack == "高斯雜訊":
        attacked, label = wmk.attack_gaussian(marked, sigma), f"高斯雜訊 σ = {sigma}"
    elif attack == "椒鹽雜訊":
        attacked, label = wmk.attack_salt_pepper(marked, ratio / 100), f"椒鹽雜訊 {ratio}%"
    else:
        attacked, label = marked, "未受攻擊"
    extracted = wmk.extract_dct(attacked, wm.shape) if method == "DCT" else wmk.extract_lsb(attacked, wm.shape, plane)
    ber = wmk.bit_error_rate(wm, extracted)

    st.subheader("嵌入：肉眼看得出差別嗎？")
    c1, c2, c3 = st.columns(3)
    diff = wmk.amplified_diff(img, marked)
    show(c1, img, "① 原圖")
    show(c2, marked, "② 嵌入浮水印後", f"PSNR = {wmk.psnr(img, marked):.1f} dB")
    show(c3, diff, "③ 差異放大圖（Diff × 50）", "把看不見的改動放大 50 倍")

    st.subheader("攻擊後還認得出來嗎？")
    c1, c2, c3 = st.columns(3)
    show(c1, attacked, "④ 攻擊後影像", label)
    show(c2, enlarge(wm * 255), "⑤ 原始浮水印", "32×32 二值圖")
    show(c3, enlarge(extracted * 255), "⑥ 萃取出的浮水印", f"位元錯誤率 {ber * 100:.1f}%")

    m1, m2, m3 = st.columns(3)
    m1.metric("嵌入後 PSNR", f"{wmk.psnr(img, marked):.1f} dB", help="一般認為 35 dB 以上肉眼難以察覺。")
    total_psnr = wmk.psnr(img, attacked)
    m2.metric("攻擊後 PSNR", f"{total_psnr:.1f} dB")
    m3.metric("位元錯誤率 BER", f"{ber * 100:.1f}%", help="0% 為完全正確；50% 等同隨機猜測。")
    if ber < 0.05:
        st.success("浮水印存活：萃取結果與原始浮水印幾乎一致。")
    elif ber < 0.25:
        st.warning("浮水印部分受損，但仍可辨識。", icon="⚠️")
    else:
        st.error("浮水印已被破壞，無法辨識。", icon="❌")

    st.subheader("LSB 與 DCT 的 JPEG 耐受度比較")
    st.pyplot(sweep_figure(*jpeg_sweep(lsb_img, dct_img, plane)), width="stretch")
    st.caption(f"以目前影像實測：LSB 使用第 {plane + 1} 位元平面，DCT 使用 α = {alpha}。數值越低越好。")
    download_row(marked, [img, marked, diff, attacked], "5_watermark")


# ======================================================================
# 主流程
# ======================================================================
THEORY = {
    1: r"""把 3×3 的權重矩陣疊在影像上，對應位置相乘後全部加總，就得到輸出圖的一個像素；接著視窗移動一個步幅再算下一格。

$$g(x,y)=\sum_{i=0}^{2}\sum_{j=0}^{2} w(i,j)\,f(xS+j,\;yS+i)$$

步幅 $S$ 越大，輸出越小。""",
    2: r"""Kernel 移到影像邊緣時會「超出」影像，必須先決定外面的像素值。輸出尺寸為 $N+2P-K+1$。

- **Zero**：補 0，模糊後邊緣會出現黑框。
- **Replicate**：複製最邊緣像素，沒有黑框。
- **Reflect**：以邊緣為軸鏡射，亮度變化最連續。

運算結果可能小於 0 或大於 255，需以 **Clip** 或**絕對值正規化**轉回可顯示範圍。""",
    3: r"""權重決定濾波器的功能：

- 權重皆為正、總和為 1 → 模糊（低通）。
- 權重有正有負、總和為 0 → 邊緣偵測（高通）。
- 權重有正有負、總和為 1 → 銳化。

5×5 的作用範圍比 3×3 大，效果也較強。""",
    4: r"""影像中的每個邊緣點 $(x,y)$ 都可能屬於許多直線，讓它對所有角度投票：

$$\rho = x\cos\theta + y\sin\theta$$

一個點在參數空間畫出一條正弦曲線；同一直線上的點，曲線會交於同一格，形成高票的峰值。""",
    5: r"""- **LSB**：直接改寫像素的低位元，幾乎不影響畫質，但 JPEG 壓縮後就會消失。
- **DCT**：把影像切成 8×8 區塊並轉到頻率域，用一對中頻係數的大小關係 $A-B\ge\alpha$ 或 $\le-\alpha$ 記錄 1 或 0，壓縮後仍能保留。

$$\mathrm{PSNR}=10\log_{10}\frac{255^2}{\mathrm{MSE}}$$

萃取時不需要原圖，並以重複嵌入加多數決修正錯誤。""",
}

# 名稱 → (編號, 說明, 函式, 預設範例圖)
MODULES = {
    "1. 捲積基礎與單步示範": (1, "移動 3×3 視窗，看每個輸出像素如何由「像素 × 權重」加總而來。", module_convolution, 1),
    "2. 影像矩陣邊界與數值處理": (2, "比較不同 Padding 在影像邊緣造成的差異，以及矩陣維度如何改變。", module_padding, 0),
    "3. 預設 Kernel 濾波器庫": (3, "切換六種經典濾波器，觀察權重、結果與直方圖的關係。", module_filters, 2),
    "4. 霍夫變換直線偵測": (4, "從邊緣點投票到找出直線，完整呈現三個階段。", module_hough, 2),
    "5. 數位浮水印與強健性測試": (5, "把浮水印藏進影像，再用壓縮與雜訊測試它能否存活。", module_watermark, 0),
}


def pick_image(module_no, default_index):
    """側邊欄影像來源；任何問題都改用範例圖並顯示提示，不讓畫面空白。"""
    source = st.sidebar.radio("影像來源", ["內建範例", "上傳圖片", "攝影機拍照"], horizontal=True, key="source")
    names = list(sg.SAMPLES)
    fallback = load_sample(names[default_index])
    if source == "內建範例":
        return load_sample(st.sidebar.selectbox("範例圖", names, index=default_index, key=f"sample_{module_no}"))
    if source == "上傳圖片":
        file = st.sidebar.file_uploader("選擇 PNG 或 JPG", type=["png", "jpg", "jpeg"], key="upload")
        empty = "尚未上傳圖片，目前先以範例圖示範。請從左側選擇 PNG 或 JPG 檔案。"
    else:
        file = st.sidebar.camera_input("拍一張照片", key="camera")
        empty = "尚未拍照，目前先以範例圖示範。請允許瀏覽器使用攝影機，再按下拍照。"
    if file is None:
        st.info(empty, icon="🖼️")
        return fallback
    try:
        return decode_image(file.getvalue())
    except ValueError as exc:
        st.warning(f"{exc} 目前先以範例圖示範。", icon="⚠️")
        return fallback


def main():
    st.sidebar.title("🔬 影像處理教學平台")
    choice = st.sidebar.selectbox("教學模組", list(MODULES), key="module")
    number, intro, render, default_index = MODULES[choice]
    st.title(choice)
    st.markdown(intro)
    with st.expander("📖 原理說明"):
        st.markdown(THEORY[number])
    img = pick_image(number, default_index)
    st.sidebar.divider()
    st.sidebar.subheader("參數調整")
    try:
        render(img, st.sidebar)
    except Exception as exc:          # 最後防線：顯示提示而非錯誤堆疊
        print(f"[module {number}] {type(exc).__name__}: {exc}")
        st.warning("這組參數無法運算，請調整左側參數或更換圖片後再試。", icon="⚠️")


main()
