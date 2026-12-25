"""核心演算法單元測試：以 OpenCV / NumPy 的結果交叉驗證手刻實作。"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import conv_engine as ce, hough_lines as hl, sample_generator as sg, watermark as wmk

SAMPLES = {k: f() for k, f in sg.SAMPLES.items()}
GRAY = ce.to_gray(SAMPLES["風景（漸層與紋理）"])


def test_samples():
    assert len(SAMPLES) == 4
    for img in SAMPLES.values():
        assert img.shape == (512, 512, 3) and img.dtype == np.uint8
    assert set(np.unique(sg.standard_watermark())) == {0, 1}


@pytest.mark.parametrize("mode,np_mode", [("Zero", "constant"), ("Replicate", "edge"), ("Reflect", "reflect")])
@pytest.mark.parametrize("p", [0, 1, 7, 40])
def test_padding_matches_numpy(mode, np_mode, p):
    assert np.array_equal(ce.pad_image(GRAY, p, mode), np.pad(GRAY, p, mode=np_mode))
    small = GRAY[:5, :7]
    assert np.array_equal(ce.pad_image(small, p, mode), np.pad(small, p, mode=np_mode))


@pytest.mark.parametrize("name", ce.KERNEL_NAMES)
@pytest.mark.parametrize("size", [3, 5])
def test_filters_match_opencv(name, size):
    k = ce.get_kernel(name, size)
    ours = ce.convolve(GRAY, k, pad=size // 2, mode="Reflect")
    ref = cv2.filter2D(GRAY.astype(np.float64), cv2.CV_64F, k, borderType=cv2.BORDER_REFLECT_101)
    assert np.allclose(ours, ref)
    assert np.isclose(k.sum(), 0 if name in ce.SIGNED_KERNELS else 1)


@pytest.mark.parametrize("ksize", [3, 5])
def test_sobel_matches_opencv(ksize):
    ref = cv2.getDerivKernels(1, 0, ksize)
    assert np.allclose(ce.get_kernel("Sobel X", ksize), np.outer(ref[1], ref[0]))


@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("flip", [False, True])
def test_step_agrees_with_full_convolution(stride, flip):
    k = np.array([[1, 2, 0], [0, -1, 3], [4, 0, -2]], float)
    img = GRAY[:32, :29]
    full = ce.convolve(img, k, stride=stride, flip=flip)
    assert full.shape == (ce.output_size(32, 3, 0, stride), ce.output_size(29, 3, 0, stride))
    for r, c in ((0, 0), (3, 5), (full.shape[0] - 1, full.shape[1] - 1)):
        assert np.isclose(ce.conv_step(img, k, r, c, stride, flip)[3], full[r, c])


def test_uint8_conversion():
    raw = np.array([-100.0, 50, 200, 400])
    assert ce.to_uint8(raw, "Clip").tolist() == [0, 50, 200, 255]
    assert ce.to_uint8(raw, "Abs").tolist() == [64, 32, 128, 255]
    assert ce.to_uint8(np.zeros(3), "Abs").tolist() == [0, 0, 0]


def test_hough_finds_known_line():
    edges = np.zeros((200, 200), np.uint8)
    edges[60, 20:180] = 255
    edges[60, 90:110] = 0                     # 20 像素缺口
    acc, rhos, thetas = hl.hough_accumulator(edges)
    peaks = hl.find_peaks(acc, rhos, thetas, 100)
    assert peaks[0][0] == 60 and np.isclose(np.rad2deg(peaks[0][1]), 90) and peaks[0][2] == 140
    assert acc.sum() == 140 * 180
    assert len(hl.extract_segments(edges, peaks[:1], 30, 5)) == 2     # 缺口大於 max_gap → 兩段
    joined = hl.extract_segments(edges, peaks[:1], 30, 25)            # 缺口可跨越 → 一段
    assert len(joined) == 1 and {joined[0][0][0], joined[0][1][0]} == {20, 179}
    assert hl.extract_segments(edges, peaks[:1], 300, 25) == []


def test_hough_accumulator_matches_opencv():
    edges = hl.canny_edges(SAMPLES["道路（直線結構）"], 50, 150)
    acc, rhos, thetas = hl.hough_accumulator(edges)
    best = hl.find_peaks(acc, rhos, thetas, 60)[0]
    ref = cv2.HoughLinesWithAccumulator(edges, 1, np.pi / 180, 60).reshape(-1, 3)[0]
    assert abs(best[2] - ref[2]) <= 3
    assert len(hl.find_peaks(acc, rhos, thetas, 60)) >= 4


def test_hough_blank_image():
    acc, rhos, thetas = hl.hough_accumulator(np.zeros((50, 50), np.uint8))
    assert hl.find_peaks(acc, rhos, thetas, 1) == []


@pytest.mark.parametrize("name", list(SAMPLES))
def test_watermark(name):
    img, wm = SAMPLES[name], sg.standard_watermark()
    lsb = wmk.embed_lsb(img, wm)
    assert np.array_equal(wmk.extract_lsb(lsb, wm.shape), wm) and wmk.psnr(img, lsb) > 50
    assert wmk.bit_error_rate(wm, wmk.extract_lsb(wmk.attack_jpeg(lsb, 50), wm.shape)) > 0.2
    dct = wmk.embed_dct(img, wm, 30)
    assert wmk.bit_error_rate(wm, wmk.extract_dct(dct, wm.shape)) < 0.01
    assert wmk.psnr(img, dct) > 33
    assert wmk.bit_error_rate(wm, wmk.extract_dct(wmk.attack_jpeg(dct, 50), wm.shape)) < 0.05


def test_metrics_and_errors():
    a = np.zeros((8, 8, 3), np.uint8)
    assert wmk.psnr(a, a) == float("inf")
    assert np.isclose(wmk.psnr(a, a + 1), 48.13, atol=0.01)
    with pytest.raises(ValueError):
        wmk.embed_dct(a, sg.standard_watermark())
