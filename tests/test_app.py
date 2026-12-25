"""介面煙霧測試：逐一走過五個模組與各種參數極端值，確認不會出錯。"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FAIL = "這組參數無法運算"


def run(module):
    at = AppTest.from_file(str(ROOT / "Image_processing.py"), default_timeout=60).run()
    options = at.selectbox(key="module").options
    return at.selectbox(key="module").select(options[module]).run()


def check(at):
    assert not at.exception
    assert not any(FAIL in w.value for w in at.warning)
    return at


@pytest.mark.parametrize("module", range(5))
def test_defaults_and_all_samples(module):
    at = check(run(module))
    for option in at.selectbox(key=f"sample_{module + 1}").options:
        check(at.selectbox(key=f"sample_{module + 1}").select(option).run())


@pytest.mark.parametrize("module", range(5))
def test_slider_extremes(module):
    at = check(run(module))
    if module == 2:      # 邊緣濾波器會停用「重複套用次數」，先換成模糊
        at = check(at.selectbox(key="m3_name").select("高斯模糊").run())
    for key in [s.key for s in at.slider]:
        s = at.slider(key=key)
        for v in ([(s.min, s.min), (s.max, s.max)] if key == "m4_canny" else [s.min, s.max]):
            check(at.slider(key=key).set_value(v).run())


@pytest.mark.parametrize("module", range(5))
def test_choices(module):
    at = check(run(module))
    for kind in ("selectbox", "radio"):
        for key in [w.key for w in getattr(at, kind) if w.key.startswith("m") and w.key != "module"]:
            for i in range(len(getattr(at, kind)(key=key).options)):
                w = getattr(at, kind)(key=key)
                check(w.set_value(w.options[i] if kind == "selectbox" else _radio_values(key)[i]).run())


def _radio_values(key):
    return {"m2_mode": ["Zero", "Replicate", "Reflect"], "m2_method": ["Clip", "Abs"],
            "m3_size": [3, 5], "m5_method": ["DCT", "LSB"]}[key]


def test_step_buttons_and_stride_change():
    at = check(run(0))
    x = at.slider(key="m1_x").value
    at.button[1].click().run()
    assert at.slider(key="m1_x").value == x + 1
    at.slider(key="m1_x").set_value(at.slider(key="m1_x").max).run()
    check(at.slider(key="m1_stride").set_value(3).run())      # 座標會自動縮回範圍內


def _png(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return b.getvalue()


@pytest.mark.parametrize("shape", [(20, 20, 3), (40, 300), (64, 64, 4), (1200, 900, 3), (17, 512, 3)])
def test_uploads(shape):
    data = _png(np.random.default_rng(0).integers(0, 255, shape, dtype=np.uint8))
    for module in range(5):
        at = run(module)
        at = at.radio(key="source").set_value("上傳圖片").run()
        assert any("尚未上傳" in i.value for i in at.info)
        check(at.file_uploader(key="upload").upload("t.png", data, "image/png").run())


@pytest.mark.parametrize("data", [b"not an image", b"", _png(np.zeros((4, 4), np.uint8)),
                                  _png(np.zeros((50, 50, 3), np.uint8))[:60]])
def test_bad_uploads_show_friendly_warning(data):
    at = run(2).radio(key="source").set_value("上傳圖片").run()
    at = check(at.file_uploader(key="upload").upload("bad.png", data, "image/png").run())
    assert any("範例圖示範" in w.value for w in at.warning)
