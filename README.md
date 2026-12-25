# 影像處理教學模擬平台（Image_processing）

免安裝、用瀏覽器就能操作的互動式數位影像處理教學平台。設計理念參考教學軟體 VCDemo：參數即時調整、中間過程視覺化、處理前後並排對照。

**▶ 線上執行：** https://image-processing-teaching-joe060806.streamlit.app

**📄 說明與操作文件：** [PDF](docs/Image_processing_manual.pdf)

## 五大模組

| 模組 | 可調參數 | 觀察重點 |
| --- | --- | --- |
| 1. 捲積基礎與單步示範 | 視窗座標、步幅、3×3 權重、Kernel 旋轉 | 像素矩陣 × 權重矩陣 = 輸出值的完整計算式 |
| 2. 影像矩陣邊界與數值處理 | 填充模式與寬度、Kernel 尺寸、截斷方式 | 三種 Padding 的邊緣差異、矩陣維度變化 |
| 3. 預設 Kernel 濾波器庫 | 六種濾波器、3×3 / 5×5、套用次數 | 權重熱力圖、直方圖變化 |
| 4. 霍夫變換直線偵測 | Canny 雙門檻、投票門檻、最小長度、最大間隙 | 邊緣圖 → (ρ, θ) 投票 → 偵測直線 |
| 5. 數位浮水印與強健性測試 | LSB / DCT、強度 α、JPEG 與雜訊攻擊 | Diff × 50、PSNR、攻擊後的位元錯誤率 |

- 影像來源：4 張程式產生的範例圖、上傳 PNG / JPG、攝影機拍照
- 每個模組都能下載處理結果與前後對照 PNG
- 檔案毀損、尺寸過小或參數不合理時，會顯示提示並改用範例圖

## 在自己的電腦執行

需要 Python 3.10 以上。

```bash
pip install -r requirements.txt
streamlit run Image_processing.py
```

## 專案結構

```
Image_processing/
├── Image_processing.py      主程式：介面、模組切換、防呆與下載
├── requirements.txt         套件清單
├── .streamlit/config.toml   介面主題
├── core/                    演算法核心（不含介面程式碼）
│   ├── sample_generator.py  範例圖與標準浮水印產生器
│   ├── conv_engine.py       手刻 Padding、捲積與 Kernel 庫
│   ├── hough_lines.py       手刻霍夫累加器、峰值與線段擷取
│   └── watermark.py         LSB、手刻 8×8 DCT 浮水印與攻擊模擬
└── tests/                   單元測試與介面測試
```

## 測試

```bash
pip install pytest
pytest
```

核心演算法會與 OpenCV、NumPy 的結果交叉比對；介面測試會走過五個模組的參數極端值與異常檔案。
