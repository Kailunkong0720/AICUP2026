# 執行環境（12/2 產生最終檔的電腦）

| 項目 | 版本 |
|---|---|
| OS | Windows-11-10.0.26200-SP0 |
| Python | 3.13.10 |
| PyTorch | 2.11.0+cu128（CUDA 12.8，cuDNN 91900） |
| GPU | NVIDIA GeForce RTX 5070 Ti（driver 610.88） |
| CPU 執行緒（torch） | 20 |
| numpy | 2.5.2 |
| opencv | 5.0.0 |
| scikit-learn | 1.9.1 |
| shapely | 2.2.0 |
| ultralytics | 8.4.177 |
| torchvision | 0.26.0+cu128 |

## 跨機器重現注意事項

- 第 1–33 步含 YOLO / 四角點 / 彩色修正等 GPU 神經網路推論；11/5 模擬另一台電腦時，非神經網路步驟逐位元相同，神經網路步驟 SHA 不同但結果幾乎相同（F1_TIoU 0.99922 對照）。
- 第 39–40 步方框 CNN（GPU 推論）在本機重跑逐位元相同；不同 GPU / 驅動可能有浮點差異，影響僅限 p ≈ 0.999 門檻附近的極少數命中。
- 第 41、43–50 步（HistGB，random_state=0）與第 52 步（MLP，純 CPU，torch 固定 20 執行緒）為確定性計算；第 52 步改變執行緒數會改變結果。
- 建議：在不同電腦上執行時，若神經網路步驟 SHA 不同，改用打包內附的中間輸出（sq_cnn_hits*.json、各分數檔）繼續後續步驟，最終檔即可逐位元相同。

## 完整套件清單（pip freeze）

```
accelerate==1.15.0
annotated-doc==0.0.5
anyio==4.15.1
bert-score==0.3.13
bitsandbytes==0.50.2
certifi==2026.7.22
charset-normalizer==3.5.2
click==8.5.0
cloudpickle==3.1.2
colorama==0.4.6
contourpy==1.4.0
cycler==0.12.1
filelock==3.32.3
fonttools==4.67.0
fsspec==2026.7.0
h11==0.16.0
hf-xet==1.7.0
httpcore==1.0.9
httpcore2==2.13.1
httpx==0.28.1
httpx2==2.13.1
huggingface_hub==2.2.0
idna==3.20
Jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
markdown-it-py==4.2.0
MarkupSafe==3.0.3
matplotlib==3.11.2
mdurl==0.1.2
mpmath==1.3.0
narwhals==2.27.1
networkx==3.6.1
numpy==2.5.2
nvidia-ml-py==13.615.71
opencv-python==5.0.0.93
packaging==26.3
pandas==3.0.6
peft==0.21.2
pillow==12.3.0
polars==2.0.0
polars-runtime-32==2.0.0
psutil==7.2.2
Pygments==2.21.0
pyparsing==3.3.3
pypdf==6.21.1
python-dateutil==2.9.0.post0
PyYAML==6.0.3
regex==2026.9.29
requests==2.34.2
rich==15.0.0
safetensors==0.8.0
scikit-learn==1.9.1
scipy==1.18.1
setuptools==78.1.0
shapely==2.2.0
shellingham==1.5.4
six==1.17.0
sympy==1.14.0
threadpoolctl==3.7.0
timm==1.0.30
tokenizers==0.23.3
torch==2.11.0+cu128
torchvision==0.26.0+cu128
tqdm==4.70.1
transformers==5.19.0
truststore==0.10.5
typer==0.27.3
typing_extensions==4.16.0
tzdata==2026.5
ultralytics==8.4.177
ultralytics-platform==0.1.88
ultralytics-thop==2.2.2
urllib3==2.8.0
```
