
# OCR精度比較検証用リポジトリ

LLMベースのOCRライブラリーの精度をローカルで比較する。
Windows 11+ Cuda 13.0 で動作する前提で書かれている。
ローカル比較検証用OCRモデル一覧。

| モデル名                     | 概要                                            | リンク                                                                                                           |
| ------------------------ | --------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| **DeepSeek-OCR**         | DeepSeekによるLLMベースOCRモデル。多言語対応、高精度文字認識。        | 🔗 [https://huggingface.co/deepseek-ai/DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR)         |
| **PaddleOCR-VL-0.9B**    | PaddlePaddleチームのVision-Language OCRモデル。軽量で高速。 | 🔗 [https://huggingface.co/PaddlePaddle/PaddleOCR-VL](https://huggingface.co/PaddlePaddle/PaddleOCR-VL)       |
| **LightOnOCR-1B-1025**   | LightOn社の1BパラメータOCRモデル。高精度レイアウト理解に対応。         | 🔗 [https://huggingface.co/lightonai/LightOnOCR-1B-1025](https://huggingface.co/lightonai/LightOnOCR-1B-1025) |
| **olmOCR-2-7B-1025-FP8** | AllenAIの大規模OCRモデル。7Bパラメータ、FP8量子化版でGPU効率良好。    | 🔗 [https://huggingface.co/allenai/olmOCR-2-7B-1025-FP8](https://huggingface.co/allenai/olmOCR-2-7B-1025-FP8) |

## 環境構築方法

Windows 11環境でCuda 13.0とuvが入っていれば
```powershell
uv sync
```
で環境構築が終わる。


## モデルごとに実装

モデルごとに共通のインターフェースなどは今回は実装しない。
それぞれのモデル固有の機能を共通インターフェースにしてしまうと活かせないからである。
- DeepSeek: 独自の視覚トークン圧縮
- PaddleOCR: NaViT動的解像度エンコーダ
- LightOnOCR: Pixtral ViT + Qwen3
- olmOCR: Qwen2.5-VL + RL訓練
モデルごとに専用スクリプト + テストスイートを作りましょう：
