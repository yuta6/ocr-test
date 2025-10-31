"""
DeepSeek-OCR テストスクリプト

機能テスト:
1. 解像度モード (Tiny/Small/Base/Large/Gundam)
2. プロンプトタイプ (Free OCR / Markdown / Grounding)
3. クロップモード
4. PDF処理
"""

import time
from pathlib import Path
from transformers import AutoModel, AutoTokenizer
import torch
import fitz 

# ============================================================
# 設定
# ============================================================

INPUT_DIR = Path("../input")
OUTPUT_DIR = Path("output")
PDF_FILES = ["l0.pdf", "olmocr.pdf"]

# DeepSeek-OCRの解像度設定
RESOLUTION_MODES = {
    "Tiny":   {"base_size": 512,  "image_size": 512,  "crop_mode": False},
    "Small":  {"base_size": 640,  "image_size": 640,  "crop_mode": False},
    "Base":   {"base_size": 1024, "image_size": 1024, "crop_mode": False},
    "Large":  {"base_size": 1280, "image_size": 1280, "crop_mode": False},
    "Gundam": {"base_size": 1024, "image_size": 640,  "crop_mode": True},  #推奨
}

# プロンプトタイプ
PROMPT_TYPES = {
    # シンプルな文字起こし（レイアウトなし）
    "free_ocr": "<image>\nFree OCR.",
    # 文書構造を保持したMarkdown変換
    "markdown": "<image>\n<|grounding|>Convert the document to markdown.",
    # OCR（groundingを利用して位置や構造も考慮）
    "grounding": "<image>\n<|grounding|>OCR this image.",
    # 図表やグラフを解析
    "figures": "<image>\nParse the figure.",
    # 一般的な画像説明（内容を詳しく描写）
    "general": "<image>\nDescribe this image in detail.",
    # 特定の要素（refで指定）を画像内から探す
    "rec": "<image>\nLocate <|ref|>xxxx<|/ref|> in the image",
}

# ============================================================
# モデル初期化
# ============================================================
def load_model():
    """DeepSeek-OCRモデルを読み込む"""
    print("DeepSeek-OCRモデルを読み込んでいます...")
    
    model_name = 'deepseek-ai/DeepSeek-OCR'
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )
    
    model = AutoModel.from_pretrained(
        model_name,
        #_attn_implementation='flash_attention_2',
        trust_remote_code=True,
        use_safetensors=True
    )
    
    model = model.eval().cuda().to(torch.bfloat16)
    
    print("✓ モデル読み込み完了\n")
    return model, tokenizer


# ============================================================
# PDF処理の事前処理
# ============================================================
def pdf_to_images(pdf_path: Path, output_dir: Path, dpi: int = 200):
    """PyMuPDFを使ってPDFを画像に変換"""
    print(f"PDFを画像に変換中: {pdf_path.name}")

    output_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    image_paths = []

    for i, page in enumerate(doc, start=1):
        # DPI調整：PyMuPDFはデフォルト72dpiベース
        zoom = dpi / 72
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        image_path = output_dir / f"page_{i:03d}.png"
        pix.save(image_path)
        image_paths.append(image_path)

    print(f"✓ {len(image_paths)}ページを変換しました\n")
    return image_paths


# ============================================================
# OCR実行 outputディレクトリー生成
# ============================================================
def run_ocr(model, tokenizer, image_path, prompt, config, output_dir):
    """
    OCRを実行
    
    Args:
        model: DeepSeek-OCRモデル
        tokenizer: トークナイザー
        image_path: 画像パス
        prompt: プロンプト
        config: 解像度設定 (base_size, image_size, crop_mode)
        output_dir: 出力先
    
    Returns:
        tuple: (結果テキスト, 処理時間)
    """
    start_time = time.time()
    
    result = model.infer(
        tokenizer,
        prompt=prompt,
        image_file=str(image_path),
        output_path=str(output_dir),
        base_size=config["base_size"],
        image_size=config["image_size"],
        crop_mode=config["crop_mode"],
        test_compress=True,
        save_results=True
    )    
    processing_time = time.time() - start_time
    
    return result, processing_time


# ============================================================
# メイン処理
# ============================================================
def main():
    model, tokenizer = load_model()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = INPUT_DIR / PDF_FILES[0]
    image_paths = pdf_to_images(pdf_path, OUTPUT_DIR / Path("./raw_images"))
    
            
    for page_num, image_path in enumerate(image_paths):  # 最初の3ページのみ処理
        # 出力ディレクトリ設定
        page_dir = OUTPUT_DIR / f"page_{page_num+1:03d}"
        page_dir.mkdir(parents=True, exist_ok=True)
        
        # OCR 実行
        result_text, proc_time = run_ocr(
            model,
            tokenizer,
            image_path,
            PROMPT_TYPES["markdown"],
            RESOLUTION_MODES["Gundam"],
            page_dir,
        )

        mmd_path = page_dir / "result.mmd"
        md_path = page_dir / "result.md"
        md_path.write_text(mmd_path.read_text(encoding="utf-8"), encoding="utf-8")
        mmd_path.unlink()
        print(f"結果: {result_text} 時間: {proc_time:.2f}秒")
    
    print("\nすべての処理が完了しました！")

if __name__ == "__main__":
    main()