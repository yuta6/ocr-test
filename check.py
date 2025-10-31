"""
PyTorchとCUDA（nvcc）の連携確認スクリプト
DeepSeek-OCR実行前の環境チェック用
"""

import sys

def check_pytorch_cuda():
    print("=" * 70)
    print("PyTorch & CUDA 連携チェック")
    print("=" * 70)
    
    # 1. PyTorchのインポート確認
    try:
        import torch
        print(f"✓ PyTorch インストール済み: {torch.__version__}")
    except ImportError:
        print("✗ PyTorch がインストールされていません")
        print("  インストール: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        return False
    
    print("\n" + "-" * 70)
    print("CUDA 利用可否チェック")
    print("-" * 70)
    
    # 2. CUDA利用可能か確認
    cuda_available = torch.cuda.is_available()
    print(f"CUDA available: {cuda_available}")
    
    if not cuda_available:
        print("\n⚠️  CUDAが利用できません")
        print("考えられる原因:")
        print("  1. PyTorchがCPU版でインストールされている")
        print("  2. NVIDIAドライバがインストールされていない")
        print("  3. CUDAがインストールされていない")
        print("\n確認コマンド:")
        print("  nvidia-smi  # GPUとドライバの確認")
        print("  nvcc --version  # CUDA Toolkitの確認")
        return False
    
    # 3. CUDA詳細情報
    print(f"\n✓ CUDA Version (PyTorch): {torch.version.cuda}")
    print(f"✓ cuDNN Version: {torch.backends.cudnn.version()}")
    print(f"✓ cuDNN Enabled: {torch.backends.cudnn.enabled}")
    
    # 4. GPU情報
    print("\n" + "-" * 70)
    print("GPU 情報")
    print("-" * 70)
    gpu_count = torch.cuda.device_count()
    print(f"利用可能なGPU数: {gpu_count}")
    
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Compute Capability: {props.major}.{props.minor}")
        print(f"  Total Memory: {props.total_memory / 1e9:.2f} GB")
        print(f"  Multi Processors: {props.multi_processor_count}")
    
    # 5. CUDA演算テスト
    print("\n" + "-" * 70)
    print("CUDA 演算テスト")
    print("-" * 70)
    
    try:
        # 簡単な行列演算
        x = torch.rand(1000, 1000).cuda()
        y = torch.rand(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print(f"✓ 行列演算テスト成功 (device: {z.device})")
        
        # メモリ使用状況
        print(f"✓ GPU Memory Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        print(f"✓ GPU Memory Cached: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
        
    except Exception as e:
        print(f"✗ CUDA演算テストエラー: {e}")
        return False
    
    # 6. bfloat16サポート確認（DeepSeek-OCRで使用）
    print("\n" + "-" * 70)
    print("bfloat16 サポート確認")
    print("-" * 70)
    
    if hasattr(torch.cuda, 'is_bf16_supported'):
        bf16_supported = torch.cuda.is_bf16_supported()
        print(f"bfloat16 サポート: {bf16_supported}")
        if not bf16_supported:
            print("⚠️  bfloat16がサポートされていません（古いGPUの可能性）")
    else:
        print("bfloat16サポートの確認不可（PyTorchバージョンが古い可能性）")
    
    # 7. Flash Attention確認
    print("\n" + "-" * 70)
    print("Flash Attention 確認")
    print("-" * 70)
    
    try:
        from flash_attn import flash_attn_func
        print("✓ flash-attn インストール済み")
    except ImportError:
        print("✗ flash-attn がインストールされていません")
        print("  DeepSeek-OCRでは flash_attention_2 が必要です")
        print("  インストール: pip install flash-attn --no-build-isolation")
    
    # 8. 必要なライブラリ確認
    print("\n" + "-" * 70)
    print("DeepSeek-OCR 必要ライブラリ確認")
    print("-" * 70)
    
    required_libs = [
        'transformers',
        'accelerate',
        'safetensors',
        'PIL',
    ]
    
    for lib in required_libs:
        try:
            if lib == 'PIL':
                import PIL
                print(f"✓ Pillow: {PIL.__version__}")
            else:
                module = __import__(lib)
                version = getattr(module, '__version__', 'unknown')
                print(f"✓ {lib}: {version}")
        except ImportError:
            print(f"✗ {lib} がインストールされていません")
    
    print("\n" + "=" * 70)
    print("✓ 環境チェック完了！")
    print("=" * 70)
    
    return True


if __name__ == "__main__":
    success = check_pytorch_cuda()
    sys.exit(0 if success else 1)