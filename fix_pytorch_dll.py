"""
Diagnostic and fix script for PyTorch DLL loading issues on Windows
"""
import sys
import os

print("PyTorch DLL Fix Diagnostic Script")
print("=" * 50)

# Check Python version
print(f"Python version: {sys.version}")

# Check if we can import torch
print("\nAttempting to import torch...")
try:
    import torch
    print(f"✓ PyTorch version: {torch.__version__}")
    print("✓ PyTorch loaded successfully!")
    sys.exit(0)
except OSError as e:
    if "DLL" in str(e) or "c10.dll" in str(e):
        print("✗ DLL loading error detected!")
        print("\nThis is a common Windows issue. Solutions:")
        print("\n1. Install Visual C++ Redistributables:")
        print("   Download and install: https://aka.ms/vs/17/release/vc_redist.x64.exe")
        print("\n2. Restart your computer after installing")
        print("\n3. Try reinstalling PyTorch:")
        print("   pip uninstall torch torchvision -y")
        print("   pip install torch torchvision")
        print("\n4. Alternative: Use CPU-only version:")
        print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
        sys.exit(1)
    else:
        raise
except Exception as e:
    print(f"✗ Error: {e}")
    sys.exit(1)

