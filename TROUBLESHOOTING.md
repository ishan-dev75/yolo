# Troubleshooting Guide

## PyTorch DLL Loading Error on Windows

If you encounter this error:
```
OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed. 
Error loading "c10.dll" or one of its dependencies.
```

### Solution 1: Install Visual C++ Redistributables (Recommended)

1. Download Visual C++ Redistributables:
   - **Direct link**: https://aka.ms/vs/17/release/vc_redist.x64.exe
   - Or search for "Visual C++ Redistributable 2015-2022"

2. Install the redistributables

3. **Restart your computer**

4. Try running the script again

### Solution 2: Reinstall PyTorch

```bash
# Activate virtual environment
source venv/Scripts/activate  # Git Bash
# or
venv\Scripts\activate  # CMD

# Uninstall and reinstall
pip uninstall torch torchvision -y
pip install torch torchvision
```

### Solution 3: Use CPU-only PyTorch (if GPU not needed)

```bash
pip uninstall torch torchvision -y
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Solution 4: Check for Conflicting Processes

1. Close all Python processes and terminals
2. Restart your terminal/IDE
3. Try again

### Solution 5: Create Fresh Virtual Environment

If nothing works, create a fresh environment:

```bash
# Remove old venv
rm -rf venv

# Create new venv
python -m venv venv

# Activate
source venv/Scripts/activate  # Git Bash
# or
venv\Scripts\activate  # CMD

# Install dependencies
pip install -r requirements.txt
```

## Run Diagnostic Script

To check if PyTorch loads correctly:

```bash
python fix_pytorch_dll.py
```

