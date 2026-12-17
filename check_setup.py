"""Quick check before the long run: libraries, CPU/RAM/disk, dataset layout."""
import os, sys, shutil, platform
print("Python", sys.version.split()[0], "|", platform.platform())
ok = True
for m in ["torch", "torchvision", "art", "shap", "sklearn", "scipy", "pandas", "matplotlib", "PIL", "tabulate"]:
    try:
        mod = __import__(m); print(f"  [ok] {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        ok = False; print(f"  [MISSING] {m}: {e}")
import torch
print("CPU threads:", torch.get_num_threads(), "| CUDA GPU:", torch.cuda.is_available())
try:
    import psutil; print(f"RAM: {psutil.virtual_memory().total/2**30:.1f} GB")
except ImportError:
    pass
free = shutil.disk_usage(os.getcwd()).free / 2**30
print(f"Free disk here: {free:.1f} GB", "(need >= 15 GB)" if free < 15 else "")
if len(sys.argv) > 1:
    root = sys.argv[1]
    for sub in ["VisDrone2019-DET-train", "VisDrone2019-DET-val"]:
        seq = os.path.join(root, sub, "images"); ann = os.path.join(root, sub, "annotations")
        n = len(os.listdir(seq)) if os.path.isdir(seq) else 0
        a = len(os.listdir(ann)) if os.path.isdir(ann) else 0
        print(f"  {sub}: {n} images, {a} annotation files", "[ok]" if n and n == a else "[CHECK FOLDER]")
        ok &= bool(n and n == a)
print("READY" if ok else "FIX THE ITEMS ABOVE")
