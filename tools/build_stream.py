"""Build the four auxiliary SM120 libraries for the stream-topk profile."""
import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile

KERNELS = {
    "merged": ("km_merged", ["merge"]),
    "index": ("km_pages", ["to_pages", "block_max"]),
    "bound": ("libkm_topk", ["stream_topk"]),
    "block": ("libkm_block", ["max8"]),
}


def build(tree):
    tree = Path(tree).resolve()
    if (tree / ".archive-profile").read_text().strip() != "stream-topk":
        raise ValueError("requires the stream-topk profile")
    target = tree / "python/sglang/srt"
    root = Path(__file__).resolve().parents[1]
    cuda = Path(os.environ.get("CUDA_HOME", Path(sysconfig.get_paths()["purelib"]) / "nvidia/cu13"))
    flags = [str(cuda / "bin/nvcc"), "-O3", "-std=c++17",
             "-gencode=arch=compute_120a,code=sm_120a", "-Xcompiler=-fPIC", "-shared"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "src").mkdir()
        for source, (name, symbols) in KERNELS.items():
            filename = "src/" + source + ".cu"
            shutil.copyfile(root / "native/stream" / (source + ".cu"), work / filename)
            out = work / (name + ".so")
            subprocess.run([*flags, filename, "-o", out.name], cwd=work, check=True)
            library = ctypes.CDLL(str(out))
            for symbol in symbols:
                getattr(library, symbol)
            print(name, hashlib.sha256(out.read_bytes()).hexdigest())
        for name, _ in KERNELS.values():
            filename = name + ".so"
            dest = target / filename
            if dest.is_symlink():
                raise ValueError("unexpected link in output directory")
            shutil.copyfile(work / filename, dest)


if __name__ == "__main__":
    build(sys.argv[1])
