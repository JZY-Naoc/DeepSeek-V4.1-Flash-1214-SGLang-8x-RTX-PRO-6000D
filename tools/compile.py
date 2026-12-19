"""Compile the production specialization, validate it and re-pin the generated copy."""
import sys,subprocess,hashlib,os,shutil,sysconfig,tempfile,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
tree=Path(sys.argv[1]).resolve()
py=tree/'python'/'sglang'
profile=(tree/'.archive-profile').read_text().strip()
pin=py/'srt/layers/quantization/session1216_mx2.py'
meta=json.loads((root/'source.json').read_text())
assert hashlib.sha256(pin.read_bytes()).hexdigest()==meta['profiles'][profile][str(pin.relative_to(tree))]
if profile == 'stream-topk':
    from build_stream import build
    build(tree)
lib=pin.with_name('libsession1216_mx2.so')
assert not lib.exists()
# Native SGLang wheel components are not stored in the archive.
wheel=Path(sysconfig.get_paths()['purelib'])/'sglang'
assert wheel.is_dir() and wheel.resolve()!=py.resolve()
for so in wheel.rglob('*.so'):
    target=py/so.relative_to(wheel)
    target.parent.mkdir(exist_ok=True,parents=True)
    if not target.exists():target.symlink_to(so.resolve())
cuda=Path(os.environ.get('CUDA_HOME',wheel.parent/'nvidia/cu13'))
nvcc=cuda/'bin/nvcc'
flags=[str(nvcc),'-O3','-std=c++17','-gencode=arch=compute_120a,code=sm_120a','-lineinfo']
with tempfile.TemporaryDirectory()as work:
    for name in ('accel.cu','sanity.cu'):shutil.copyfile(root/'native'/name,Path(work)/name)
    subprocess.run(flags+['-Xcompiler=-fPIC','-shared','-Xptxas=-v','accel.cu','-o','accel.so'],cwd=work,check=True)
    subprocess.run(flags+['sanity.cu','-o','sanity'],cwd=work,check=True)
    subprocess.run(['./sanity'],cwd=work,check=True)
    if len(sys.argv)>2:
        subprocess.run([sys.executable,str(root/'tools/check_native.py'),str(Path(sys.argv[2]).resolve()),str(Path(work)/'accel.so')],check=True)
    old='2a3f0b4bd780f4738a09230bfef844a2acc58fcb4deafefaa96ce45c9175a008'
    new=hashlib.sha256((Path(work)/'accel.so').read_bytes()).hexdigest()
    assert pin.read_text().count(old)==1
    shutil.copyfile(Path(work)/'accel.so',lib)
    pin.write_text(pin.read_text().replace(old,new))
    print('local native SHA256',new)
