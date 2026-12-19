"""Reconstruct a clean, non-Git source directory from the pinned Git object."""
from pathlib import Path
import argparse, hashlib, json, subprocess, tarfile, tempfile, ast
ROOT=Path(__file__).resolve().parent
meta=json.loads((ROOT/'source.json').read_text())
chains={'k':['k'],'h':['k','h'],'managed':['k','h','managed'],'mm-prefix':['k','h','managed','mm-prefix'],'dual':['k','h','dual'],'night':['k','h','dual','night']}
chains['stream-topk'] = [*chains['mm-prefix'], 'stream-topk']
def restore(tag,src,dest):
    src,dest=Path(src).resolve(),Path(dest).resolve()
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    with tempfile.TemporaryFile() as f:
        subprocess.run(['git','-C',str(src),'archive','--format=tar',meta['upstream']],check=True,stdout=f)
        f.seek(0)
        with tarfile.open(fileobj=f,mode='r:')as t:t.extractall(dest,filter='data')
    for item in chains[tag]:
        subprocess.run(['git','apply','--no-index','--whitespace=nowarn',str(ROOT/'patches'/(item+'.patch'))],check=True,cwd=dest)
    for name,h in meta['profiles'][tag].items():
        raw=(dest/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=h:raise ValueError(name)
        ast.parse(raw,filename=name)
    (dest/'.archive-profile').write_text(tag+'\n')
    print(tag,'verified',len(meta['profiles'][tag]),'paths')
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('profile',choices=chains)
    a.add_argument('upstream_git_repo')
    a.add_argument('new_directory')
    args=a.parse_args();restore(args.profile,args.upstream_git_repo,args.new_directory)
