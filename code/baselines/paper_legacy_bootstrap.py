"""Windows Conda/Python3.7 DLL bootstrap; does not alter author model code."""
import ctypes
import os
from pathlib import Path
import runpy
import sys

prefix=Path(sys.executable).parent
if os.name=='nt':
    lib=prefix/'Library/bin'
    os.environ['PATH']=str(lib)+os.pathsep+os.environ.get('PATH','')
    # Python3.7's loader can miss these even after conda activation.
    _dlls=[]
    for name in ('libcrypto-1_1-x64.dll','libssl-1_1-x64.dll'):
        dll=lib/name
        if dll.exists():_dlls.append(ctypes.WinDLL(str(dll)))
mode,target=sys.argv[1:3]
sys.argv=[target]+sys.argv[3:]
if mode=='--module':runpy.run_module(target,run_name='__main__',alter_sys=True)
elif mode=='--script':
    sys.path.insert(0,str(Path(target).resolve().parent))
    runpy.run_path(target,run_name='__main__')
else:raise ValueError('Expected --module or --script')
