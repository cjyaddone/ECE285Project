"""Build a torch CUDA extension wheel on Windows, working around torch's OEM-codepage decode bug."""
import os, runpy, sys
import torch.utils.cpp_extension as ce
ce.SUBPROCESS_DECODE_ARGS = ('mbcs', 'replace')
pkg = os.path.abspath(sys.argv[1])
os.chdir(pkg)
sys.path.insert(0, pkg)
sys.argv = ['setup.py', 'bdist_wheel', '-d', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'wheels')]
runpy.run_path('setup.py', run_name='__main__')
