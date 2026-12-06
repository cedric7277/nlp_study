import os
os.environ.setdefault("KMP


import argparse
import importlib
import sys
import time
from pathlib import Path


HERE     = Path(__file__).
PROJ     = HERE.parent
DATA_DIR = PROJ / "data" /
EXP_OUT  = HERE / "outputs
SRC_DIR  = PROJ / "src"


sys.path.insert(0, str(SRC




def patch_paths(mod):
    mod.DATA_DIR   = DATA_
    mod.OUTPUT_DIR = EXP_O
    mod.CKPT_DIR   = EXP_O
    mod.LOG_DIR    = EXP_O




def run(label, module_name
    print(f"\n{'='*60}\n[{
    t0 = time.time()
    sys.argv = [module_nam
    if module_name in sys.
        mod = importlib.re
    else:
        mod = importlib.im
    patch_paths(mod)
    mod.main()
    print(f"\n[{label}] 完




def main():
    parser = argparse.Argu
    parser.add_argument("-
    parser.add_argument("-
    parser.add_argument("-
    parser.add_argument("-
                        ch
    args = parser.parse_ar


    common = ["--epochs", 
              "--batch_siz
              "--num_hidde


    overall_t0 = time.time


    if "cosine" not in arg
        run("BiEncoder Cos
            extra_argv=com


    if "triplet" not in ar
        run("BiEncoder Tri
            extra_argv=com


    if "cross" not in args
        run("CrossEncoder"
            extra_argv=com


    print(f"\n全部完成，总




if __name__ == "__main__":
    main()

