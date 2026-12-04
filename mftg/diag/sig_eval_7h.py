"""sig_eval.py on 7 in-sample half-years (2024H1 left out), for members that have no 2024H1 prediction (e2e/dSH).

Usage: pixi run python -W ignore mftg/diag/sig_eval_7h.py NAME=m1+m2+... [NAME=...] --out DIR     (arguments as sig_eval.py)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sig_eval

sig_eval.IS_BLOCKS = [b for b in sig_eval.IS_BLOCKS if b != '2024H1']
if __name__ == '__main__':
    sig_eval.main()
