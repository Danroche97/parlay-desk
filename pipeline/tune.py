"""Try model settings on past seasons and print how close each gets to the
results, next to the closing line. The settings that win go into model.CONFIG.

  python3 pipeline/tune.py
"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest  # noqa: E402


def score(bt):
    bt = bt.dropna(subset=["total_line", "spread_line"])
    return dict(
        n=len(bt),
        margin=float(np.abs(bt.margin - bt.proj_margin).mean()),
        total=float(np.abs(bt.total - bt.proj_total).mean()),
        margin_line=float(np.abs(bt.margin - bt.spread_line).mean()),
        total_line=float(np.abs(bt.total - bt.total_line).mean()),
        # how far the model is from the line: closer = more "competitive"
        gap_margin=float(np.abs(bt.proj_margin - bt.spread_line).mean()),
        gap_total=float(np.abs(bt.proj_total - bt.total_line).mean()),
    )


def show(name, s):
    print(f"{name:42s} margin {s['margin']:.2f} (line {s['margin_line']:.2f})  total {s['total']:.2f} "
          f"(line {s['total_line']:.2f})  gap to line {s['gap_margin']:.2f}/{s['gap_total']:.2f}")


def main():
    data = backtest.load()
    base = dict(use_qb=False, use_rest=False)
    show("old model", score(backtest.run(cfg=base, data=data)))
    for name, cfg in [("+ QB ratings", dict(use_rest=False)), ("+ rest/travel", dict(use_qb=False)), ("+ both", {})]:
        show(name, score(backtest.run(cfg=cfg, data=data)))
    print("\nRecency (does hot/cold form matter for teams?):")
    for hl in (3, 5, 8, 12, 20):
        show(f"half-life {hl} weeks", score(backtest.run(cfg=dict(half_life=hl), data=data)))
    print("\nGrid:")
    res = []
    for hl, rd, es, rq in itertools.product((5, 8, 12), (2, 4, 8), (0.4, 0.6, 0.8), (1.5, 4)):
        cfg = dict(half_life=hl, ridge=rd, epa_share=es, ridge_qb=rq)
        s = score(backtest.run(cfg=cfg, data=data))
        res.append((s["margin"] + s["total"], cfg, s))
    res.sort(key=lambda x: x[0])
    for _, cfg, s in res[:6]:
        show(str(cfg), s)


if __name__ == "__main__":
    main()
