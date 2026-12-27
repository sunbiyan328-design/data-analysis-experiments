"""Validate checkpoint predictions against the original 1000 held-out samples."""
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
y=np.load(p/'data/学生包/train_y.npy')
target=y[np.random.default_rng(42).permutation(len(y))[:1000]]
a=np.load(p/'adaptive_exact_val.npy').reshape(-1,96)
b=np.load(p/'nn_val.npy').reshape(-1,96)
c=np.load(p/'res_nn_val.npy').reshape(-1,96)
for name,v in [('adaptive',a),('nn',b),('residual',c),('blend',.1*a+.4*b+.5*c)]:
    print(name,'MAE',np.mean(np.abs(v-target)))
