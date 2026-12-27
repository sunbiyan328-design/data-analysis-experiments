"""Supplementary reproducible experiment: identical data, fixed epoch budget."""
import json, platform
from pathlib import Path
import titanic as m
import numpy as np, pandas as pd, matplotlib.pyplot as plt, sklearn
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,roc_auc_score,log_loss
out=Path(__file__).parent
X=m.X_train; y=m.y
x=np.column_stack([np.ones(len(y)),StandardScaler().fit_transform(X)])
results={}
for method in ['BGD','SGD','Mini-batch GD']:
    w,l=m.gradient_descent(x,y,method=method,epochs=250,learning_rate=.2,batch_size=32,alpha=.01,seed=42)
    results[method]={'initial_loss':float(l[0]),'final_loss':float(l[-1]),'train_accuracy':float(np.mean((m.sigmoid(x@w)>=.5)==y))}
    plt.plot(range(len(l)),l,label=method)
plt.xlabel('Epoch');plt.ylabel('Regularized training loss');plt.legend();plt.tight_layout();plt.savefig(out/'gd_curves.png',dpi=180);plt.close()
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
configs={'baseline':(list(X),.1,.4),'submission2':([c for c in X if c not in m.configs['submission2']['drop']],.03,.48),'reserve3':(m.configs['reserve3']['features'],.3,.45)}
for name,(cols,C,threshold) in configs.items():
    p=np.zeros(len(y))
    for tr,va in cv.split(X,y):
        fit=m.train.iloc[tr].reset_index(drop=True); val=m.train.iloc[va].reset_index(drop=True)
        _,a=m.clean_and_engineer(fit,fit);_,b=m.clean_and_engineer(val,fit)
        s=StandardScaler();a=s.fit_transform(a[cols]);b=s.transform(b[cols])
        model=LogisticRegression(C=C,max_iter=2000,random_state=42).fit(a,y[tr]);p[va]=model.predict_proba(b)[:,1]
    results[name]={'accuracy':float(accuracy_score(y,p>=threshold)),'auc':float(roc_auc_score(y,p)),'logloss':float(log_loss(y,p))}
results['environment']={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__}
(out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results,indent=2))
