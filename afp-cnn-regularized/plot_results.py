import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('--results-dir', required=True, type=Path)
a = p.parse_args()
r = a.results_dir
out = r / 'plots'
out.mkdir(exist_ok=True)
h = pd.read_csv(r / 'history.csv')
c = pd.read_csv(r / 'per_class_metrics.csv')
m = pd.read_csv(r / 'confusion_matrix.csv', header=None).to_numpy()
labels = c.atomic_number.astype(str).tolist()

def save(name):
    plt.tight_layout()
    plt.savefig(out / (name + '.png'), dpi=200, bbox_inches='tight')
    plt.close()

for columns, ylabel, name in [(['train_loss','val_loss'], 'Loss', 'loss'), (['val_accuracy'], 'Accuracy', 'validation_accuracy'), (['val_macro_f1'], 'Macro F1', 'validation_macro_f1')]:
    plt.figure(figsize=(8,5))
    for col in columns:
        plt.plot(h.epoch, h[col], label=col.replace('_',' ').title())
    plt.xlabel('Epoch'); plt.ylabel(ylabel); plt.title(ylabel + ' over epochs'); plt.legend(); plt.grid(alpha=.25)
    save(name)

plt.figure(figsize=(11,5))
plt.bar(labels, c.f1)
plt.xlabel('Atomic number'); plt.ylabel('F1'); plt.title('Test F1 by element'); plt.ylim(0,1)
plt.xticks(rotation=90); save('per_element_f1')

plt.figure(figsize=(12,6))
x = np.arange(len(c))
plt.bar(x-.2,c.precision,.4,label='Precision'); plt.bar(x+.2,c.recall,.4,label='Recall')
plt.xticks(x,labels,rotation=90); plt.xlabel('Atomic number'); plt.ylim(0,1); plt.legend(); plt.title('Test precision and recall by element'); save('per_element_precision_recall')

for normalized in [False, True]:
    matrix = m if not normalized else np.divide(m,m.sum(axis=1,keepdims=True),out=np.zeros_like(m,dtype=float),where=m.sum(axis=1,keepdims=True)!=0)
    plt.figure(figsize=(11,10)); plt.imshow(matrix, cmap='Blues', aspect='equal', **({'vmin':0,'vmax':1} if normalized else {})); plt.colorbar(label='Fraction of true class' if normalized else 'Count')
    plt.xticks(range(len(labels)),labels,rotation=90); plt.yticks(range(len(labels)),labels); plt.xlabel('Predicted atomic number'); plt.ylabel('True atomic number'); plt.title('Confusion matrix' + (' (row-normalized)' if normalized else ''))
    save('confusion_matrix_normalized' if normalized else 'confusion_matrix')
print(f'Plots saved to {out}')
