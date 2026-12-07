import argparse
from ml_core import train
p=argparse.ArgumentParser();p.add_argument('--demo',action='store_true',help='Use generated demo data if UCI CSV is unavailable');args=p.parse_args()
results=train(demo=args.demo)
print('Source:',results['dataset'])
for k,v in results['scores'].items():print(f"{k:21} F1={v['f1']:.3f} Recall={v['recall']:.3f} ROC-AUC={v['roc_auc']:.3f}")
