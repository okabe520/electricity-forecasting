from pathlib import Path
import os,json,requests
root=Path(os.environ.get('FORECAST_WORKDIR',str(Path(__file__).resolve().parents[1]/'artifacts'))).resolve()
target=root/'forecast/author_protocol_reproduction/cluster2022_author'
base='https://anonymous.4open.science/api/repo/Short-term-Load-Forecasting-with-LSTM-7870/file/'
names=['Spain_Data/'+n+'.npy' for n in ['X_train','X_val','X_test','Y_train','Y_val','Y_test']]+['Spain_Models/hyp_arch1.h5','Notebooks/Spain_Final_Training_after_clustering.ipynb']
for name in names:
 p=target/name;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():
  response=requests.get(base+name,timeout=180);response.raise_for_status();p.write_bytes(response.content)
 if name.endswith('.npy'):
  import numpy as np
  np.load(p,allow_pickle=False)
 if name.endswith('.ipynb'):
  notebook=json.loads(p.read_text(encoding='utf-8'));code='\n\n'.join(''.join(c['source']) for c in notebook['cells'] if c.get('cell_type')=='code');p.with_suffix('.code.txt').write_text(code,encoding='utf-8')
 print('Ready:',name)
