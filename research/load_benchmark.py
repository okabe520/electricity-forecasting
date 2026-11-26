from pathlib import Path
import os,sys,json,time,shutil
ROOT=Path(os.environ.get('FORECAST_WORKDIR', str(Path(__file__).resolve().parents[1]/'artifacts'))).resolve();sys.path.insert(0,str(ROOT/'python_packages'))
R=ROOT/'forecast/author_protocol_reproduction/load_matched_arrays';R.mkdir(parents=True,exist_ok=True)
os.environ['MPLCONFIGDIR']=str(R/'mpl_cache')
os.environ['OMP_NUM_THREADS']='4';os.environ['MKL_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
import numpy as np
import pandas as pd
import h5py
from scipy.special import expit
from threadpoolctl import threadpool_limits
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor,early_stopping,log_evaluation
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
threadpool_limits(4)
A=ROOT/'forecast/author_protocol_reproduction/cluster2022_author'
protocol={'source':'Author anonymous repository linked in SETN2022 paper; actual downloaded X/Y npy and hyp_arch1.h5',
 'identical_inputs':'Every fitted model receives only information derived from the same author X arrays16features24steps; no local raw targets,forecast references,additional weather or extra history.',
 'split':'Author701train days,365validation days,365test days,24targets/day;2015-16/2017/2018 as author notebook.',
 'training':'Train701 days only. Validation365days selects family/configuration and iteration count. No refit on validation; matches released global checkpoint training stage.',
 'benchmark':'Released LSTM-HP checkpoint replayed exactly from weights with NumPy LSTM equations; expected author notebookMAPE6.35741%.',
 'reference':'Paper CL-time-LSTM-R MAPE5.88% is a reported scalar, listed separately from paired checkpoint replay. Cluster model reconstruction recorded separately.',
 'candidate_budget':'CatBoost depth6/8,level and week-profile residual; LightGBM leaves31;max1500iterations;2017earlystop100;Ridgealpha1.',
 'selection_metric':'validation MAPE, matching paper model selection focus',
 'scale':'Use author normalized Y directly; MWconversion41015 follows author evaluation notebook and is checked against raw targets.',
 'seed':42,'locked_before_fit':True}
(R/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');shutil.copy2(__file__,R/'run.py')
data={n:np.load(A/'Spain_Data'/(n+'.npy'),allow_pickle=False) for n in ['X_train','X_val','X_test','Y_train','Y_val','Y_test']}
def metrics(y,p):
 err=y-p;return {'mae_normalized':float(np.mean(abs(err))),'mae_MW':float(np.mean(abs(err))*41015),'rmse_normalized':float(np.sqrt(np.mean(err**2))),'rmse_MW':float(np.sqrt(np.mean(err**2))*41015),'mape_pct':float(np.mean(abs(err/y))*100)}

def replay(x):
 # Whitelisted standard LSTM/Dense inference, no notebook execution or custom object deserialization.
 with h5py.File(A/'Spain_Models/hyp_arch1.h5') as f:
  conf=json.loads(f.attrs['model_config'])
  for layer in conf['config']['layers']:
   kind=layer['class_name'];c=layer['config']
   if kind=='LSTM':
    assert c['activation']=='linear' and c['recurrent_activation']=='sigmoid'
    group=f['model_weights'][c['name']][c['name']];cell=group[next(iter(group))];W=cell['kernel:0'][...];U=cell['recurrent_kernel:0'][...];b=cell['bias:0'][...];u=c['units'];h=np.zeros((len(x),u),dtype=np.float64);state=h.copy();seq=[]
    pre=x@W+b
    for t in range(x.shape[1]):
     z=pre[:,t]+h@U;i,forget,g,o=np.split(z,4,axis=1);state=expit(forget)*state+expit(i)*g;h=expit(o)*state;seq.append(h.copy())
    x=np.stack(seq,axis=1) if c['return_sequences'] else h
   elif kind=='Dense':
    assert c['activation']=='linear';group=f['model_weights'][c['name']][c['name']];x=x@group['kernel:0'][...]+group['bias:0'][...]
   else:assert kind in ['InputLayer','Dropout']
 return x

basepred=replay(data['X_test']);base_metric=metrics(data['Y_test'],basepred);np.save(R/'author_checkpoint_test_predictions.npy',basepred)
print('AUTHOR_CHECKPOINT',json.dumps(base_metric),flush=True)
assert abs(base_metric['mape_pct']-6.35741)<.001,base_metric
(R/'checkpoint_replay.json').write_text(json.dumps({'metrics':base_metric,'published_notebook_mape_pct':6.35741,'match_tolerance_percentage_points':.001,'matched':True},indent=2),encoding='utf-8')

def design(x,shape=False):
 days,steps,nfeat=x.shape;assert steps==24 and nfeat==16
 # Output position is inherent to the same24-step author sequence.
 h=np.tile(np.arange(24),days);per=x.reshape(-1,16);actual=x[:,:,0];week=x[:,:,1];other=x[:,:,2:5]
 context=np.concatenate([actual,week,other.reshape(days,-1)],axis=1)
 out=np.column_stack([per,h,np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24),np.repeat(context,24,axis=0)])
 if shape:
  level=week.reshape(-1)
  out[:,:5]-=level[:,None]
  out[:,19:]-=level[:,None]
  out=np.column_stack([out,level,np.repeat(actual.mean(axis=1)-week.mean(axis=1),24)])
 return out,week.reshape(-1)

designs={k:design(data['X_'+k]) for k in ['train','val','test']};shapes={k:design(data['X_'+k],True) for k in designs}
configs=[('cat_level_d6',False,'cat',6),('cat_week_residual_d6',True,'cat',6),('cat_week_residual_d8',True,'cat',8),('lgb_week_residual',True,'lgb',31),('ridge_flat',False,'ridge',1)]
rows=[];fitted={}
for name,residual,family,size in configs:
 yy=data['Y_train'].reshape(-1);yv=data['Y_val'].reshape(-1);start=time.time()
 if family=='ridge':
  model=make_pipeline(StandardScaler(),Ridge(alpha=1));model.fit(data['X_train'].reshape(701,-1),data['Y_train']);pred=model.predict(data['X_val'].reshape(365,-1));it=0
 else:
  dd=shapes if residual else designs;Xt,bt=dd['train'];Xv,bv=dd['val'];yt=yy-bt if residual else yy;targetv=yv-bv if residual else yv
  if family=='cat':
   model=CatBoostRegressor(iterations=1500,depth=size,learning_rate=.04,loss_function='RMSE',eval_metric='MAPE',random_seed=42,thread_count=4,allow_writing_files=False,verbose=False)
   # MAPE on normalized residuals differs from MAPE of original levels; select by true-level validation after fit.
   # Use RMSE early stopping for residual models and retain the explicit true-level selection metric.
   model.set_params(eval_metric='RMSE')
   model.fit(Xt,yt,eval_set=(Xv,targetv),early_stopping_rounds=100);it=model.tree_count_
  else:
   model=LGBMRegressor(n_estimators=1500,num_leaves=31,learning_rate=.04,objective='regression_l1',min_child_samples=40,reg_lambda=.0001,n_jobs=4,random_state=42,verbosity=-1)
   model.fit(Xt,yt,eval_set=[(Xv,targetv)],eval_metric='l1',callbacks=[early_stopping(100,verbose=False),log_evaluation(0)]);it=model.best_iteration_
  pred=(model.predict(Xv)+(bv if residual else 0)).reshape(365,24)
 row={'model':name,'split':'author_validation',**metrics(data['Y_val'],pred),'iterations':it,'seconds':time.time()-start};rows.append(row);fitted[name]=(model,residual,family);print(json.dumps(row),flush=True);pd.DataFrame(rows).to_csv(R/'metrics.csv',index=False)
winner=min(rows,key=lambda r:r['mape_pct'])['model'];(R/'selection.json').write_text(json.dumps({'winner':winner,'validation':rows},indent=2),encoding='utf-8')
rows.append({'model':'author_LSTM_HP_checkpoint','split':'author_test',**base_metric})
for name,(model,residual,family) in fitted.items():
 if family=='ridge':pred=model.predict(data['X_test'].reshape(365,-1))
 else:
  Xt,bt=(shapes if residual else designs)['test'];pred=(model.predict(Xt)+(bt if residual else 0)).reshape(365,24)
 np.save(R/(name+'_test_predictions.npy'),pred);row={'model':name,'split':'author_test',**metrics(data['Y_test'],pred),'selected_on_validation':name==winner};rows.append(row);print(json.dumps(row),flush=True)
 if name==winner:
  selected=pred;import joblib;joblib.dump(model,R/(name+'.joblib'))
pd.DataFrame(rows).to_csv(R/'metrics.csv',index=False)
yt=data['Y_test'];daily_gain=np.mean(abs(yt-basepred)-abs(yt-selected),axis=1);rng=np.random.default_rng(7);boot=[]
for _ in range(2000):
 starts=rng.integers(0,len(daily_gain)-7+1,size=53);v=np.concatenate([daily_gain[i:i+7] for i in starts])[:365];boot.append(v.mean())
result={'selected':winner,'checkpoint':base_metric,'ours':metrics(yt,selected),'mae_gain_MW_95CI':(np.quantile(boot,[.025,.975])*41015).tolist(),'mae_gain_pct':100*(1-np.mean(abs(yt-selected))/np.mean(abs(yt-basepred))),'test_days':365,'same_inputs':True,'no_extra_history':True,'no_validation_refit':True}
(R/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('MATCHED_AUTHOR_ARRAY_BENCHMARK_COMPLETE',json.dumps(result),flush=True)
