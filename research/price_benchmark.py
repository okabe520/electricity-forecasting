from pathlib import Path
import os,sys,json,time,shutil
ROOT=Path(os.environ.get('FORECAST_WORKDIR', str(Path(__file__).resolve().parents[1]/'artifacts'))).resolve();sys.path.insert(0,str(ROOT/'python_packages'))
R=ROOT/'forecast/author_protocol_reproduction/price_strict_exante';R.mkdir(parents=True,exist_ok=True);os.environ['MPLCONFIGDIR']=str(R/'mpl_cache')
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
protocol={'paper':'10.1515/ijeeps-2026-0275; strict ex ante forecast-aware Experiment C,27 predictors',
 'author_split':'23664train4176validation6960test;80%development split85/15 then20%test',
 'recovered_mask':'Raw load lag1,24,168 and price rolling std168 shift1 yield34800 complete rows. Renewable share uses zero when total generation0, retaining missing-generation rows with zero aggregates.',
 'validated_alignment':'Operator benchmark on recovered testset MAE8.604380747 RMSE11.497751369 matches paper8.604/11.498; exact start2018-03-16 17:00UTC, end2018-12-31 22:00UTC.',
 'features':'9calendar+8price_memory+3load_lags+3renewable_share_lags+4publishedforecastfields=27; excludes same-hour realized system/weather values',
 'availability':'Same published forecast-input assumption as author; raw dataset has no archival issue timestamps',
 'two_model_families':'CatBoost level reconstruction of author strongest family vs CatBoost predicting change from latest observed price using algebraic relative features from exactly the same27inputs',
 'uniform_budget':'Each arm depths6/8/10,max1500trees,learning_rate.05,RMSEloss; earlystop100 on validation. Choose by validationRMSE,then refit on27840development rows with chosen tree_count and evaluate6960test rows.',
 'reported_author_strict_C':{'mae':1.461,'rmse':1.970},
 'reproduction_scope':'Author features, sample counts, temporal boundaries and reference metric alignment reconstructed. Original hyperparameter config/checkpoint not published in accessible source; baseline and proposed receive identical explicit budget.',
 'seed':42,'locked_before_fits':True}
(R/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');shutil.copy2(__file__,R/'run.py')
d=pd.read_csv(Path(os.environ.get('SPAIN_ENERGY_CSV', str(Path(__file__).resolve().parents[1]/'data/energy_dataset.csv'))));d['time']=pd.to_datetime(d.time,utc=True);d=d.set_index('time').sort_index();idx=d.index;price=d['price actual'];X=pd.DataFrame(index=idx)
X['dow']=idx.dayofweek;X['doy']=idx.dayofyear;X['hour']=idx.hour;X['month']=idx.month;X['weekend']=(idx.dayofweek>=5).astype(int)
for c,p in [('hour',24),('doy',365.25)]:X[c+'_sin']=np.sin(2*np.pi*X[c]/p);X[c+'_cos']=np.cos(2*np.pi*X[c]/p)
for lag in [1,2,3,24,48,168]:X['price_lag'+str(lag)]=price.shift(lag)
for w in [24,168]:X['volatility'+str(w)]=price.shift(1).rolling(w).std()
for lag in [1,24,168]:X['load_lag'+str(lag)]=d['total load actual'].shift(lag)
gen=[c for c in d if c.startswith('generation') and 'consumption' not in c and d[c].notna().any()]
ren=[c for c in gen if any(v in c for v in ['biomass','geothermal','hydro run','hydro water','marine','other renewable','solar','wind'])]
total=d[gen].sum(axis=1);share=(d[ren].sum(axis=1)/total.replace(0,np.nan)).fillna(0)
for lag in [1,24,168]:X['renewable_lag'+str(lag)]=share.shift(lag)
for c in ['price day ahead','total load forecast','forecast solar day ahead','forecast wind onshore day ahead']:X[c]=d[c]
assert X.shape[1]==27
mask=X.notna().all(axis=1)&price.notna();X=X[mask];y=price[mask];assert len(X)==34800
tr=np.arange(23664);va=np.arange(23664,27840);dev=np.arange(27840);te=np.arange(27840,34800)
reference=X['price day ahead'].iloc[te];alignment={'n_total':len(X),'train':len(tr),'validation':len(va),'test':len(te),'test_start':str(X.index[te[0]]),'test_end':str(X.index[te[-1]]),'reference_mae':float(mean_absolute_error(y.iloc[te],reference)),'reference_rmse':float(np.sqrt(mean_squared_error(y.iloc[te],reference))),'reference_r2':float(r2_score(y.iloc[te],reference))}
assert round(alignment['reference_mae'],3)==8.604 and round(alignment['reference_rmse'],3)==11.498
(R/'sample_alignment.json').write_text(json.dumps(alignment,indent=2),encoding='utf-8');pd.Series(X.index.astype(str)).to_csv(R/'processed_timestamps.csv',index=False)
Z=X.copy();anchor=X['price_lag1']
for c in X:
 if c.startswith('price_lag') and c!='price_lag1' or c=='price day ahead':Z[c]=X[c]-anchor
 if c.startswith('load_lag') and c!='load_lag1' or c=='total load forecast':Z[c]=X[c]-X['load_lag1']
 if c.startswith('renewable_lag') and c!='renewable_lag1':Z[c]=X[c]-X['renewable_lag1']
assert Z.shape==X.shape
rows=[];best={};preds=pd.DataFrame({'actual':y.iloc[te],'reference':reference})
def metric(yt,p):return {'mae':float(mean_absolute_error(yt,p)),'rmse':float(np.sqrt(mean_squared_error(yt,p))),'mape_pct':float(np.mean(abs((yt-p)/yt))*100),'r2':float(r2_score(yt,p))}
for arm,F in [('author_CatBoost_level',X),('relative_change_CatBoost',Z)]:
 yy=y-anchor if arm.startswith('relative') else y
 for depth in [6,8,10]:
  start=time.time();m=CatBoostRegressor(iterations=1500,depth=depth,learning_rate=.05,loss_function='RMSE',eval_metric='RMSE',random_seed=42,thread_count=4,allow_writing_files=False,verbose=False)
  m.fit(F.iloc[tr],yy.iloc[tr],eval_set=(F.iloc[va],yy.iloc[va]),early_stopping_rounds=100);p=m.predict(F.iloc[va])+(anchor.iloc[va].to_numpy() if arm.startswith('relative') else 0)
  row={'arm':arm,'depth':depth,'trees':m.tree_count_,'split':'author_validation',**metric(y.iloc[va],p),'seconds':time.time()-start};rows.append(row);print(json.dumps(row),flush=True);pd.DataFrame(rows).to_csv(R/'metrics.csv',index=False)
  if arm not in best or row['rmse']<best[arm]['rmse']:best[arm]=row
(R/'selection.json').write_text(json.dumps(best,indent=2),encoding='utf-8')
for arm,F in [('author_CatBoost_level',X),('relative_change_CatBoost',Z)]:
 b=best[arm];yy=y-anchor if arm.startswith('relative') else y
 m=CatBoostRegressor(iterations=b['trees'],depth=b['depth'],learning_rate=.05,loss_function='RMSE',random_seed=42,thread_count=4,allow_writing_files=False,verbose=False);m.fit(F.iloc[dev],yy.iloc[dev]);p=m.predict(F.iloc[te])+(anchor.iloc[te].to_numpy() if arm.startswith('relative') else 0);preds[arm]=p
 row={'arm':arm,'depth':b['depth'],'trees':b['trees'],'split':'author_test',**metric(y.iloc[te],p)};rows.append(row);m.save_model(str(R/(arm+'.cbm')));print(json.dumps(row),flush=True);pd.DataFrame(rows).to_csv(R/'metrics.csv',index=False);preds.to_csv(R/'test_predictions.csv')
diff=abs(preds.actual-preds.author_CatBoost_level)-abs(preds.actual-preds.relative_change_CatBoost);rng=np.random.default_rng(7);block=168;n=len(diff);v=diff.to_numpy();boot=[]
for _ in range(2000):
 starts=rng.integers(0,n-block+1,size=int(np.ceil(n/block)));sample=np.concatenate([v[s:s+block] for s in starts])[:n];boot.append(sample.mean())
result={'author_reconstruction':metric(preds.actual,preds.author_CatBoost_level),'proposed':metric(preds.actual,preds.relative_change_CatBoost),'mae_improvement_pct':100*(1-abs(preds.actual-preds.relative_change_CatBoost).mean()/abs(preds.actual-preds.author_CatBoost_level).mean()),'paired_7day_block_MAE_gain_95CI':np.quantile(boot,[.025,.975]).tolist(),'alignment':alignment,'same27input_information':True,'uniform_tuning_budget':True}
(R/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('PRICE_AUTHOR_PROTOCOL_COMPLETE',json.dumps(result),flush=True)
