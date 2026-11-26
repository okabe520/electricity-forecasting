from pathlib import Path
import os,sys,json,time,shutil,ast
ROOT=Path(os.environ.get('FORECAST_WORKDIR', str(Path(__file__).resolve().parents[1]/'artifacts'))).resolve();R=ROOT/'forecast/author_protocol_reproduction/load_native_cluster';R.mkdir(parents=True,exist_ok=True)
os.environ['TF_CPP_MIN_LOG_LEVEL']='2';os.environ['OMP_NUM_THREADS']='4';os.environ['TF_NUM_INTRAOP_THREADS']='4';os.environ['TF_NUM_INTEROP_THREADS']='2';os.environ['MPLCONFIGDIR']=str(R/'mpl_cache')
os.environ['KERAS_HOME']=str(R/'keras_cache')
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense,Dropout,LSTM
tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(2)
A=ROOT/'forecast/author_protocol_reproduction/cluster2022_author';D=A/'Spain_Data'
protocol={'method':'Authors create_model1/2/3 functions extracted unchanged from Spain_Final_Training_after_clustering notebook, standard TensorFlow/Keras layers only',
 'clusters':[[12,13,14,15,16,17,18,21],[0,1,2,3,4,5,6,22,23],[7,8,9,10,11,19,20]],
 'data':'Author released full X_train701days,X_val365days,X_test365days; take specified cluster positions from the exact same full arrays; Y matches these positions.',
 'epoch_counts':[100,220,70],'batch_sizes':[26,26,15],'seed':7,'seed_method':'keras.utils.set_random_seed controls Python,NumPy andTensorFlow together for Keras3; deterministic ops enabled',
 'training_scope':'701training days only;2017 validation monitored but no early stopping, no model selection using test; fixed final epoch as native source. No refit on validation.',
 'version':'Native source defines tanh3-layer200/200/200 forcluster1,2-layer250/200 forcluster2,2-layer200/200 forcluster3. This code version is recorded independently from reported paper scalars.',
 'reason_for_rebuild':'Released repository includes only global checkpoint. Cluster-specific released arrays differ in grouping from paper; build paper/native residual clusters consistently from author full arrays.',
 'locked_before_training':True}
(R/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8');shutil.copy2(__file__,R/'run.py')
source=(A/'Notebooks/Spain_Final_Training_after_clustering.code.txt').read_text(encoding='utf-8');source='\n'.join(x for x in source.splitlines() if not x.lstrip().startswith('%'))
parsed=ast.parse(source);functions=[x for x in parsed.body if isinstance(x,ast.FunctionDef) and x.name in ['create_model1','create_model2','create_model3']]
assert len(functions)==3
code=ast.Module(body=functions,type_ignores=[])
# Only the three inspected model constructors are evaluated, never the notebook's file writes/training/plots.
exec(compile(code,'author_model_constructors','exec'),globals())
(R/'author_model_constructors.py').write_text('\n\n'.join(ast.unparse(x) for x in functions),encoding='utf-8')
data={n:np.load(D/(n+'.npy'),allow_pickle=False).astype(np.float32) for n in ['X_train','X_val','X_test','Y_train','Y_val','Y_test']}
pred=np.zeros_like(data['Y_test']);valpred=np.zeros_like(data['Y_val']);trainlog=[]
class Progress(keras.callbacks.Callback):
 def __init__(self,k):self.k=k;self.start=time.time()
 def on_epoch_end(self,epoch,logs=None):
  row={'cluster':self.k,'epoch':epoch+1,**{k:float(v) for k,v in logs.items()},'elapsed_seconds':time.time()-self.start};trainlog.append(row)
  (R/'training_progress.json').write_text(json.dumps(row),encoding='utf-8')
  if epoch==0 or (epoch+1)%10==0:print('TRAIN',json.dumps(row),flush=True)
for k,(hours,epochs,batch) in enumerate(zip(protocol['clusters'],protocol['epoch_counts'],protocol['batch_sizes']),1):
 keras.backend.clear_session();keras.utils.set_random_seed(7);tf.config.experimental.enable_op_determinism()
 X=data['X_train'][:,hours,:];Y=data['Y_train'][:,hours];V=data['X_val'][:,hours,:];VY=data['Y_val'][:,hours]
 m=globals()['create_model'+str(k)](X,len(hours),batch)
 m.fit(X,Y,epochs=epochs,batch_size=batch,shuffle=False,validation_data=(V,VY),verbose=0,callbacks=[Progress(k)])
 pred[:,hours]=m.predict(data['X_test'][:,hours,:],verbose=0);valpred[:,hours]=m.predict(V,verbose=0)
 m.save(R/('cluster'+str(k)+'.keras'));np.save(R/'test_predictions_partial.npy',pred)
 (R/'training_history.json').write_text(json.dumps(trainlog),encoding='utf-8')
def metric(y,p):return {'mae_normalized':float(np.mean(abs(y-p))),'mae_MW':float(np.mean(abs(y-p))*41015),'rmse_normalized':float(np.sqrt(np.mean((y-p)**2))),'rmse_MW':float(np.sqrt(np.mean((y-p)**2))*41015),'mape_pct':float(np.mean(abs((y-p)/y))*100)}
result={'model':'native_author_residual_cluster_LSTM','test':metric(data['Y_test'],pred),'validation':metric(data['Y_val'],valpred),'train_days':701,'test_days':365,'native_source_constructors':True,'same_full_author_arrays':True,'test_used_for_selection':False}
np.save(R/'test_predictions.npy',pred);np.save(R/'validation_predictions.npy',valpred);(R/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('NATIVE_AUTHOR_CLUSTER_COMPLETE',json.dumps(result),flush=True)
