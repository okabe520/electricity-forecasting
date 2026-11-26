from pathlib import Path
import json
import numpy as np
import pandas as pd
r=Path(__file__).resolve().parents[1]/'results'
a=pd.read_csv(r/'load_test_predictions.csv.gz');b=pd.read_csv(r/'price_test_predictions.csv.gz');expected=json.loads((r/'final_results.json').read_text())
load_base=np.mean(abs(a.actual_MW-a.clustered_LSTM_MW));load_ours=np.mean(abs(a.actual_MW-a.residual_CatBoost_MW))
price_base=np.mean(abs(b.actual-b.author_CatBoost_level));price_ours=np.mean(abs(b.actual-b.relative_change_CatBoost))
assert len(a)==8760 and len(b)==6960
assert np.isclose(load_base,expected['load_native_cluster']['test']['mae_MW'])
assert np.isclose(load_ours,expected['load']['ours']['mae_MW'])
assert np.isclose(price_base,expected['price']['author_reconstruction']['mae'])
assert np.isclose(price_ours,expected['price']['proposed']['mae'])
print(json.dumps({'load_MAE_MW':load_ours,'load_MAE_reduction_pct':100*(1-load_ours/load_base),'price_MAE_EUR_MWh':price_ours,'price_MAE_reduction_pct':100*(1-price_ours/price_base)},indent=2))
