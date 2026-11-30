import json,pandas as pd
from segment import segment_customers, export_segment_summary

def test_weighted_model_configuration_survives_summary_export(tmp_path):
    source=tmp_path/'a.csv';output=tmp_path/'s.json'
    pd.DataFrame({'total_spent':[1,2,30,31],'visits':[1,2,30,31]}).to_csv(source,index=False)
    result=segment_customers(source,n_clusters=2,random_state=7,spend_weight=4)
    export_segment_summary(result,output)
    assert json.loads(output.read_text())['model_configuration']=={'cluster_count':2,'random_state':7,'feature_weights':{'total_spent':4,'visits':1.0}}
