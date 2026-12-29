from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from inference import FEATURE_COLUMNS, SENSOR_COLUMNS, COLUMN_NAMES, DATASETS, RUL_CAP, validate_input

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / 'data' / 'processed'
BASELINE_RESULTS_DIR = PROCESSED_DIR / 'test_results'
IMPROVED_RESULTS_DIR = PROCESSED_DIR / 'improved_test_results'
BACKGROUND_COLOR = '#0B1120'
CARD_COLOR = '#151F32'
TEXT_COLOR = '#F1F5F9'
PRIMARY_COLOR = '#38BDF8'
SUCCESS_COLOR = '#34D399'
WARNING_COLOR = '#FBBF24'
DANGER_COLOR = '#FB7185'
DATASET_INFO = {}
for name, train, test, conditions, faults in zip(DATASETS, [100,260,100,249], [100,259,100,248], [1,6,1,6], [1,1,2,2]):
    improved = conditions == 6
    DATASET_INFO[name] = dict(training_engines=train, test_engines=test, operating_conditions=conditions, fault_modes=faults, model='Improved LSTM' if improved else 'Baseline LSTM', normalization='Condition-specific normalization' if improved else 'Global StandardScaler', description=f'{conditions} operating condition(s) · {faults} fault mode(s)')

def get_engine_status(rul):
    if not np.isfinite(rul) or not 0 <= rul <= RUL_CAP:
        raise ValueError('Invalid predicted RUL')
    for limit, status, color, description in [(20,'Critical',DANGER_COLOR,'Very low predicted remaining life.'),(50,'Warning',WARNING_COLOR,'Low predicted remaining life.'),(80,'Monitor',PRIMARY_COLOR,'Moderate predicted remaining life.'),(125,'High RUL',SUCCESS_COLOR,'High predicted remaining life.')]:
        if rul <= limit:
            return dict(status=status,color=color,description=description)

@lru_cache(maxsize=1)
def load_baseline_results():
    return pd.read_csv(BASELINE_RESULTS_DIR / 'test_evaluation_results.csv')

@lru_cache(maxsize=1)
def load_improved_results():
    return pd.read_csv(IMPROVED_RESULTS_DIR / 'improved_test_evaluation_results.csv')

def load_final_results():
    rows=[]
    for dataset in DATASETS:
        improved=dataset in ['FD002','FD004']
        source=load_improved_results() if improved else load_baseline_results()
        row=source.loc[source.Dataset==dataset,['Dataset','Test_Engines','MAE','RMSE','MAE_Capped','RMSE_Capped','NASA_Score']].iloc[0].to_dict()
        row['Model']=DATASET_INFO[dataset]['model']
        row['NASA_Score_Per_Engine']=row['NASA_Score']/row['Test_Engines']
        rows.append(row)
    return pd.DataFrame(rows)

@lru_cache(maxsize=1)
def load_comparison_results():
    return pd.read_csv(IMPROVED_RESULTS_DIR / 'baseline_vs_improved_comparison.csv')

@lru_cache(maxsize=4)
def load_engine_predictions(dataset):
    if dataset not in DATASETS: raise ValueError('Unknown dataset')
    path=IMPROVED_RESULTS_DIR / f'predictions_improved_{dataset}.csv' if dataset in ['FD002','FD004'] else BASELINE_RESULTS_DIR / f'predictions_{dataset}.csv'
    df=pd.read_csv(path)
    df['absolute_error']=(df.predicted_RUL-df.actual_RUL).abs()
    df['engine_status']=df.predicted_RUL.map(lambda r:get_engine_status(r)['status'])
    return df

def calculate_overall_metrics():
    b,f=load_baseline_results(),load_final_results()
    def mae(d): return float(np.average(d.MAE,weights=d.Test_Engines))
    def rmse(d): return float(np.sqrt(np.average(d.RMSE**2,weights=d.Test_Engines)))
    bm,fm,br,fr=mae(b),mae(f),rmse(b),rmse(f)
    return dict(total_training_engines=sum(i['training_engines'] for i in DATASET_INFO.values()),total_test_engines=int(f.Test_Engines.sum()),baseline_mae=bm,final_mae=fm,baseline_rmse=br,final_rmse=fr,mae_reduction=100*(1-fm/bm),rmse_reduction=100*(1-fr/br))

def style_chart(fig,title,height=400):
    fig.update_layout(template='plotly_dark',title=dict(text=title,x=.04,font=dict(size=17)),paper_bgcolor=CARD_COLOR,plot_bgcolor=CARD_COLOR,font=dict(color='#CBD5E1',family='Arial, sans-serif',size=12),height=height,margin=dict(l=50,r=25,t=80,b=55),legend=dict(orientation='h',y=-.22,x=0),hoverlabel=dict(bgcolor='#1E293B',font_color=TEXT_COLOR))
    fig.update_xaxes(gridcolor='#29384D',zeroline=False)
    fig.update_yaxes(gridcolor='#29384D',zeroline=False)
    return fig

def create_rul_gauge(rul):
    status=get_engine_status(rul)
    fig=go.Figure(go.Indicator(mode='gauge+number',value=rul,number=dict(suffix=' cycles',valueformat='.1f'),gauge=dict(axis=dict(range=[0,RUL_CAP]),bar=dict(color=status['color']),bgcolor=CARD_COLOR,steps=[dict(range=[0,20],color='#4C2335'),dict(range=[20,50],color='#493B23'),dict(range=[50,80],color='#203B59'),dict(range=[80,125],color='#17443D')])))
    return style_chart(fig,'Predicted remaining useful life',350)

def create_sensor_chart(engine_df,sensor):
    if sensor not in SENSOR_COLUMNS: raise ValueError('Invalid sensor')
    fig=px.line(engine_df.sort_values('cycle'),x='cycle',y=sensor,labels={'cycle':'Operating cycle',sensor:'Sensor reading'})
    fig.update_traces(line_color=PRIMARY_COLOR,line_width=2)
    return style_chart(fig,sensor.replace('_',' ').title(),320)

def create_rul_trend_chart(trend_df,actual_rul=None):
    fig=go.Figure()
    fig.add_scatter(x=trend_df.cycle,y=trend_df.predicted_RUL,name='Predicted RUL',mode='lines',line=dict(color=PRIMARY_COLOR,width=3))
    if actual_rul is not None:
        fig.add_scatter(x=trend_df.cycle,y=actual_rul+trend_df.cycle.max()-trend_df.cycle,name='Actual RUL (retrospective)',mode='lines',line=dict(color=SUCCESS_COLOR,dash='dash'))
    if 'padded' in trend_df and trend_df.padded.any():
        p=trend_df.loc[trend_df.padded,'cycle']; fig.add_vrect(x0=p.min(),x1=p.max()+.5,fillcolor=WARNING_COLOR,opacity=.12,line_width=0,annotation_text='Padded inputs')
    fig.add_hline(y=RUL_CAP,line_dash='dot',line_color='#94A3B8',annotation_text='Prediction cap')
    fig.update_xaxes(title='Operating cycle'); fig.update_yaxes(title='RUL (cycles)',rangemode='tozero')
    return style_chart(fig,'Historical RUL',460)

def create_prediction_scatter(dataset):
    d=load_engine_predictions(dataset); m=max(d.actual_RUL.max(),d.predicted_RUL.max())
    fig=px.scatter(d,x='actual_RUL',y='predicted_RUL',hover_data=['engine_id','absolute_error'],labels={'actual_RUL':'Actual RUL (cycles)','predicted_RUL':'Predicted RUL (cycles)'})
    fig.update_traces(marker=dict(color=PRIMARY_COLOR,size=7,opacity=.75))
    fig.add_scatter(x=[0,m],y=[0,m],mode='lines',name='Perfect prediction',line=dict(color=SUCCESS_COLOR,dash='dash'))
    return style_chart(fig,f'{dataset} · Actual vs predicted')

def create_comparison_chart(metric='MAE'):
    if metric not in ['MAE','RMSE','MAE_Capped','RMSE_Capped','NASA_Score','NASA_Score_Per_Engine']: raise ValueError('Invalid metric')
    b=load_baseline_results().copy(); b['NASA_Score_Per_Engine']=b.NASA_Score/b.Test_Engines
    f=load_final_results(); fig=go.Figure()
    for d,name,color in [(b,'Baseline','#64748B'),(f,'Final model',PRIMARY_COLOR)]:
        fig.add_bar(x=d.Dataset,y=d[metric],name=name,marker_color=color,text=d[metric].round(2),textposition='auto')
    fig.update_layout(barmode='group'); fig.update_yaxes(title='Score' if metric.startswith('NASA') else 'Error (cycles)')
    if metric.startswith('NASA'): fig.update_yaxes(type='log',title='Score (log scale)')
    return style_chart(fig,f'Baseline vs final · {metric}',450)

def create_error_histogram(dataset):
    d=load_engine_predictions(dataset); fig=go.Figure(go.Histogram(x=d.predicted_RUL-d.actual_RUL,nbinsx=30,marker_color=PRIMARY_COLOR))
    fig.add_vline(x=0,line_dash='dash',line_color=SUCCESS_COLOR); fig.update_xaxes(title='Predicted − actual (cycles)'); fig.update_yaxes(title='Engines')
    return style_chart(fig,f'{dataset} · Error distribution')

def create_fleet_status_chart(dataset):
    counts=load_engine_predictions(dataset).engine_status.value_counts().reindex(['Critical','Warning','Monitor','High RUL'],fill_value=0)
    fig=go.Figure(go.Pie(labels=counts.index,values=counts.values,hole=.65,sort=False,marker_colors=[DANGER_COLOR,WARNING_COLOR,PRIMARY_COLOR,SUCCESS_COLOR]))
    return style_chart(fig,'Illustrative RUL status distribution')

def validate_uploaded_csv(df):
    df=df.copy(); df.columns=df.columns.astype(str).str.strip().str.lower()
    if df.columns.duplicated().any(): raise ValueError('Duplicate columns')
    missing=[c for c in ['cycle']+FEATURE_COLUMNS if c not in df]
    if missing: raise ValueError(f'Missing columns: {missing}')
    if 'engine_id' not in df: df['engine_id']=1
    df=df[COLUMN_NAMES].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(df.to_numpy(dtype=float)).all(): raise ValueError('Missing or infinite values')
    ids=df.engine_id.to_numpy()
    if np.any(ids<1) or np.any(ids%1!=0): raise ValueError('Engine IDs must be positive integers')
    validate_input(df)
    return df.sort_values('cycle').reset_index(drop=True)

def generate_csv_template():
    return pd.DataFrame(columns=COLUMN_NAMES).to_csv(index=False)

if __name__=='__main__':
    print(load_final_results().to_string(index=False))
    print(calculate_overall_metrics())
    for dataset in DATASETS:
        assert len(load_engine_predictions(dataset))==DATASET_INFO[dataset]['test_engines']
        create_prediction_scatter(dataset).to_json()
        create_error_histogram(dataset).to_json()
        create_fleet_status_chart(dataset).to_json()
    create_rul_gauge(42).to_json()
    create_comparison_chart().to_json()
    print('Dashboard utilities smoke test passed.')
