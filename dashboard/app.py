import streamlit as st
import pandas as pd
import plotly.express as px
from inference import (DATASETS, SENSOR_COLUMNS, SETTING_COLUMNS, WINDOW_SIZE, RUL_CAP, load_test_data, normalize_engine_data, predict_rul, predict_test_engine, predict_rul_trend)
from utils import (DATASET_INFO, PRIMARY_COLOR, get_engine_status, load_final_results, load_comparison_results, load_engine_predictions, calculate_overall_metrics, create_rul_gauge, create_sensor_chart, create_rul_trend_chart, create_prediction_scatter, create_comparison_chart, create_error_histogram, create_fleet_status_chart, validate_uploaded_csv, generate_csv_template, style_chart)

st.set_page_config(page_title='AERO HEALTH | Predictive Maintenance',page_icon='✈️',layout='wide')
st.markdown('''<style>
.stApp, [data-testid="stHeader"] {background:#0B1120;color:#F1F5F9;}
.block-container {max-width:1500px;padding-top:2.5rem;padding-bottom:2rem;}
.stApp h1,.stApp h2,.stApp h3 {color:#F1F5F9;letter-spacing:-.5px;}
[data-testid="stSidebar"] {background:#111B2D;border-right:1px solid #29384D;}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label {color:#CBD5E1!important;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:10px;border-radius:8px;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:#20354B;}
[data-testid="stMetric"] {background:#151F32;border:1px solid #29384D;border-radius:14px;padding:20px;min-height:115px;}
[data-testid="stMetricLabel"] p,[data-testid="stWidgetLabel"] p {color:#CBD5E1!important;}
[data-testid="stMetricValue"] {color:#F1F5F9!important;font-weight:700;}
[data-testid="stCaptionContainer"] p {color:#94A3B8!important;}
[data-testid="stPlotlyChart"] {background:#151F32;border:1px solid #29384D;border-radius:14px;padding:8px;}
[data-testid="stExpander"] {border:1px solid #29384D;border-radius:10px;}
.stButton button,.stDownloadButton button {border-radius:8px;}
hr {border-color:#29384D!important;}
</style>''',unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def cached_test_data(dataset): return load_test_data(dataset)

@st.cache_data(show_spinner=False)
def cached_prediction(dataset,engine_id): return predict_test_engine(dataset,engine_id)

@st.cache_data(show_spinner=False)
def cached_trend(dataset,engine_id):
    df,_=cached_test_data(dataset)
    return predict_rul_trend(df.loc[df.engine_id==engine_id].copy(),dataset)

def chart(fig): st.plotly_chart(fig,use_container_width=True,theme=None)

def table(df): st.dataframe(df,hide_index=True,use_container_width=True)

def metrics(items):
    for col,(label,value) in zip(st.columns(len(items)),items): col.metric(label,value)

def download(label,df,name): st.download_button(label,df.to_csv(index=False),file_name=name,mime='text/csv')

def status_card(rul):
    s=get_engine_status(rul)
    # Native Streamlit elements avoid Markdown interpreting HTML as code.
    with st.container(border=True):
        st.caption('PREDICTED RUL STATUS · DEMONSTRATION')
        if s['status']=='Critical': st.error(f"**{s['status']}** — {s['description']}")
        elif s['status']=='Warning': st.warning(f"**{s['status']}** — {s['description']}")
        elif s['status']=='Monitor': st.info(f"**{s['status']}** — {s['description']}")
        else: st.success(f"**{s['status']}** — {s['description']}")
        st.caption('Illustrative thresholds only; not a certified engine health assessment.')

with st.sidebar:
    st.title('✈ AERO HEALTH')
    st.caption('Predictive maintenance intelligence')
    st.divider()
    st.caption('WORKSPACE')
    page=st.radio('Navigation',['Project Overview','Engine Monitoring','RUL Prediction','Model Performance','Custom Data Prediction'],label_visibility='collapsed')
    st.divider()
    dataset=st.selectbox('NASA C-MAPSS subset',DATASETS)
    info=DATASET_INFO[dataset]
    st.write(f"**{info['model']}**")
    st.caption(info['description'])
    st.caption(info['normalization'])
    st.divider()
    st.caption('RESEARCH EDITION · Simulated data')

st.caption('AERO HEALTH / AIRCRAFT ENGINE ANALYTICS')
st.title(page)

def select_engine(key):
    df,actual=cached_test_data(dataset)
    engine=int(st.selectbox('Engine ID',sorted(df.engine_id.unique()),key=key))
    rows=df.loc[df.engine_id==engine].sort_values('cycle').reset_index(drop=True)
    return engine,rows,float(actual[engine-1])

def overview():
    st.write('Estimate remaining operating cycles from multivariate turbofan sensor histories using PyTorch LSTM models.')
    m=calculate_overall_metrics()
    metrics([('Training dataset engines',m['total_training_engines']),('Test engines',m['total_test_engines']),('Final MAE',f"{m['final_mae']:.2f} cycles"),('Final RMSE',f"{m['final_rmse']:.2f} cycles")])
    metrics([('MAE reduction',f"{m['mae_reduction']:.2f}%"),('RMSE reduction',f"{m['rmse_reduction']:.2f}%"),('Selected models',4),('Input features',24)])
    st.caption('Pooled test metrics against uncapped RUL; training dataset count includes validation engines.')
    st.subheader('Model performance')
    a,b=st.columns(2)
    with a: chart(create_comparison_chart('MAE'))
    with b: chart(create_comparison_chart('RMSE'))
    table(load_final_results().round(4))
    st.subheader('Dataset architecture')
    table(pd.DataFrame([{'Dataset':k,'Training engines':v['training_engines'],'Test engines':v['test_engines'],'Operating conditions':v['operating_conditions'],'Fault modes':v['fault_modes'],'Model':v['model']} for k,v in DATASET_INFO.items()]))
    with st.container(border=True):
        st.markdown('**Processing pipeline**')
        st.write('NASA C-MAPSS → RUL labels → Engine-wise split → Global or condition-specific scaling → 30-cycle windows → Two-layer LSTM → Evaluation')
        st.caption('FD002 and FD004 use K-Means operating-condition normalization. FD001 and FD003 retain global scaling.')

def monitoring():
    st.caption('Explore historical sensor measurements from simulated test engines.')
    engine,df,actual=select_engine('monitor_engine')
    r=cached_prediction(dataset,engine)
    metrics([('Engine ID',f'{engine:03d}'),('Observed cycles',len(df)),('Predicted RUL',f"{r['predicted_rul']:.2f}"),('Actual RUL',f'{actual:.2f}')])
    if r['padded']: st.warning('Final prediction uses repeated-observation padding.')
    status_card(r['predicted_rul'])
    st.subheader('Sensor monitoring')
    sensors=st.multiselect('Sensors',SENSOR_COLUMNS,default=['sensor_2','sensor_3','sensor_4','sensor_11'])
    for i in range(0,len(sensors),2):
        for col,sensor in zip(st.columns(2),sensors[i:i+2]):
            with col: chart(create_sensor_chart(df,sensor))
    setting=st.selectbox('Operational setting',SETTING_COLUMNS)
    fig=px.line(df,x='cycle',y=setting); fig.update_traces(line_color=PRIMARY_COLOR)
    chart(style_chart(fig,'Operational setting over time'))
    if dataset in ['FD002','FD004']:
        st.subheader('Operating conditions')
        norm=normalize_engine_data(df,dataset)
        counts=norm.operating_condition.value_counts().sort_index().rename_axis('Condition').reset_index(name='Observations')
        a,b=st.columns(2)
        with a:
            fig=px.bar(counts,x='Condition',y='Observations'); fig.update_traces(marker_color=PRIMARY_COLOR); chart(style_chart(fig,'Condition distribution'))
        with b:
            fig=px.scatter(norm,x='cycle',y='operating_condition'); fig.update_traces(marker_color=PRIMARY_COLOR); chart(style_chart(fig,'Conditions over time'))
        st.caption('Cluster IDs are arbitrary K-Means labels, not identified flight phases.')
    with st.expander('Raw sensor data'):
        table(df); download('Download sensor data',df,f'{dataset}_engine_{engine}.csv')

def rul_page():
    engine,df,actual=select_engine('prediction_engine')
    with st.spinner('Running LSTM inference...'):
        r=cached_prediction(dataset,engine); trend=cached_trend(dataset,engine)
    p=r['predicted_rul']
    metrics([('Predicted RUL',f'{p:.2f} cycles'),('Actual RUL',f'{actual:.2f} cycles'),('Absolute error',f"{r['absolute_error']:.2f}"),('Observed cycles',len(df))])
    if r['padded']: st.warning('Fewer than 30 observations: repeated-observation padding was used.')
    a,b=st.columns(2)
    with a: chart(create_rul_gauge(p))
    with b:
        status_card(p); st.write(f"**Model:** {r['model_type']} · **Window:** {WINDOW_SIZE} cycles · **Cap:** {RUL_CAP} cycles")
    chart(create_rul_trend_chart(trend,actual))
    st.caption('Actual historical RUL is reconstructed retrospectively. Padded predictions may be less reliable.')
    error=p-actual
    st.write(f'**Signed prediction error:** {error:+.2f} cycles. Positive values indicate overestimation.')
    download('Download RUL history',trend,f'{dataset}_engine_{engine}_rul.csv')

def performance():
    r=load_final_results().set_index('Dataset').loc[dataset]
    metrics([('MAE',f'{r.MAE:.2f}'),('RMSE',f'{r.RMSE:.2f}'),('Capped MAE',f'{r.MAE_Capped:.2f}'),('NASA score',f'{r.NASA_Score:,.2f}')])
    st.caption(f'{dataset} · {r.Model} · {int(r.Test_Engines)} test engines')
    metric=st.selectbox('Comparison metric',['MAE','RMSE','MAE_Capped','RMSE_Capped','NASA_Score','NASA_Score_Per_Engine'])
    chart(create_comparison_chart(metric))
    st.caption('NASA score totals depend on the number of engines; per-engine scores aid comparison.')
    a,b=st.columns(2)
    with a: chart(create_prediction_scatter(dataset))
    with b: chart(create_error_histogram(dataset))
    d=load_engine_predictions(dataset); e=d.absolute_error
    metrics([('Within 10 cycles',f'{100*(e<=10).mean():.2f}%'),('Within 20 cycles',f'{100*(e<=20).mean():.2f}%'),('Median absolute error',f'{e.median():.2f}')])
    chart(create_fleet_status_chart(dataset)); st.caption('Demonstration categories only.')
    st.subheader('Improvement summary'); table(load_comparison_results().round(4))
    with st.expander('Individual predictions'):
        table(d.round(4)); download('Download predictions',d,f'{dataset}_predictions.csv')
    with st.expander('Metric definitions'):
        st.write('MAE: mean absolute error. RMSE: root mean squared error. NASA score: asymmetric error penalty, with stronger penalties for overestimation. Capped metrics use actual RUL capped at 125 cycles. Lower is better.')

def custom():
    st.write('Upload raw C-MAPSS-compatible observations for one engine. Select the corresponding dataset model in the sidebar.')
    st.warning('Research prototype; not validated for real aircraft maintenance.')
    a,b=st.columns(2)
    with a: st.download_button('Download blank CSV template',generate_csv_template(),file_name='engine_sensor_template.csv',mime='text/csv')
    with b:
        sample,_=cached_test_data(dataset); download('Download sample engine',sample.loc[sample.engine_id==1],f'{dataset}_sample_engine.csv')
    uploaded=st.file_uploader('Engine sensor CSV',type=['csv'])
    if uploaded is None: return
    try: df=validate_uploaded_csv(pd.read_csv(uploaded))
    except Exception as e: st.error(f'Invalid CSV: {e}'); return
    st.success('CSV structure validated.')
    metrics([('Engine ID',int(df.engine_id.iloc[0])),('Observed cycles',len(df)),('Input features',24)])
    if len(df)<WINDOW_SIZE: st.warning('Short input: repeated-observation padding will be applied.')
    with st.expander('Uploaded observations'): table(df)
    key=(dataset,uploaded.getvalue())
    if st.button('Generate RUL prediction',type='primary'):
        st.session_state.pop('custom_result',None)
        with st.spinner('Running inference...'):
            p=predict_rul(df,dataset); trend=predict_rul_trend(df,dataset)
        st.session_state['custom_result']=(key,p,trend)
    result=st.session_state.get('custom_result')
    if result is not None and result[0]==key:
        _,p,trend=result
        st.metric('Predicted remaining useful life',f'{p:.2f} cycles'); status_card(p)
        chart(create_rul_gauge(p)); chart(create_rul_trend_chart(trend))
        st.caption('Actual RUL is unknown. Input validation does not establish compatibility with the training distribution.')
        download('Download prediction history',trend,'custom_rul_predictions.csv')

try:
    {'Project Overview':overview,'Engine Monitoring':monitoring,'RUL Prediction':rul_page,'Model Performance':performance,'Custom Data Prediction':custom}[page]()
except Exception as e:
    st.error(f'Dashboard error: {e}')
    with st.expander('Technical details'): st.exception(e)
st.divider()
st.caption('AERO HEALTH · NASA C-MAPSS · PyTorch / Streamlit · Educational research prototype, not for operational aviation decisions.')
