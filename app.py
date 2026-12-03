import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image
from engine import demo,analyze,evaluate
import io,time
st.set_page_config(page_title='AquaScan AI',page_icon='🌊',layout='wide')
st.markdown('''<style>.stApp{background:#071827;color:#e1f5ff} [data-testid="stMetric"]{background:#102c40;border:1px solid #24516a;padding:16px;border-radius:12px} h1,h2,h3{color:#62e5e8!important}</style>''',unsafe_allow_html=True)
st.title('🌊 AquaScan AI'); st.caption('MARINE INTELLIGENCE / SIH26057 / DBSCAN HOTSPOT DETECTION')
st.sidebar.header('Survey controls'); source=st.sidebar.radio('Input',['Simulated survey','Upload sonar']); seed=st.sidebar.selectbox('Demo survey',[42,17,81]); upload=st.sidebar.file_uploader('Sonar image',type=['png','jpg','jpeg','tif','tiff']); annotation=st.sidebar.file_uploader('Manual hotspot mask (white = hotspot)',type=['png','tif','jpg']); eps=st.sidebar.slider('DBSCAN epsilon',.02,.25,.085,.005); minimum=st.sidebar.slider('Minimum samples',2,12,4); weight=st.sidebar.slider('Acoustic / shape weight',0.,.1,.015,.005); threshold=st.sidebar.slider('Intensity threshold',100,250,180)
truth=None
try:
 if source=='Simulated survey': im,truth=demo(seed)
 elif upload: im=np.array(Image.open(upload).convert('L'))
 else: st.info('Upload a sonar image to begin.'); st.stop()
 if annotation:
  truth=np.array(Image.open(annotation).convert('L')); truth=np.where(truth>127,255,0).astype('uint8')
  if truth.shape!=im.shape: st.error('Annotation dimensions must match sonar image.'); st.stop()
except Exception as e: st.error(str(e)); st.stop()
start=time.perf_counter(); enhanced,candidates,df,pred,overlay=analyze(im,eps,minimum,weight,threshold); elapsed=time.perf_counter()-start
st.info('Simulated sonar — not field evidence.' if source=='Simulated survey' else 'Uploaded sonar — candidate hotspots require expert verification.')
cols=st.columns(4); vals=[('Candidates',len(df)),('Hotspots',len(set(df.cluster)-{-1})),('Noise points',int((df.cluster==-1).sum())),('Coverage',f'{(pred>0).mean():.1%}')]
for col,(label,val) in zip(cols,vals): col.metric(label,val)
a,b,c,d=st.tabs(['Survey overview','Feature extraction','DBSCAN analytics','Validation & export'])
with a:
 st.subheader('Sonar survey → enhancement → features → DBSCAN → validation'); x,y=st.columns(2); x.image(im,caption='Original sonar',use_container_width=True); y.image(overlay,caption='Potential hotspot overlay',use_container_width=True); x.image(enhanced,caption='Enhanced sonar',use_container_width=True); y.image(candidates,caption='Candidate contours',use_container_width=True)
with b:
 st.dataframe(df,use_container_width=True); st.download_button('Download features CSV',df.to_csv(index=False),'features.csv');
 if len(df): st.plotly_chart(px.histogram(df,x='mean',title='Acoustic intensity distribution',template='plotly_dark'),use_container_width=True)
with c:
 if len(df):
  fig=px.scatter(df,x='x',y='y',color=df.cluster.astype(str),symbol='type',hover_data=['area','mean'],template='plotly_dark',title='Spatial clusters (-1 = noise)'); fig.update_yaxes(autorange='reversed',scaleanchor='x'); st.plotly_chart(fig,use_container_width=True); st.plotly_chart(px.density_heatmap(df,x='x',y='y',template='plotly_dark',title='Candidate density'),use_container_width=True)
 st.caption(f'Processing: {elapsed:.3f} seconds. Cluster boundaries are convex hulls; coverage is in image pixels.')
with d:
 metrics=None
 if truth is not None:
  metrics,cm=evaluate(pred,truth); st.caption('Pixel-level hotspot mask evaluation. '+('Synthetic reference unless a manual mask was uploaded.' if source=='Simulated survey' else 'User-supplied annotation.')); st.dataframe(pd.DataFrame([metrics]).style.format('{:.3f}')); st.plotly_chart(px.imshow(cm,x=['Background','Hotspot'],y=['Background','Hotspot'],text_auto=True,title='Confusion matrix: actual rows / predicted columns'),use_container_width=True); x,y=st.columns(2); x.image(truth,caption='Reference mask'); y.image(pred,caption='Predicted mask')
 else: st.warning('Upload a manually annotated hotspot mask to calculate metrics.')
 buf=io.BytesIO(); Image.fromarray(overlay).save(buf,format='PNG'); st.download_button('Download hotspot overlay',buf.getvalue(),'hotspots.png'); st.download_button('Download analysis summary',str(dict(vals))+'\n'+str(metrics),'analysis.txt')
st.caption('Research prototype • DBSCAN detects dense candidate returns, not confirmed debris. No geographic area estimates without sonar calibration.')
