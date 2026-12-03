import cv2 as cv
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import gaussian_filter

def demo(seed=42):
 r=np.random.default_rng(seed); h,w=480,800
 im=np.clip(65+gaussian_filter(r.normal(0,30,(h,w)),2)+r.normal(0,12,(h,w)),0,255).astype('uint8'); truth=np.zeros_like(im)
 for x,y in [(180,140),(570,125),(410,350)]:
  cv.ellipse(truth,(x,y),(76,60),0,0,360,255,-1)
  for dx in [-48,-24,0,24,48]:
   for dy in [-36,0,36]:
    a,b=x+dx+int(r.integers(-4,5)),y+dy+int(r.integers(-4,5)); cv.ellipse(im,(a+8,b),(8,4),0,0,360,20,-1); cv.ellipse(im,(a,b),(5,4),0,0,360,220,-1)
 for x,y in [(35,40),(320,50),(750,400),(90,360),(700,260),(260,280),(760,70)]: cv.circle(im,(x,y),5,215,-1)
 return im,truth

def analyze(im,eps=.085,minimum=4,weight=.015,threshold=180):
 h,w=im.shape; enhanced=cv.createCLAHE(2,(8,8)).apply(cv.medianBlur(im,3)); mask=cv.threshold(enhanced,threshold,255,cv.THRESH_BINARY)[1]; mask=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((3,3),np.uint8)); contours,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE); rows=[]; accepted=[]
 for c in contours:
  area=cv.contourArea(c); p=cv.arcLength(c,True)
  if not 12<=area<=3000 or not p: continue
  x,y,bw,bh=cv.boundingRect(c); m=cv.moments(c); local=np.zeros((bh,bw),np.uint8); cv.drawContours(local,[c-np.array([[[x,y]]])],-1,255,-1); v=im[y:y+bh,x:x+bw][local>0]; hull=cv.contourArea(cv.convexHull(c)); rows.append(dict(x=m['m10']/m['m00'],y=m['m01']/m['m00'],area=area,perimeter=p,circularity=4*np.pi*area/p**2,aspect_ratio=bw/bh,solidity=area/max(hull,1),mean=float(v.mean()),maximum=int(v.max()),minimum=int(v.min()),std=float(v.std()))); accepted.append(c)
 df=pd.DataFrame(rows,columns=['x','y','area','perimeter','circularity','aspect_ratio','solidity','mean','maximum','minimum','std']); pred=np.zeros_like(im); overlay=cv.cvtColor(im,cv.COLOR_GRAY2RGB); candidates=overlay.copy(); cv.drawContours(candidates,accepted,-1,(0,220,220),1)
 if len(df):
  spatial=df[['x','y']].values/max(h,w); features=StandardScaler().fit_transform(df[['area','circularity','mean','std']]); model=DBSCAN(eps=eps,min_samples=minimum).fit(np.column_stack([spatial,features*weight])); df['cluster']=model.labels_; df['type']=np.where(model.labels_==-1,'noise','border'); df.loc[model.core_sample_indices_,'type']='core'
  for k in sorted(set(model.labels_)-{-1}):
   pts=np.concatenate([accepted[i] for i in np.flatnonzero(model.labels_==k)]); hull=cv.convexHull(pts); cv.fillConvexPoly(pred,hull,255); cv.polylines(overlay,[hull],True,(255,145,30),2); x,y,bw,bh=cv.boundingRect(hull); cv.putText(overlay,f'H{k+1}',(x,max(15,y-5)),cv.FONT_HERSHEY_SIMPLEX,.6,(255,200,80),2)
  for _,row in df.iterrows(): cv.circle(overlay,(int(row.x),int(row.y)),3,(150,150,150) if row.cluster==-1 else (30,240,220),-1)
 else: df['cluster']=[]; df['type']=[]
 return enhanced,candidates,df,pred,overlay

def evaluate(pred,truth):
 p=pred>0;t=truth>0; tp=int((p&t).sum());tn=int((~p&~t).sum());fp=int((p&~t).sum());fn=int((~p&t).sum()); div=lambda a,b:a/b if b else 0
 return {'Accuracy':div(tp+tn,tp+tn+fp+fn),'Precision':div(tp,tp+fp),'Recall':div(tp,tp+fn),'F1':div(2*tp,2*tp+fp+fn),'IoU':div(tp,tp+fp+fn)},[[tn,fp],[fn,tp]]
