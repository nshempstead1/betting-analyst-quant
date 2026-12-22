"""Additional research channel. No changes to original filter, inputs or forecasts."""
from collections import defaultdict
from pathlib import Path
import hashlib,json,numpy as np,pandas as pd
from scipy.special import ndtr,logit,expit
from scipy.optimize import minimize_scalar
from college import mod,d,T,O,stop
K=O/'kp'
source='https://kenpom.com'
def replay(data,archive=None,mode='legacy',rho=.75):
 prior={};confprior={};last={};rows=[]
 for season,part in data.groupby('season'):
  strength=mod._KalmanFilter(600);pace=mod._KalmanFilter(600)
  intercept=pace.add('__pace__',68.5,40.)
  teams={};n=defaultdict(int);links=defaultdict(set);seen=set()
  for day,group in part.groupby('game_date'):
   stop()
   batch=[];measures={}
   for r in group.itertuples():
    info=[]
    for t,c in [(r.home_team,r.home_conf),(r.away_team,r.away_conf)]:
     c=str(c).strip() if pd.notna(c) and str(c).strip() else last.get(t,'CONF_UNK')
     snap=archive.lookup(season,t,day) if archive else None
     if t not in teams:
      base=confprior.get(c,0.)
      old,oldpace=prior.get(t,(base,0.))
      center=base+.7*(old-base)
      if mode in ('init','enhanced') and (season,t) in archive.pre:
       center=.5*center+.5*archive.pre[season,t]
      idx=strength.add(('T',t),center,6. if prior else 4.)
      ci=strength.add(('C',c),0.,16. if prior else 2.)
      pi=pace.add(('T',t),.5*oldpace,12.)
      teams[t]=(idx,ci,pi,c);last[t]=c
     if snap and snap['id'] not in seen and mode in ('enhanced','measure'):
      measures[t]=snap
     info.append((*teams[t],snap))
    batch.append((r,info))
   # At most one update per team and distinct archive, before any game on the date.
   for t,snap in sorted(measures.items()):
    i,j,_,_=teams[t];seen.add(snap['id'])
    # Temper information under shared game history. rho is a sensitivity parameter.
    scale=np.sqrt(1-rho*rho)
    strength.update([i,j],np.array([scale,scale]),snap['value']*scale,0.,38*scale)
   updates=[]
   for r,((i,c,p,hc,hs),(j,b,q,ac,as_)) in batch:
    idx=[i,j,c,b];a=np.array([1.,-1.,1.,-1.])
    net=strength.mean[idx]@a
    var=max(0.,a@strength.cov[np.ix_(idx,idx)]@a)
    pp=[p,q,intercept]
    tempo=np.clip(pace.mean[pp].sum(),56,82)
    neutral=bool(r.neutral_site)
    advantage=0 if neutral else 3.1
    pred=net*.685+advantage+(not neutral and (hc!=ac or hc=='CONF_UNK'))*min(3.,6*var)
    prob=np.clip(ndtr(pred/(11.45*np.sqrt(1+var)*((tempo/68.5)**.5))),.001,.999)
    rows.append((r.game_id,r.game_date,prob,net,var,n[r.home_team]+n[r.away_team],len(links[hc])+len(links[ac]),hc,ac))
    actual=r.actual_pace if 45<=r.actual_pace<=105 else 68.5
    updates.append((r,idx,a,pp,(r.home_score-r.away_score-advantage)*(100./actual),actual,hc,ac))
   for r,idx,a,pp,obs,actual,hc,ac in updates:
    strength.update(idx,a,obs,.002,38.)
    pace.update(pp,np.ones(3),actual,.001,18.)
    n[r.home_team]+=1;n[r.away_team]+=1
    if hc!=ac:links[hc].add(ac);links[ac].add(hc)
  prior={};by=defaultdict(list)
  for t,(i,c,p,hc) in teams.items():
   val=strength.mean[i]+strength.mean[c];prior[t]=(val,pace.mean[p]);by[hc].append(val)
  confprior={c:np.mean(v)*.96 for c,v in by.items() if len(v)>=5}
 return pd.DataFrame(rows,columns=['game_id','game_date','raw','net','var','games','links','hc','ac'])

def calibrated(r,data):
 assert np.array_equal(r.game_id,data.game_id)
 y=data.home_win.values
 z=logit(r.raw.values);parts=[]
 for k,a,b,*_ in json.loads((T/'dev/NCAAB/folds.json').read_text()):
  if k!='outer':continue
  assert data.game_date.iloc[a-1]<data.game_date.iloc[a]
  mask=(pd.to_datetime(data.game_date)>=pd.Timestamp(data.game_date.min())+pd.Timedelta(days=45)).values&(np.arange(len(y))<a)
  def objective(t):
   v=z[mask]/t
   return np.mean(np.logaddexp(0,v)-y[mask]*v+2*(expit(v)-y[mask])**2)+.06*(t-1.)**2
  temp=minimize_scalar(objective,bounds=(.93,1.15),method='bounded').x
  parts.append(r.iloc[a:b].assign(prob=expit(z[a:b]/temp)))
 return pd.concat(parts,ignore_index=True)
if __name__=='__main__':
 g=calibrated(replay(d),d)
 original=pd.read_csv(T/'out/sequential.csv')
 assert np.array_equal(g.game_id,original.game_id)
 print('max difference',max(abs(g.prob-original.sequential)))
 np.testing.assert_allclose(g.prob,original.sequential,atol=1e-12,rtol=0)
 g.to_csv(K/'base.csv',index=False)
 print('exact reference reproduction',len(g))
