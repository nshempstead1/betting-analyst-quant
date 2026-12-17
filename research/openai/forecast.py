"""Fit strictly earlier games and export forecasts before joining references."""
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .possession import Team,simulate,summary
VERSION="possession-1"
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def features(d):
    cols='neutral_site elo_diff_home ridge_margin_home ridge_total_exp ortg_ridge_net_diff cur_ortg_ridge_net_diff efg_ridge_net_diff tov_ridge_net_diff orb_ridge_net_diff ftr_ridge_net_diff conf_rating_diff_home sos_diff_home home_venue_hca altitude_home min_season_games'.split()
    x=d[cols].copy()
    for side in ('home','away'):
        for field in 'ortg_ewma drtg_ewma pace_ewma pace_short ortg_short drtg_short fg3a_rate_ewma fg3_pct_ewma'.split():
            col=side+'_'+field
            x[col]=d[col]
        x[side+'_rest']=d[side+'_rest_days'].clip(0,10)
    return x

def fit_block(train,test):
    if train.game_date.max()>=test.game_date.min(): raise ValueError('date overlap')
    cols=['margin_home','total_points','actual_pace']
    model=make_pipeline(SimpleImputer(),StandardScaler(),Ridge(alpha=250))
    model.fit(features(train),train[cols])
    residual=train[cols].values-model.predict(features(train))
    return model.predict(features(test)),residual

def team(row,side,ppp):
    opp='away' if side=='home' else 'home'
    def stat(k,default,lo,hi):
        v=getattr(row,side+'_'+k+'_ewma')
        return float(np.clip(.6*v+.4*default,lo,hi)) if np.isfinite(v) else default
    defense=getattr(row,opp+'_opp_3p_pct_ewma')
    adj=.12*(defense-.34) if np.isfinite(defense) else 0
    return Team(float(np.clip(ppp,.70,1.50)),stat('tov_pct',16,8,28)/100,
                stat('fg3a_rate',.39,.18,.60),stat('fg3_pct',.34,.23,.47)+adj,
                stat('ftr',.36,.12,.65),.72,stat('orb_pct',30,12,48)/100)

def forecast(data,folds,out,n,window=None,purge=0):
    d=pd.read_csv(data,dtype={'game_id':str})
    if not d.game_date.is_monotonic_increasing or not d.game_id.is_unique:raise ValueError('bad keys')
    dataset=sha(data)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    with (out/'distributions.jsonl').open('x') as stream:
        for kind,i,j,cut,start,end in json.loads(folds.read_text()):
            if kind!='outer': continue
            tr=d.iloc[:i]
            te=d.iloc[i:j]
            if (tr.game_date.max(),te.game_date.min(),te.game_date.max())!=(cut,start,end):raise ValueError('fold mismatch')
            gap=(pd.Timestamp(start)-pd.to_datetime(tr.game_date)).dt.days
            tr=tr[(gap>purge)&(gap<=(window or 100000))]
            te=te[(te.home_prior_games>=4)&(te.away_prior_games>=4)]
            preds,res=fit_block(tr,te)
            print(start,len(te),flush=True)
            sd=res.std(0)
            for row,(margin,total,pace) in zip(te.itertuples(),preds):
                seed=int(hashlib.sha256(row.game_id.encode()).hexdigest()[:8],16)
                h,a=simulate(team(row,'home',(total+margin)/(2*pace)),team(row,'away',(total-margin)/(2*pace)),
                             pace,n,seed,float(np.clip(sd[2],2,7)))
                stats=summary(h,a,(-5.5,0,5.5),(135.5,145.5,155.5))
                key=hashlib.sha256(f'{VERSION}|{dataset}|{commit}|{row.game_id}|{n}|{window}|{purge}|ML'.encode()).hexdigest()
                stream.write(json.dumps(dict(id=key,**stats))+'\n')
                r=dict(prediction_id=key,agent='openai',model_version=VERSION,git_commit=commit,dataset_version=dataset,
                     sport='NCAAB',game_id=row.game_id,game_date=row.game_date,event_start=None,
                     prediction_timestamp=None,data_cutoff=None,as_of_date=row.game_date,fit_through=tr.game_date.max(),
                     market_type='ML',line=None,probability=stats['ml']['win'],available_market_probability=None,
                     expected_margin=h.mean()-a.mean(),expected_total=h.mean()+a.mean(),uncertainty=stats['ml']['se'],
                     simulations=n,seed=seed,historical=tr.home_win.mean(),elo=row.elo_prob_home,
                     gaussian=ndtr(margin/sd[0]),empirical=np.mean(res[:,0]+margin>0),ridge_margin=margin,ridge_total=total)
                records.append(r)
    pd.DataFrame(records).to_csv(out/'ledger.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(dataset=dataset,git=commit,folds=sha(folds),n=n,window=window,purge=purge,
        ledger=sha(out/'ledger.csv'),distributions=sha(out/'distributions.jsonl')),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','folds','out'):p.add_argument(k,type=Path)
    p.add_argument('--n',type=int,default=1500)
    p.add_argument('--window',type=int)
    p.add_argument('--purge',type=int,default=0)
    forecast(**vars(p.parse_args()))
