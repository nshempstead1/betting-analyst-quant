"""Diagnosis on games before 2025-11-01 only."""
import sys,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from research.providers.claude.evaluation.oos_export import log_loss_vec
from research.providers.claude.models.game_model import ClaudeGameModel
from research.providers.claude.models.tune_ratings import load_games
from sklearn.linear_model import LogisticRegression, Ridge
s=sys.argv[1]; g=load_games(s); g['game_date']=g.game_date.astype(str); g=g[g.game_date<'2025-11-01'].reset_index(drop=True)
m=ClaudeGameModel(s,past_lines=True); w=m.prepare(g); n=len(g); e=np.linspace(int(.45*n),n,5).astype(int)
out=[]; info=[]
for a,b in zip(e[:-1],e[1:]):
    m.fit(w.iloc[:a]); out.append(m.predict(w.iloc[a:b])); info.append((round(m.slope,2),dict(zip(['core','reg','log','xgb'],m.weights.round(2)))))
p=pd.concat(out); d=w.loc[p.index].assign(p_home=p.p_home,pm=p.margin,pt=p.total); d=d[(d.home_prior_games>=4)&(d.away_prior_games>=4)&d.market_fair_prob_home.notna()]
d.to_pickle(f'{sys.argv[2]}/diag_{s}.pkl')
y=d.home_win.to_numpy(); L=lambda q:round(float(log_loss_vec(np.asarray(q),y).mean()),4); lo=lambda q:np.log(np.clip(q,1e-4,1-1e-4)/(1-np.clip(q,1e-4,1-1e-4)))
a,b=lo(d.p_home),lo(d.market_fair_prob_home)
print('\n==',s,len(d),d.game_date.min(),d.game_date.max(),'| log loss model',L(d.p_home),'line',L(d.market_fair_prob_home))
f=lambda X:LogisticRegression(C=1e6).fit(X,y).coef_[0].round(2)
print(' calibration slope: model',f(np.c_[a]),'line',f(np.c_[b]),'| both together [model, line]',f(np.c_[a,b]))
d=d[d.market_spread_home.notna()&d.market_total.notna()]; gap=(d.pm+d.market_spread_home); err=d.margin_home+d.market_spread_home
print(' margin: sd(model-line)',round(gap.std(),2),'bias',round(gap.mean(),2),'| share of gap that is real:',round(np.polyfit(gap,err,1)[0],3),'| total: sd',round((d.pt-d.market_total).std(),2),'bias',round((d.pt-d.market_total).mean(),2),'real share',round(np.polyfit((d.pt-d.market_total).fillna(0),(d.total_points-d.market_total).fillna(0),1)[0],3))
print(' fit',info[-1])
mn=d.home_prior_games.clip(upper=d.away_prior_games); 
for nm,k in (('games played',pd.cut(mn,[3,10,25,50,99])),('season',d.season)):
    print(' by',nm,{str(i):(len(x),round(float((log_loss_vec(x.p_home.to_numpy(),x.home_win.to_numpy())-log_loss_vec(x.market_fair_prob_home.to_numpy(),x.home_win.to_numpy())).mean()),4),round((x.pm+x.market_spread_home).std(),2)) for i,x in d.groupby(k,observed=True)})
X=d[[c for c in d.columns if d[c].dtype!=object and c not in('season','home_score','away_score','home_win','margin_home','total_points','p_home','pm','pt','line_home','line_away','home_moneyline','away_moneyline') and 'market' not in c and 'raw_game' not in c and 'odds' not in c and 'went' not in c and 'actual' not in c and 'ortg_h'!=c and 'ortg_a'!=c and not c.endswith('_h') and not c.endswith('_a')]].apply(pd.to_numeric,errors='coerce')
r=X.corrwith(-gap).dropna(); r=r.reindex(r.abs().sort_values(ascending=False).index)[:12]; print(' what predicts (line - model):',r.round(2).to_dict())
for c in ('bt_public_home_prob',):
    if c in d: ok=d[c].notna(); print(' ',c,ok.mean(),round(float(log_loss_vec(d[c][ok].to_numpy(),d.home_win[ok].to_numpy()).mean()),4),'model same',round(float(log_loss_vec(d.p_home[ok].to_numpy(),d.home_win[ok].to_numpy()).mean()),4))
