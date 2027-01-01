"""Games before 2025-11-01 only: three changes to the model itself, against the version in use."""
import sys,json,numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore')
from scipy.stats import norm
from research.providers.claude.evaluation.oos_export import log_loss_vec,week_clusters
from research.providers.claude.evaluation.stats import clustered_paired_bootstrap as cb
from research.providers.claude.models.game_model import ClaudeGameModel
from research.providers.claude.models.tune_ratings import load_games
s=sys.argv[1]; g=load_games(s); g['game_date']=g.game_date.astype(str); g=g[g.game_date<'2025-11-01'].reset_index(drop=True); n=len(g); e=np.linspace(int(.45*n),n,5).astype(int)
def run(core=False,drop=(),**k):
    m=ClaudeGameModel(s,past_lines=True,**k); w=m.prepare(g)
    if drop:
        m.features=[f for f in m.features if not any(x in f for x in drop)]
    o=[]
    for a,b in zip(e[:-1],e[1:]):
        m.fit(w.iloc[:a]); p=m.predict(w.iloc[a:b])
        if core: v=m._views(w.iloc[a:b]); p['p_home']=norm.cdf(v.m_core/m.sd['core']); p['margin']=v.m_core
        o.append(p)
    return pd.concat(o)
base=run(); d=g.loc[base.index]; ok=((d.home_prior_games>=4)&(d.away_prior_games>=4)&d.market_fair_prob_home.notna()&d.market_spread_home.notna()).to_numpy(); y=d.home_win.to_numpy()[ok]; wk=week_clusters(d.game_date[ok]); L=lambda p:np.asarray(log_loss_vec(p.p_home.to_numpy()[ok],y))
b=L(base); print(s,ok.sum(),'in use',round(b.mean(),5),'line',round(float(log_loss_vec(d.market_fair_prob_home.to_numpy()[ok],y).mean()),5))
for nm,k in (('train only on lines',dict(line_weight=1.0)),('ratings + roster only',dict(core=True)),('no short-form/streak inputs',dict(drop=('short','streak','momentum','pdo')))):
    r=run(**k); x=cb(L(r)-b,wk); print('  ',nm,round(L(r).mean(),5),'change',round(x['delta'],5),[round(v,5) for v in x['ci95']],'sd vs line',round(float((r.margin+d.market_spread_home)[ok].std()),2))
