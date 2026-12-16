"""Older games only: does learning from EARLIER closing lines help NBA, NHL and college?

    PYTHONPATH=.:src python <this file> NBA <odds dir>
"""
import sys,json,importlib.util,numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import norm
import research.providers.claude.models.tune_ratings as T, research.providers.claude.models.game_model as G, research.providers.claude.models.dev_check as D
from research.providers.claude.evaluation.stats import clustered_paired_bootstrap as B
from research.providers.claude.evaluation.oos_export import log_loss_vec as LL, week_clusters as W
sp=importlib.util.spec_from_file_location('vs',str(Path(__file__).parents[1]/'2026-12-16-claude-v1-vs-market'/'run.py')); V=importlib.util.module_from_spec(sp); sp.loader.exec_module(V)
s=sys.argv[1]; old=T.load_games
def load(sport,cache=Path('data/cache')):
    d=old(sport,cache); d['gid']=d.game_id.astype(str)
    o=V.load(Path(sys.argv[2])/f'{sport.lower()}.jsonl')
    d=d.merge(o,left_on='gid',right_on='game_id',how='left',suffixes=('','_o'),validate='one_to_one')
    sp=pd.to_numeric(d.close_spread,errors='coerce'); tot=pd.to_numeric(d.close_total,errors='coerce').where(lambda x:x>0)
    d['market_fair_prob_home']=d.close_p; d['market_total']=tot
    d['market_spread_home']=-norm.ppf(d.close_p)*2.4 if sport=='NHL' else sp
    d['line_home']=(tot-d.market_spread_home)/2; d['line_away']=(tot+d.market_spread_home)/2
    return d
T.load_games=D.load_games=load
dev=D.dev_frame(s); print(s,'older games',len(dev),'with a line',int(dev.line_home.notna().sum()),flush=True)
def run(lw,folds=4):
    m=G.ClaudeGameModel(s); m.line_weight=lw
    if lw>0:
        m.rating_cfg=dict(m.rating_cfg,line=CFG); sig=['score','eff','line']
        m.margin_cols=[f'kf_{x}_margin' for x in sig]; m.total_cols=[f'kf_{x}_total' for x in sig]; m.rating_cols=m.margin_cols+m.total_cols+['kf_margin_sd']; m.core_cols=m.margin_cols+G.ROSTER[s]
    w=m.prepare(dev); n=len(w); e=np.linspace(n//2,n,folds+1).astype(int); ps=[]
    for a,b in zip(e[:-1],e[1:]): m.fit(w.iloc[:a]); ps.append(m.predict(w.iloc[a:b]))
    p=pd.concat(ps); g=w.loc[p.index]; ok=(g.home_prior_games>=4)&(g.away_prior_games>=4)&g.close_p.notna(); return p[ok],g[ok]
p0,g=run(0)
G.SIGNALS=T.SIGNALS=dict(T.SIGNALS); T.SIGNALS[s]=dict(T.SIGNALS[s],line=('line_home','line_away'))
CFG=T.tune(s,'line'); p1,g=run(0.8); y=g.home_win.to_numpy(); w=W(g.game_date); sh=lambda r:{k:(round(v,5) if isinstance(v,float) else v) for k,v in r.items()}
print(json.dumps({'n':len(g),'now':round(LL(p0.p_home,y).mean(),5),'with_past_lines':round(LL(p1.p_home,y).mean(),5),'closing_line':round(LL(g.close_p,y).mean(),5),'change':B(np.asarray(LL(p1.p_home,y)-LL(p0.p_home,y)),w),
 'margin_mae':[round((g.margin_home-p.margin).abs().mean(),3) for p in(p0,p1)],'total_mae':[round((g.total_points-p.total).abs().mean(),3) for p in(p0,p1)]}),flush=True)
