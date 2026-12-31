"""Run the Antigravity trainer twice, changing only the KenPom cutoff."""
import datetime as dt, hashlib, json, os, sys, tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path('/var/lib/edge-kp-pair')
SRC=Path('/opt/quant-lab-v2/workspaces/antigravity/ncaab_beat_book')
KP=Path('/opt/quant-lab-v2/data/kenpom_official')
ET=ZoneInfo('America/New_York')
def now():
    return dt.datetime.now(dt.timezone.utc)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def fit():
    day=now().astimezone(ET).date()
    dest=ROOT/day.isoformat()
    if dest.exists():
        return
    sys.path.insert(0,str(SRC))
    import refresh_ag_v8_ncaab_live as trainer
    original=trainer.attach_kenpom_d0_with_prospective
    code={p.name:digest(p) for p in [Path(__file__),Path(trainer.__file__),Path(trainer.bm.__file__),Path(trainer.w1.__file__),Path(trainer.w2.__file__)]}
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        base=Path(temp)
        out=base/'publish'
        out.mkdir()
        for lag in [0,1]:
            tag='D'+str(lag)
            cutoff=(day-dt.timedelta(days=lag)).isoformat()
            src=base/tag
            src.mkdir()
            for p in (KP/'archive_pit').glob('*.json'):
                if p.name.startswith('preseason_') or (p.name.startswith('archive_') and p.stem[8:]<'2026-12-24'):
                    (src/p.name).symlink_to(p)
            selected=None
            for folder in sorted((KP/'prospective_snapshots').glob('20*')):
                if folder.name>cutoff:
                    continue
                path=folder/'ratings.json'
                meta=json.loads((folder/'manifest.json').read_text())['endpoints']['ratings']
                captured=dt.datetime.fromisoformat(meta['captured_utc'])
                if (captured>=now() or captured.astimezone(ET).date().isoformat()!=folder.name
                    or digest(path)!=meta['sha256'] or meta['rows']<300):
                    raise ValueError('invalid capture '+folder.name)
                (src/('archive_'+folder.name+'.json')).symlink_to(path)
                if folder.name==cutoff:
                    selected=meta
            if not selected:
                raise ValueError('missing ratings '+cutoff)
            def attach(master):
                m=master.copy()
                dates=trainer.pd.to_datetime(m.game_date.clip(upper=day.isoformat()))
                m['game_date']=(dates-trainer.pd.Timedelta(days=lag)).dt.strftime('%Y-%m-%d')
                return original(m)
            trainer.attach_kenpom_d0_with_prospective=attach
            trainer.KP_DIR=src
            trainer.KP_PROSP_DIR=base/'disabled'
            trainer.PROD_CACHE_OUT=out/(tag+'.json')
            trainer.MODEL_VERSION='ag_kp_pair_v1_'+tag
            if trainer.main():
                raise RuntimeError('fit failed')
            f=trainer.PROD_CACHE_OUT
            a=json.loads(f.read_text())
            if a['config']['kenpom_snapshot_date']!=cutoff or a['config']['data_cutoff_date']>=day.isoformat():
                raise ValueError('unexpected date')
            a['config']['kenpom_source']='verified_daily_'+tag
            a['capture']=selected
            a['code']=code
            a['fit_finished']=now().isoformat()
            f.write_text(json.dumps(a,allow_nan=False))
        (out/'manifest.json').write_text(json.dumps(dict(published=now().isoformat(),files={p.name:digest(p) for p in out.glob('*.json')})))
        out.rename(dest)
if __name__=='__main__':
    fit()
