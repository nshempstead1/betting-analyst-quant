"""Public GETs only. Store every returned level for pregame main lines."""
import datetime as dt, gzip, json, math, os, re, shutil, time, urllib.request
from pathlib import Path

def now():
    return dt.datetime.now(dt.timezone.utc)

def get(route):
    time.sleep(13 if route.startswith('markets/') else .25)
    sent=now()
    try:
        with urllib.request.urlopen('https://gateway.polymarket.us/v1/'+route, timeout=5) as response:
            payload=json.load(response)
            if route.startswith('markets/'):
                payload['marketData']['_request']=sent.isoformat()
            return payload
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            retry=exc.headers.get('Retry-After','300')
            delay=int(retry) if retry.isdigit() else 300
            Path('resume').write_text(str(time.time()+max(90,delay)))
            raise Throttled from exc
        raise

class Throttled(Exception):
    pass

def levels(rows, reverse):
    clean = []
    for row in rows:
        p,q = float(row['px']['value']),float(row['qty'])
        if 0<p<1 and math.isfinite(q) and q>0:
            clean.append([p,q])
    return sorted(clean,reverse=reverse)

def select(event):
    best = {}
    for m in event['markets']:
        slug=m['slug']
        if not m.get('active') or m.get('closed') or m.get('hidden'):
            continue
        kind=slug[:3]
        suffix={'aec':'','asc':r'-(?:pos|neg)-\d+(?:pt\d+)?','tsc':r'-(?:total-)?\d+(?:pt\d+)?'}.get(kind)
        if suffix is None or not re.fullmatch(kind+'-'+re.escape(event['slug'])+suffix,slug):
            continue
        try:
            bid,ask=[float(m[k]['value']) for k in ('bestBidQuote','bestAskQuote')]
        except (KeyError,ValueError,TypeError):
            continue
        if not 0<bid<ask<1:
            continue
        rank=(abs(bid+ask-1),ask-bid,slug)
        if kind not in best or rank<best[kind][0]:
            best[kind]=(rank,m)
    return [best[k][1] for k in ('asc','aec','tsc') if k in best]

def main():
    begin=now()
    if Path('resume').exists() and time.time()<float(Path('resume').read_text()):
        return
    if shutil.disk_usage('.').free<5*1024**3:
        raise RuntimeError('low storage')
    errors=0
    events={}
    limited=False
    last=json.loads(Path('last.json').read_text()) if Path('last.json').exists() else {}
    for series in (7,4,2,6,225):
        if sum(key.startswith("cbb-") for key in events)>=14:
            break
        for offset in range(0,500,100):
            try:
                rows=get(f'events?series_id={series}&active=true&closed=false&limit=100&offset={offset}')['events']
                for e in rows:
                    if re.fullmatch(r'(cbb|nba|nfl|nhl|cfb)-[a-z0-9]+-[a-z0-9]+-\d{4}-\d\d-\d\d',e['slug']) and e.get('startTime') and not e.get('live'):
                        start=dt.datetime.fromisoformat(e['startTime'])
                        if 0<(start-begin).total_seconds()<=26*3600:
                            events[e['slug']]=start
                if len(rows)<100:
                    break
            except Throttled:
                print("Rate limited during discovery",flush=True)
                return
            except (OSError,KeyError,ValueError,TypeError):
                errors+=1
                break
    counts={}
    seen=0
    path=Path(begin.strftime('%Y%m%dT%H%M%SZ.jsonl.gz'))
    with gzip.open(path.with_suffix('.part'),'xt') as f:
        pending=[]
        order=sorted(events,key=lambda s: (not s.startswith('cbb-'),last.get(s,0),events[s]))
        for slug in order:
            if sum(m['slug'].startswith('asc-cbb-') for _,_,m in pending)>=14:
                break
            if (now()-begin).total_seconds()>245:
                break
            try:
                event=get('events/slug/'+slug)['event']
                start=dt.datetime.fromisoformat(event['startTime'])
                if event['slug']!=slug or event.get('live') or start<=now() or event.get('closed'):
                    continue
                seen+=1
                for m in select(event):
                    pending.append((slug,start,m))
            except Throttled:
                limited=True
                break
            except (OSError,KeyError,ValueError,TypeError):
                errors+=1
        def priority(item):
            slug,start,m=item
            key=m['slug']
            return (not key.startswith('asc-cbb-'),last.get(key,0),not key.startswith('asc-'),start)
        for slug,start,m in sorted(pending,key=priority)[:14]:
            if limited or (now()-begin).total_seconds()>265:
                break
            if now()>=start:
                continue
            try:
                last[slug]=last[m['slug']]=time.time()
                b=get('markets/'+m['slug']+'/book')['marketData']
                recv=now()
                if recv>=start or b['marketSlug']!=m['slug'] or b['state']!='MARKET_STATE_OPEN':
                    continue
                bids=levels(b['bids'],True)
                asks=levels(b['offers'],False)
                if not bids or not asks or bids[0][0]>=asks[0][0]:
                    continue
                row=dict(event=slug,market=m['slug'],market_id=m['id'],line=m.get('line'),
                         start=start.isoformat(),request=b['_request'],received=recv.isoformat(),
                         exchange=b.get('transactTime'),fee=m.get('feeCoefficient'),minimum=m.get('minimumTradeQty'),
                         bids=bids,asks=asks)
                f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
                f.flush()
                key=m['slug'][:7]
                counts[key]=counts.get(key,0)+1
            except Throttled:
                limited=True
                break
            except (OSError,KeyError,ValueError,TypeError):
                errors+=1
    Path('last.tmp').write_text(json.dumps({k:v for k,v in last.items() if time.time()-v<172800}))
    os.replace('last.tmp','last.json')
    os.replace(path.with_suffix('.part'),path)
    Path('status.tmp').write_text(json.dumps(dict(utc=now().isoformat(),file=str(path),eligible=len(events),visited=seen,books=counts,errors=errors,rate_limited=limited,targets=len(pending))))
    os.replace('status.tmp','status.json')
    if errors and not counts:
        raise RuntimeError('no books captured during errors')

if __name__=='__main__':
    main()
