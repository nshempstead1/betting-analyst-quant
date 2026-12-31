"""Independent pair of paper ledgers. Only HTTP GETs, never orders."""
import datetime as dt, hashlib, json, math, os, re, sqlite3, time, urllib.request
from collections import Counter
from decimal import Decimal as D, ROUND_HALF_EVEN
from pathlib import Path
from zoneinfo import ZoneInfo

BASE=Path('/var/lib/edge-kp-pair')
ET=ZoneInfo('America/New_York')
GATE='https://gateway.polymarket.us/v1/'
TAGS=('D0','D1')
def now():
    return dt.datetime.now(dt.timezone.utc)

def ts(v):
    return dt.datetime.fromisoformat(v)

def get(url):
    time.sleep(.35)
    with urllib.request.urlopen(url,timeout=6) as response:
        return json.load(response)

def norm(v):
    k=re.sub('[^a-z0-9]','',v.lower())
    return {'appalachianstate':'appstate','uca':'centralarkansas','uncw':'uncwilmington',
            'westga':'westgeorgia','nmstate':'newmexicostate','nau':'northernarizona',
            'connecticut':'uconn','queensnc':'queensuniversity','csun':'calstatenorthridge',
            'longbeachst':'longbeachstate','calbaptist':'californiabaptist'}.get(k,k)

def prices(m):
    return float(m['bestBidQuote']['value']),float(m['bestAskQuote']['value'])

def main_line(e,g):
    candidates=[]
    for m in e['markets']:
        if not re.fullmatch('asc-'+re.escape(e['slug'])+r'-(pos|neg)-\d+(pt\d+)?',m['slug']):
            continue
        if m.get('closed') or not m.get('active') or m.get('hidden'):
            continue
        try:
            yes,no=[next(x for x in m['marketSides'] if x['long']==k) for k in (True,False)]
            if not all(norm(x['team']['name'])==norm(g[role+'_location']) and x['team']['ordering']==role
                       for x,role in [(yes,'away'),(no,'home')]):
                continue
            line=float(yes['description'])
            if line!=-float(no['description']) or abs(line)!=abs(float(m['line'])):
                continue
            b,a=prices(m)
            if 0<b<a<1:
                candidates.append((abs(a+b-1),a-b,m['slug'],m,line))
        except (KeyError,StopIteration,ValueError,TypeError):
            continue
    if candidates:
        return min(candidates,key=lambda c:c[:3])[3:]

def signal(g,line,b,a,opening):
    if not (0<b<a<1 and a-b<=.100001 and abs(line)<=14.5):
        return []
    home=1-(a+b)/2
    delta=line-opening['open_line']
    move=home-opening['open_p_mkt_no']+.04*delta
    z=(g['v8_margin']-line)/max(8.,g['v8_sigma_m'])
    raw=max(.02,min(.98,.5*(1+math.erf(z/math.sqrt(2)))))
    prob=1/(1+math.sqrt((1-raw)*(1-home)/(raw*home)))
    options=[]
    for side,price,p,d in [('YES',a,1-prob,-move),('NO',round(1-b,6),prob,move)]:
        if .38<=price<=.62 and d>=-1e-9:
            options.append((side,price,p,d))
    return options

def fill(price,qty,rate):
    p=D(str(price))
    for n in range(min(int(D(str(qty))),int(D('10')/p)),0,-1):
        f=(D(str(rate))*n*p*(1-p)).quantize(D('.01'),rounding=ROUND_HALF_EVEN)
        if n*p+f<=10:
            return n,float(f),float(n*p+f)
    return 0,0,0

def database(path):
    db=sqlite3.connect(path)
    db.execute('pragma synchronous=FULL')
    db.executescript("""
    create table if not exists plays(id text primary key,body text not null);
    create table if not exists grades(id text primary key,body text not null);
    create table if not exists scans(t text primary key,body text not null);
    create table if not exists openings(id text primary key,body text not null);
    """)
    return db

def rows(db):
    return [dict(json.loads(a),**json.loads(b or '{}')) for a,b in db.execute(
        'select p.body,g.body from plays p left join grades g on p.id=g.id order by p.rowid desc')]

def grade_from_score(r):
    # Only request the exact fixture for an already issued paper play.
    if not r['game'].isdigit():
        return None
    endpoint='https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary?event='
    hdr=get(endpoint+r['game'])['header']
    if str(hdr['id'])!=r['game']:
        return None
    game=hdr['competitions'][0]
    state=game['status']['type']
    if state['name']=='STATUS_CANCELED':
        return 'VOID'
    if not state.get('completed') or state['name']!='STATUS_FINAL':
        return None
    teams={c['homeAway']:c for c in game['competitors']}
    scores={k:int(v['score']) for k,v in teams.items()}
    if scores['away']==scores['home']:
        return None
    diff=scores['away']-scores['home']
    adjusted=(diff if r['side']=='YES' else -diff)+r['line']
    return 'WON' if adjusted>0 else 'LOST' if adjusted<0 else 'PUSH'

def settle(db):
    results={}
    for r in rows(db):
        if 'result' in r or now()<ts(r['start']):
            continue
        try:
            event=r['event']
            if event not in results:
                results[event]=get(GATE+'events/slug/'+event)['event']
            e=results[event]
            market=next((m for m in e['markets'] if str(m['id'])==r['market_id'] and m['slug']==r['market']),{})
            status=market.get('status','').upper()
            if any(k in status for k in ('VOID','CANCEL','INVALID','REFUND')):
                record_grade(db,r,'VOID','Polymarket US')
                continue
            if status in ('MARKET_STATUS_RESOLVED','MARKET_STATUS_SETTLED'):
                winners=[v for v in market['marketSides'] if float(v.get('price',-1))==1]
                if len(winners)==1:
                    side='YES' if winners[0]['long'] else 'NO'
                    record_grade(db,r,'WON' if side==r['side'] else 'LOST','Polymarket US')
                    continue
        except (OSError,ValueError,TypeError,KeyError):
            pass
        try:
            result=grade_from_score(r)
            if result:
                record_grade(db,r,result,'ESPN official final')
        except (OSError,KeyError,TypeError,ValueError,IndexError):
            continue

def record_grade(db,r,result,source):
    pnl={'WON':r['qty']-r['cost'],'LOST':-r['cost'],'VOID':0,'PUSH':0}[result]
    with db:
        db.execute('insert or ignore into grades values(?,?)',(r['id'],json.dumps(dict(result=result,pnl=round(pnl,5),graded=now().isoformat(),source=source))))

def observe(db,models,e,games,ledger,c,allow_book,board):
    slug=e['slug']
    start=ts(e['startTime'])
    chosen=main_line(e,games['D0'])
    if not chosen:
        c['no_line']+=1
        return
    m,line=chosen
    b,a=prices(m)
    key='NCAAB|'+slug+'|SPREAD'
    lk=key+'|L='+str(round(line,2))
    if (start-now()).total_seconds()>21600:
        if a-b<=.100001:
            with db:
                for k in [key,lk]:
                    db.execute('insert or ignore into openings values(?,?)',(k,json.dumps(dict(first_seen_utc=now().isoformat(),open_line=line,open_p_mkt_no=1-(a+b)/2))))
        c['early']+=1
        return
    c['in_window']+=1
    g=games['D0']
    item=dict(matchup=g['away_location']+' @ '+g['home_location'],start=e['startTime'],line=line,
              away=g['away_location'],bid=b,ask=a,checked=now().isoformat(),status='Missing opener')
    for k,v in games.items():
        z=(v['v8_margin']-line)/max(8.,v['v8_sigma_m'])
        raw=max(.02,min(.98,.5*math.erfc(z/math.sqrt(2))))
        mid=(b+a)/2
        item[k]=1/(1+math.sqrt((1-raw)*(1-mid)/(raw*mid)))
    board.append(item)
    op=next((ledger[k] for k in [lk,key] if k in ledger and ledger[k].get('first_seen_utc') and
             (start-ts(ledger[k]['first_seen_utc'])).total_seconds()>21600 and ledger[k].get('open_line') is not None and
             0<float(ledger[k]['open_p_mkt_no'])<1),None)
    if not op:
        c['no_open']+=1
        return
    rate=float(m['feeCoefficient'])
    if not 0<rate<=.2:
        raise ValueError('fee')
    c['paired']+=1
    item['status']='Below threshold or movement blocked'
    preview={k:signal(g,line,b,a,op) for k,g in games.items()}
    if not any(p-price>=.05 for options in preview.values() for _,price,p,_ in options):
        return
    item['status']='Awaiting depth'
    c['needs_depth']+=1
    if not allow_book:
        c['depth_blocked']+=1
        return
    md=get(GATE+'markets/'+m['slug']+'/book')['marketData']
    recv=now()
    if (md['marketSlug']!=m['slug'] or md['state']!='MARKET_STATE_OPEN' or not md.get('transactTime')
        or not 0<=(recv-ts(md['transactTime'])).total_seconds()<=120 or recv>=start):
        c['stale']+=1
        return
    bids,asks=[[(float(x['px']['value']),float(x['qty'])) for x in md[k] if float(x['qty'])>0] for k in ('bids','offers')]
    if not bids or not asks:
        c['one_sided']+=1
        return
    b,bq=max(bids)
    a,aq=min(asks)
    item['status']='Depth checked · no qualifying price'
    c['depth_ok']+=1
    with db:
        for tag,g in games.items():
            for side,price,p,d in signal(g,line,b,a,op):
                available=aq if side=='YES' else bq
                n,f,cost=fill(price,available,rate)
                if not n or n<float(m.get('minimumTradeQty') or 0) or not .05<=p-cost/n<=.25:
                    continue
                issue=now()
                if issue>=start or (issue-recv).total_seconds()>5:
                    continue
                item['status']='Qualified'
                iid=tag+'|'+g['game_id']
                body=dict(id=iid,tag=tag,game=g['game_id'],version=models[tag]['model_version'],sha=models[tag]['sha'],
                    event=slug,market=m['slug'],market_id=str(m['id']),start=start.isoformat(),issued=issue.isoformat(),
                    matchup=g['away_location']+' @ '+g['home_location'],team=g['away_location' if side=='YES' else 'home_location'],
                    line=line if side=='YES' else -line,side=side,ask=price,bestBid=b,bestAsk=a,available=available,
                    prob=p,edge=p-cost/n,fee=f,rate=rate,qty=n,cost=cost,exchange=md['transactTime'],
                    received=recv.isoformat(),opening=op,movement=d)
                c['issued']+=db.execute('insert or ignore into plays values(?,?)',(iid,json.dumps(body,allow_nan=False))).rowcount

def scan(db,c,info):
    day=now().astimezone(ET).date()
    dest=BASE/day.isoformat()
    if not dest.exists():
        c['awaiting_fit']=1
        return
    manifest=json.loads((dest/'manifest.json').read_text())
    models={}
    pairs={}
    for idx,k in enumerate(TAGS):
        f=dest/(k+'.json')
        raw=f.read_bytes()
        a=json.loads(raw)
        sha=hashlib.sha256(raw).hexdigest()
        if (sha!=manifest['files'][f.name] or ts(manifest['published'])>=now()
            or a['config']['kenpom_snapshot_date']!=(day-dt.timedelta(days=idx)).isoformat()):
            raise ValueError('forecast integrity')
        models[k]=dict(a,sha=sha)
        info[k]=dict(snapshot=a['config']['kenpom_snapshot_date'],captured=a['capture']['captured_utc'],
                     generated=a['fit_finished'],version=a['model_version'],sha=sha)
        for g in a['games']:
            if g['has_kenpom'] and g['scheduled_start_utc'] and ts(g['scheduled_start_utc']).astimezone(ET).date()==day:
                pairs.setdefault(g['game_id'],{})[k]=g
    pairs=[p for p in pairs.values() if len(p)==2 and all(p['D0'][f]==p['D1'][f] for f in
           ('home_location','away_location','scheduled_start_utc'))]
    info['board']=[]
    c['forecast_pairs']=len(pairs)
    ledger=json.loads(Path('/opt/betting-analyst-quant/data/cache/opening_market_quotes.json').read_text())
    for k,b in db.execute('select id,body from openings'):
        ledger.setdefault(k,json.loads(b))
    events={}
    for offset in range(0,600,100):
        page=get(GATE+f'events?series_id=7&active=true&closed=false&limit=100&offset={offset}')['events']
        for e in page:
            if (re.fullmatch(r'cbb-[a-z0-9]+-[a-z0-9]+-\d{4}-\d\d-\d\d',e['slug']) and e.get('startTime')
                and ts(e['startTime'])>now() and ts(e['startTime']).astimezone(ET).date()==day):
                events[e['slug']]=e['startTime']
        if len(page)<100:
            break
    c['listed']=len(events)
    allow_book=True
    for slug in sorted(events,key=events.get):
        try:
            e=get(GATE+'events/slug/'+slug)['event']
            if e['slug']!=slug or e.get('live') or e.get('closed') or ts(e['startTime'])<=now():
                continue
            away,home=e['teams'][:2]
            candidates=[p for p in pairs if norm(p['D0']['away_location'])==norm(away['name'])
                and norm(p['D0']['home_location'])==norm(home['name'])
                and ts(p['D0']['scheduled_start_utc'])==ts(e['startTime'])]
            if len(candidates)!=1:
                c['unmatched']+=1
                continue
            c['linked']+=1
            observe(db,models,e,candidates[0],ledger,c,allow_book,info["board"])
        except urllib.error.HTTPError as ex:
            if ex.code==429:
                allow_book=False
                c['limited']+=1
            else:
                c['errors']+=1
        except (KeyError,ValueError,OSError,TypeError,IndexError):
            c['errors']+=1

def main():
    if os.environ.get('POLYMARKET_LIVE_TRADING')!='0':
        raise SystemExit('paper-only')
    db=database(BASE/'paper.sqlite3')
    c=Counter()
    info={}
    try:
        scan(db,c,info)
    except (ValueError,OSError,KeyError) as ex:
        print(type(ex).__name__)
        c['failed']=1
    settle(db)
    stamp=now().isoformat()
    data=dict(utc=stamp,stats=c,board=info.pop('board',[]),models=info)
    with db:
        db.execute('insert into scans values(?,?)',(stamp,json.dumps(data)))
    data['plays']=rows(db)
    tmp=BASE/'dashboard.tmp'
    tmp.write_text(json.dumps(data,allow_nan=False))
    os.replace(tmp,BASE/'dashboard.json')
    print(stamp,dict(c))
    if c['failed']:
        raise SystemExit(1)
if __name__=='__main__':
    main()
