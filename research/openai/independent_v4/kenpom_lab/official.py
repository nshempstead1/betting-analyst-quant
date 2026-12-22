"""Private historical KenPom archive reader. No API or credential handling."""
from study import *
import re,csv,unicodedata
from collections import Counter
root=Path('/opt/quant-lab-v2/data/kenpom_official/archive_pit')
def norm(t):
 t=unicodedata.normalize('NFKD',t).encode('ascii','ignore').decode().lower()
 t=re.sub(r'^st\.\s+', 'saint ', t)
 t=re.sub(r'\bst\.$','state',t)
 return re.sub('[^a-z0-9]','',t)
def mapping(names,teams):
 aliases={'connecticut':'uconn','northcarolinastate':'ncstate','miamifl':'miami','pitt':'pittsburgh','umass':'massachusetts','mississippi':'olemiss','southerncalifornia':'usc','centralflorida':'ucf','nevadalasvegas':'unlv','texaselpaso':'utep','louisianastate':'lsu','virginiacommonwealth':'vcu','southernmethodist':'smu','texaschristian':'tcu','brighamyoung':'byu'}
 index=defaultdict(list)
 for t in teams:index[norm(t)].append(t)
 candidates={}
 for name in names:
  k=norm(name)
  if k not in index:k=aliases.get(k,k)
  if len(index[k])==1:candidates[name]=index[k][0]
 counts=Counter(candidates.values())
 return {t:v for t,v in candidates.items() if counts[v]==1}
def inputs():
 first=starts(d)
 rows=[];maps={};hashes={}
 for s in first:
  path=root/f'preseason_{s}.json'
  raw=path.read_bytes();hashes[path.name]=hashlib.sha256(raw).hexdigest()
  pre=json.loads(raw)
  season=d[d.season==s];names=set(season.home_team)|set(season.away_team)
  maps[s]=mapping([x['TeamName'] for x in pre],names)
  for x in pre:
   if any('final' in c.lower() or 'change' in c.lower() for c in x):raise ValueError('unsafe preseason schema')
   assert x['Provenance']=='OFFICIAL_KENPOM_API' and x['Preseason'] is True and x['Season']==s
   t=maps[s].get(x['TeamName'])
   if t:rows.append(dict(team=t,season=s,adj_em=x['AdjEM'],archive_date=x['ArchiveDate'],available_date=x['ArchiveDate'],preseason='true'))
 for path in sorted(root.glob('kenpom_pit_*.csv')):
  dt=date.fromisoformat(path.stem[-10:])
  if dt>=date(2026,12,14):continue
  s=dt.year+int(dt.month>=10)
  if s not in first:continue
  raw=path.read_bytes();hashes[path.name]=hashlib.sha256(raw).hexdigest()
  for x in csv.DictReader(raw.decode('utf-8-sig').splitlines()):
   if any('final' in c.lower() or 'change' in c.lower() for c in x):raise ValueError('unsafe daily schema')
   assert x['ArchiveDate']==dt.isoformat() and x['Preseason']=='False' and x['Provenance']=='OFFICIAL_KENPOM_API'
   t=maps[s].get(x['Team'])
   if t:rows.append(dict(team=t,season=s,adj_em=x['AdjEM'],archive_date=x['ArchiveDate'],available_date=x['ArchiveDate'],preseason='false'))
 return Archive(rows,first),hashes
if __name__=='__main__':
 a,hashes=inputs()
 version=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()+b''.join(Path(p).read_bytes() for p in ('official.py','archive.py','state.py','study.py','speed.py'))).hexdigest()
 path=K/('official-'+version)
 path.mkdir(exist_ok=True)
 (path/'ATTRIBUTION.txt').write_text(ATTRIBUTION+' Historical prior-day rule, not publication-time verified.')
 (path/'input_hashes.json').write_text(json.dumps(hashes))
 print('matched',len(align(cohort(),a)))
 run(a,path)
 print('private run complete')
