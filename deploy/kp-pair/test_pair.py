import unittest
from unittest.mock import patch
import scan

class Pair(unittest.TestCase):
    def setUp(self):
        self.db=scan.database(':memory:')
        self.t=scan.now()
        self.m=dict(id='10',slug='asc-cbb-a-b-test-pos-3pt5',feeCoefficient=.11,
                    bestBidQuote={'value':.49},bestAskQuote={'value':.5})
        self.e=dict(slug='cbb-a-b-test',startTime=(self.t+scan.dt.timedelta(hours=1)).isoformat())
        self.md=dict(marketSlug=self.m['slug'],state='MARKET_STATE_OPEN',transactTime=self.t.isoformat(),
                     bids=[{'px':{'value':.49},'qty':5}],offers=[{'px':{'value':.5},'qty':100}])
        self.g=dict(game_id='1',home_location='B',away_location='A',v8_margin=14,v8_sigma_m=10)
        self.op={'NCAAB|cbb-a-b-test|SPREAD':dict(open_line=3.5,open_p_mkt_no=.47,first_seen_utc=(self.t-scan.dt.timedelta(hours=10)).isoformat())}
    def tick(self):
        with patch.object(scan,'main_line',return_value=(self.m,3.5)),patch.object(scan,'get',return_value={'marketData':self.md}):
            scan.observe(self.db,{k:dict(model_version=k,sha=k) for k in scan.TAGS}, self.e,
                         {k:self.g for k in scan.TAGS},self.op,scan.Counter(),True,[])
        return scan.rows(self.db)
    def test_independent_entries_and_grading(self):
        self.tick()
        rows=self.tick()
        self.assertEqual(len(rows),2)
        for r in rows:
            self.assertEqual((r['side'],r['ask'],r['qty'],r['fee']),('NO',.51,5,.14))
            self.assertAlmostEqual(r['edge'],r['prob']-.538)
            scan.record_grade(self.db,r,'WON','fixture')
            scan.record_grade(self.db,r,'LOST','fixture')
        self.assertEqual([r['pnl'] for r in scan.rows(self.db)],[2.31,2.31])
    def test_no_phantom_prices(self):
        self.md['bids']=[]
        self.assertFalse(self.tick())
    def test_same_scan_not_opener(self):
        next(iter(self.op.values()))['first_seen_utc']=self.t.isoformat()
        self.assertFalse(self.tick())
    def test_stale(self):
        self.md['transactTime']=(self.t-scan.dt.timedelta(minutes=4)).isoformat()
        self.assertFalse(self.tick())
    def test_score(self):
        r=self.tick()[0]
        teams=[dict(homeAway='home',score=84),dict(homeAway='away',score=81)]
        obj=dict(header=dict(id='1',competitions=[dict(status={'type':dict(completed=True,name='STATUS_FINAL')},competitors=teams)]))
        with patch.object(scan,'get',return_value=obj):
            self.assertEqual(scan.grade_from_score(r),'LOST')
            self.assertEqual(scan.grade_from_score(dict(r,line=-3)),'PUSH')
            self.assertEqual(scan.grade_from_score(dict(r,side='YES',line=3.5)),'WON')
