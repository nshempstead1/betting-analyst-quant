"""Exercise the shipped dashboard with synthetic ledger records. No server or live data."""
import ast
import re
import shutil
import subprocess
import unittest
from pathlib import Path


class TestModelPlaysBoard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "src/betting_analyst/dashboard.py"
        cls.html = next(
            ast.literal_eval(n.value)
            for n in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "DASHBOARD_HTML"
        )
        cls.js = cls.html.split("<script>", 1)[1].split("</script>", 1)[0]

    def test_one_home_on_desktop_and_mobile(self):
        for prefix in ("nt", "mn"):
            self.assertRegex(self.html, rf"""id="{prefix}-picks"[^>]*showTab\('picks'\)""")
        self.assertEqual(self.html.count('id="tab-picks"'), 1)
        self.assertIn('<section id="tab-desk" class="hidden">', self.html)
        self.assertIn("if (t === 'paper') t = 'picks';", self.js)
        for marker in ('id="tab-paper"', 'id="nt-paper"', 'id="op-tbl-plays"',
                       'id="pt-tier"', 'id="pt-tbl-challengers"', 'id="bv-cnt"'):
            self.assertNotIn(marker, self.html)
        board = self.html.split('<section id="tab-picks">')[1].split('</section>')[0]
        self.assertNotIn("Experimental", board)
        self.assertIn("Upcoming", board)
        self.assertIn("Earlier versions", board)
        self.assertNotIn("/api/official-plays", self.js)

    @unittest.skipUnless(shutil.which("node"), "Node.js required for dashboard runtime checks")
    def test_javascript(self):
        subprocess.run(["node", "--check"], input=self.js, text=True, check=True)

    def board_context(self):
        script = self.js[self.js.index("function _ptEsc"):self.js.index("let playRequest")]
        self.assertNotIn("fetch(", script)
        ids = re.findall(r'id="(mp-[a-z-]+)"', self.html)
        setup = r"""
const assert = require('node:assert/strict');
const ids = IDS;
let SELECTED_SLUGS=new Set(), CUSTOM_PLAYS={}, CUSTOM_STAKES={}, DATA={}, CUR_TAB='picks';
const window={};
const nodes = new Map(ids.map(id => [id, {
    id, value:'', hidden:false, dataset:{}, querySelectorAll(){return [];},
    replaceChildren(...opts){this.value=opts[0].value;this.options=opts;},
    addEventListener(type,fn){this[type]=fn;}
}]));
const document = {getElementById: id => nodes.get(id)};
class Option { constructor(label,value){this.label=label;this.value=value;} }
const dom = k => nodes.get('mp-'+k);
const change = (key,value) => {
    dom(key).value=value;
    dom('controls').change({target:dom(key)});
};
const view = name => dom('switch').click({target:{dataset:{view:name}}});
const list = () => dom('list').innerHTML;
const stats = () => dom('stats').innerHTML;
const stamp = ms => new Date(Date.now()+ms).toISOString();
dom('group').value='current';
dom('sort').value='day';
""".replace("IDS", repr(ids))
        return setup + script

    @unittest.skipUnless(shutil.which("node"), "Node.js required for dashboard runtime checks")
    def test_current_issued_only_and_aligned_records(self):
        assertions = r"""
Date.now=()=>Date.parse('2026-12-24T20:00:00Z');
const tier='PROSPECTIVE_EXPERIMENTAL';
const active={agent:'antigravity',sport:'NFL',model_version:'example_v6',qualification_tier:tier,status:'ACTIVE_PROSPECTIVE'};
const goalie={...active,agent:'claude',sport:'NHL',model_version:'example_v3.2'};
const pending={...active,agent:'codex',sport:'ALL',model_version:'new',status:'PENDING_CODEX_SUBMISSION'};
const play={provider:'antigravity',model_version:'example_v6',sport:'NFL',qualification_tier:tier,
    current_status:'OPEN',market_slug:'spread',side:'NO',market:'SPREAD',line:4.5,probability:.65,
    issue_utc:stamp(-3000),scheduled_start_utc:stamp(120000),selection:'Signed side +4.5',issuance_id:'p1'};
const old={...play,issuance_id:'old',model_version:'previous_v4',selection:'old pick',qualification_tier:'QUALIFIED_OFFICIAL'};
const won={...play,issuance_id:'w',current_status:'WON',units_pnl:1.5,clv_cents:0,was_withdrawn:true};
const lost={...won,issuance_id:'l',current_status:'LOST',units_pnl:-1,was_withdrawn:false,clv_cents:null};
const later={...play,issuance_id:'late',current_status:'WITHDRAWN',was_withdrawn:true,selection:'withdrawn'};
const other={...play,provider:'claude',sport:'NHL',model_version:'example_v3.2',issuance_id:'p2',
    selection:'Other <svg onload=bad()>',side:'YES',flags:['STALE_QUOTE']};
const rows=[old,play,play,lost,won,later,other,
    {...play,issuance_id:'wrong',sport:'NBA',selection:'wrong sport'},
    {...play,issuance_id:'unknown',provider:'claude',selection:'wrong agent'},
    {...play,issuance_id:'miss',qualification_tier:null,selection:'no tier'}];
const data={generated_utc:stamp(0),prospective_challengers:[active,goalie,pending],plays:rows};
modelBoard.show(data);
assert.equal(dom('nav-count').textContent,'2');
assert.equal(dom('count').textContent,'2 of 2 plays');
assert.match(list(),/Signed side \+4.5/);
assert.match(list(),/Evaluator pick/);
assert.match(list(),/STALE_QUOTE/);
assert.match(list(),/Other &lt;svg/);
assert.doesNotMatch(list(),/wrong|old pick|no tier|withdrawn|<svg|EXP|Experimental/);
assert.match(stats(),/Issued<\/span><strong>5</);
assert.match(stats(),/1–1–0–0/);
assert.match(stats(),/25.0%/);
assert.match(stats(),/0.00¢/);
assert.match(dom('roster').innerHTML,/Awaiting registration/);
view('graded');
assert.equal(dom('count').textContent,'2 of 2 plays');
assert.match(list(),/Withdrawn/);
view('all');
assert.match(list(),/withdrawn/);
change('sport','NHL');
assert.match(stats(),/Issued<\/span><strong>1</);
assert.doesNotMatch(stats(),/25.0%|0.00¢/);
assert.doesNotMatch(list(),/Signed side/);
change('group','history');
assert.match(list(),/old pick/);
assert.doesNotMatch(list(),/Other|Signed side/);
modelBoard.home();
assert.doesNotMatch(list(),/old pick/);
modelBoard.show({...data,prospective_challengers:[pending]});
assert.match(list(),/No upcoming plays/);
assert.equal(dom('nav-count').textContent,'0');
modelBoard.show({...data,plays:[old],generated_utc:stamp(-3600000)});
assert.match(list(),/No upcoming plays/);
assert.match(dom('notice').textContent,/out of date/);
const many=Array.from({length:51},(_,i)=>({...play,issuance_id:'play'+i}));
modelBoard.show({...data,plays:many,reconciliation_audit:{plays_payload_truncated:true}});
assert.match(dom('notice').textContent,/Partial history/);
assert.equal(dom('count').textContent,'50 of 51 plays');
dom('more').onclick();
assert.equal(dom('count').textContent,'51 of 51 plays');
modelBoard.error();
assert.match(dom('notice').textContent,/Refresh failed/);
"""
        subprocess.run(["node"], input=self.board_context() + assertions, text=True, check=True)

    def test_manual_slip_mount_and_empty_guards(self):
        self.assertEqual(self.html.count('id="model-slip"'), 1)
        self.assertIn("mountModelSlip(t)", self.js)
        for agent in ("antigravity", "claude", "codex", "combined"):
            self.assertIn(f'data-agent="{agent}"', self.html)
        self.assertIn("if (!selected.length && CUR_TAB==='picks')", self.js)
        for name in ("previewStraightSlip", "previewParlayAsStraight", "previewRRAsStraight",
                     "previewPriceLadder", "requestParlayQuote", "requestRoundRobinQuotes"):
            self.assertIn("async function " + name + "() {\n  if (!checkModelSlip()) return;", self.js)

    @unittest.skipUnless(shutil.which("node"), "Node.js required for dashboard runtime checks")
    def test_equal_thirds_ranking_and_manual_ticket(self):
        book = self.js[self.js.index("async function readModelBook"):self.js.index("function showModelSlip")]
        preview = self.js[self.js.index("async function previewStraightSlip"):self.js.index("async function previewParlayAsStraight")]
        guard = self.js[self.js.index("function modelSelectionConflict"):self.js.index("document.getElementById('mp-filters').onclick")]
        assertions = r"""
const now=Date.parse('2026-12-24T21:30:00Z');
Date.now=()=>now;
const tier='PROSPECTIVE_EXPERIMENTAL';
const agents=['antigravity','claude','codex'];
const models=agents.map(agent=>({agent,sport:'NBA',model_version:agent+'_current',
  qualification_tier:tier,status:'ACTIVE_PROSPECTIVE'}));
const plays=agents.map((provider,i)=>({
  provider,sport:'NBA',model_version:provider+'_current',qualification_tier:tier,
  issuance_id:'id'+i,market:'SPREAD',line:4.5,market_slug:'nba-test-4pt5',side:i===1?'NO':'YES',
  selection:i===1?'Away +4.5 (NO)':'Home -4.5 (YES)',current_status:'OPEN',pregame_valid:true,
  flags:[],probability:[.9,.6,.5][i],displayed_price:.53,edge:[.35,.05,-.05][i],
  current_price:i===1?.55:.47,current_quote_utc:stamp(-15000),issue_utc:stamp(-50000),
  quote_utc:stamp(-52000),scheduled_start_utc:stamp(300000)
}));
const [ag,cc,cx]=plays;
const show=(rows=plays,roster=models,extra={})=>modelBoard.show({
  plays:rows,prospective_challengers:roster,generated_utc:stamp(-1000),...extra});
const choose=agent=>dom('tabs').click({target:{dataset:{agent}}});
const click=id=>dom('list').click({target:{closest:()=>({dataset:{bet:id}})},preventDefault(){}});
const currentBook={ok:true,book_ok:true,status:'MARKET_STATUS_OPEN',market_slug:cc.market_slug,
  checked_utc:stamp(-1000),tick:.01,yes_bid:.46,yes_ask:.48,no_bid:.52,no_ask:.54,
  yes_asks:[{price:.48,contracts:25}],no_asks:[{price:.54,contracts:25}]};
let book=currentBook, requests=[],opened=0;
async function fetch(url,opts) {
    assert.equal(opts.cache,'no-store');
    assert.equal(opts.method,undefined);
    requests.push(url);
    return {ok:true,json:async()=>book};
}
function _defaultStakeForNewPick(){return 25;}
function switchSlipTab(name){assert.equal(name,'straight');}
function showModelSlip(open){if(open)opened++;}
const reset=()=>{ SELECTED_SLUGS.clear(); CUSTOM_PLAYS={}; };
const previews=[], alerts=[];
const alert=msg=>alerts.push(msg);
function _getSelectedPlays(){return [...SELECTED_SLUGS].map(k=>CUSTOM_PLAYS[k]);}
async function _postCustomOrdersPreview(items,style){previews.push({items,style});}
nodes.set('slate-style',{value:'ioc'});
(async()=>{
    show();
    choose('combined');
    assert.match(list(),/60.0%/); // (.90 + (1 - .60) + .50)/3
    assert.match(list(),/11.0¢/); // .60 - .47 - .02
    assert.match(list(),/Claude · YES/);
    assert.equal(dom('stats').hidden,true);
    assert.equal(dom('count').textContent,'1 of 1 matches');
    const variant={...ag,probability:.6,model_version:'v2',issuance_id:'extra'};
    const roster=[...models,{...models[0],model_version:'v2'}];
    show([...plays,variant,{...ag,issuance_id:'earlier',probability:.01,issue_utc:stamp(-51000)}],roster);
    assert.match(list(),/55.0%/);
    assert.match(list(),/75.0%/);
    assert.equal(dom('nav-count').textContent,'5');
    for(const change of [{line:-4.5},{scheduled_start_utc:stamp(200000)},{market:'TOTAL'},
      {side:'HOME'},{horizon:'other'},{market_slug:'different'},{probability:null},
      {was_withdrawn:true},{flags:['STALE_QUOTE']},{current_status:'LOST'},{pregame_valid:false},
      {qualification_tier:'QUALIFIED_OFFICIAL'},{model_version:'codex_old'}]){
      show([ag,cc,{...cx,...change}]);
      assert.match(list(),/No matching three-agent/);
    }
    show(plays,[models[0],models[1],{...models[2],status:'PENDING_CODEX_SUBMISSION'}]);
    assert.match(dom('method').textContent,/Waiting for Codex U03/);
    assert.doesNotMatch(list(),/data-bet/);
    choose('codex');
    assert.match(dom('method').textContent,/Codex U03/);
    assert.doesNotMatch(list(),/data-bet/);
    choose('combined');
    show();
    const key=list().match(/data-bet="([^"]+)"/)[1];
    await click(key);
    assert.equal(CUSTOM_PLAYS[ag.market_slug].agentName,'Combined');
    assert.ok(Math.abs(CUSTOM_PLAYS[ag.market_slug].raw_model_prob-.6)<1e-9);
    assert.equal(modelBoard.validSlip(),true);
    show([ag,cc]);
    assert.equal(modelBoard.validSlip(),false);
    reset();
    choose('');
    const many=Array.from({length:51},(_,i)=>({...ag,issuance_id:'m'+i,selection:'rank_'+i+'!',
      scheduled_start_utc:stamp(120000+i*1000),probability:.48+i*.005,edge:1-i*.01}));
    show(many);
    assert.match(list(),/rank_50!/);
    assert.doesNotMatch(list(),/rank_0!/);
    change('sort','start');
    assert.match(list(),/rank_0!/);
    assert.doesNotMatch(list(),/rank_50!/);
    change('sort','edge');
    show([{...ag,current_quote_utc:stamp(-350000)}]);
    assert.match(list(),/Net edge at issue/);
    assert.match(list(),/35.0¢/);
    choose('claude');
    show();
    assert.match(list(),/data-bet="id1"/);
    requests=[];
    await Promise.all([click(cc.issuance_id),click(cc.issuance_id)]);
    assert.deepEqual(requests,['/api/market/book?slug=nba-test-4pt5']);
    assert.equal(SELECTED_SLUGS.size,1);
    const ticket=CUSTOM_PLAYS[cc.market_slug];
    assert.equal(ticket.side,'NO');
    assert.equal(ticket.price_paid,.54);
    assert.equal(ticket.effective_cost,.56);
    assert.equal(ticket.maker_bid_price,.53);
    assert.match(ticket.selection,/NO/);
    assert.equal(ticket.checked_utc,'2026-12-24T21:29:59.000Z');
    assert.ok(Math.abs(ticket.edge-.04)<1e-9);
    assert.equal(CUSTOM_STAKES[cc.market_slug],25);
    assert.equal(previews.length,0);
    assert.equal(modelSelectionConflict(cc.market_slug,'YES'),true);
    assert.equal(modelSelectionConflict(cc.market_slug,'NO'),false);
    assert.match(list(),/Line -4.5/);
    assert.match(list(),/Issued ask/);
    await previewStraightSlip();
    assert.equal(previews.length,1);
    assert.equal(previews[0].items[0].side,'NO');
    assert.equal(previews[0].items[0].stake_usd,25);
    assert.equal(previews[0].items[0].market_slug,cc.market_slug);
    assert.equal(previews[0].style,'ioc');
    choose('antigravity');
    await click(ag.issuance_id);
    assert.equal(requests.length,1);
    assert.equal(CUSTOM_PLAYS[cc.market_slug],ticket);
    assert.match(dom('feedback').textContent,/other selection/);
    show([ag,{...cc,was_withdrawn:true},cx]);
    assert.equal(modelBoard.validSlip(),false);
    await previewStraightSlip();
    assert.equal(previews.length,1);
    assert.match(alerts.at(-1),/unavailable/);
    reset();
    await previewStraightSlip();
    assert.equal(previews.length,1);
    choose('claude');
    show();
    for (const patch of [{status:'CLOSED'},{book_ok:false},{checked_utc:stamp(-31000)},
        {market_slug:'another'},{no_asks:[]},{no_asks:[{price:.55,contracts:2}]},
        {no_bid:.55},{no_ask:null},{tick:0},{checked_utc:stamp(40000)}]){
        book={...currentBook,...patch};
        await click(cc.issuance_id);
        assert.equal(SELECTED_SLUGS.size,0);
        assert.equal(dom('feedback').hidden,false);
    }
    book=currentBook;
    const add=click(cc.issuance_id);
    modelBoard.cancelPending();
    await add;
    assert.equal(SELECTED_SLUGS.size,0);
    const race=click(cc.issuance_id);
    show([ag,{...cc,current_status:'WITHDRAWN'},cx]);
    await race;
    assert.equal(SELECTED_SLUGS.size,0);
    for (const patch of [{flags:['LATE']},{quote_utc:stamp(1000)},{scheduled_start_utc:stamp(-1)},
        {market_slug:"slug');bad"},{probability:NaN},{market_slug:'abc:ML:YES'}]) {
      show([{...cc,...patch}]);
      assert.doesNotMatch(list(),/data-bet/);
    }
    show(plays,models,{generated_utc:stamp(-1000000)});
    assert.doesNotMatch(list(),/data-bet/);
    show(plays,models,{reconciliation_audit:{plays_payload_truncated:true}});
    assert.match(list(),/data-bet/);
    assert.match(dom('notice').textContent,/Partial history/);
    window.__STATIC_OVERVIEW__={};
    show();
    assert.doesNotMatch(list(),/data-bet/);
    delete window.__STATIC_OVERVIEW__;
    show();
    modelBoard.error();
    assert.doesNotMatch(list(),/data-bet/);
    assert.ok(requests.every(r=>r==='/api/market/book?slug=nba-test-4pt5'));
})().catch(e=>{console.error(e);process.exitCode=1;});

"""
        subprocess.run(["node"], input=self.board_context() + book + guard + preview + assertions, text=True, check=True)

    @unittest.skipUnless(shutil.which("node"), "Node.js required for dashboard runtime checks")
    def test_eastern_game_day_and_sort(self):
        assertions = r"""
let now=Date.parse('2026-12-25T01:00:00Z'); // Still Dec 24 in New York
Date.now=()=>now;
const model={agent:'antigravity',sport:'NFL',model_version:'v6',
  status:'ACTIVE_PROSPECTIVE',qualification_tier:'PROSPECTIVE_EXPERIMENTAL'};
const play=(id,start,edge,status='OPEN')=>({...model,provider:model.agent,issuance_id:id,
  selection:id,scheduled_start_utc:start,market:'ML',market_slug:'slug-'+id,side:'YES',
  current_status:status,edge,issue_utc:'2026-12-21T20:00:00Z',settled_utc:stamp(-60),units_pnl:1});
const p1=play('evening','2026-12-25T03:00:00Z',.05);
const p2=play('late','2026-12-25T04:59:59Z',.17);
const p3=play('midnight','2026-12-25T05:00:00Z',.31);
const won=play('earlier','2026-12-24T05:00:00Z',.20,'WON');
const lost=play('day-before','2026-12-24T04:59:59Z',.19,'LOST');
const rows=[p1,p2,p3,won,lost];
const show=(plays=rows,roster=[model])=>modelBoard.show({generated_utc:stamp(-1),plays,prospective_challengers:roster});
const day=value=>dom('days').click({target:{dataset:{day:value}}});
const pick=value=>{dom('date').value=value;dom('date').change({target:dom('date')});};
const idsShown=()=>Array.from(list().matchAll(/data-play-id="([^"]+)"/g),m=>m[1]);
const expect=(...ids)=>assert.deepEqual(idsShown(),ids);
show();
expect('late','evening');
assert.equal(dom('date').value,'2026-12-24');
assert.equal(dom('future').value,'2026-12-24');
assert.deepEqual(dom('future').options.map(o=>o.value),['','2026-12-24','2026-12-25']);
day('all');
expect('late','evening','midnight');
assert.equal((list().match(/mp-day-heading/g)||[]).length,2);
assert.match(list(),/Dec 24, 2026 ET/);
change('sort','edge');
expect('midnight','late','evening');
day('today');
assert.equal(dom('date').value,'2026-12-24');
expect('late','evening');
assert.match(stats(),/Issued<\/span><strong>3</);
assert.match(stats(),/1–0–0–0/);
assert.match(dom('roster').innerHTML,/1–0–0–0/);
change('sort','start');
expect('evening','late');
view('graded');
expect('earlier');
view('all');
expect('earlier','evening','late');
view('upcoming');
day('tomorrow');
assert.equal(dom('date').value,'2026-12-25');
expect('midnight');
show();
expect('midnight');
pick('2026-12-23');
expect('day-before');
modelBoard.choose('antigravity');
expect('day-before');
pick('2026-12-27');
expect();
assert.match(list(),/Dec 27, 2026 ET/);
pick('');
assert.equal(dom('date-label').hidden,false);
assert.equal(idsShown().length,5);
view('upcoming');
day('today');
now=Date.parse('2026-12-25T05:00:00Z');
show();
assert.equal(dom('date').value,'2026-12-25');
expect();
pick('2026-12-24');
now+=86400000;
show();
assert.equal(dom('date').value,'2026-12-24');
expect('earlier','evening','late');
day('today');
show(Array.from({length:60},(_,i)=>play('p'+i, '2026-12-26T18:00:00Z',i/100)));
assert.equal(dom('count').textContent,'50 of 60 plays');
dom('more').onclick();
assert.equal(dom('count').textContent,'60 of 60 plays');
day('all');
assert.equal(dom('count').textContent,'50 of 60 plays');
"""
        subprocess.run(["node"], input=self.board_context() + assertions, text=True, check=True)

    @unittest.skipUnless(shutil.which("node"), "Node.js required for dashboard runtime checks")
    def test_upcoming_date_menu(self):
        self.assertNotIn('id="mp-window"', self.html)
        self.assertIn('Future dates (ET)', self.html)
        assertions = r"""
let now=Date.parse('2026-12-25T01:30:00Z');
Date.now=()=>now;
const m={agent:'claude',sport:'NHL',model_version:'players',status:'ACTIVE_PROSPECTIVE',
    qualification_tier:'PROSPECTIVE_EXPERIMENTAL'};
const p=(id,time,edge,patch={})=>({...m,provider:m.agent,issuance_id:id,market_slug:'game-'+id,
    scheduled_start_utc:time,selection:id,side:'YES',market:'ML',edge,current_status:'OPEN',
    issue_utc:'2026-12-16T01:00:00Z',...patch});
const games=[
    p('year','2027-01-01T05:00:00Z',.20),
    p('today','2026-12-25T04:59:59Z',.07),
    p('school','2026-12-27T05:00:00Z',.04,{sport:'NCAAB'}),
    p('low','2026-12-26T18:00:00Z',.02),
    p('high','2026-12-27T02:00:00Z',.14),
    p('off','2026-12-30T17:00:00Z',.27,{was_withdrawn:true}),
    p('late','2026-12-25T01:30:00Z',.19),
    p('settled','2026-12-20T16:00:00Z',.12,{current_status:'LOST'}),
    p('bad','invalid',.21),
    p('total','2026-12-29T17:00:00Z',.27,{market:'TOTAL',line:6.5})
];
const show=(plays=games)=>modelBoard.show({generated_utc:stamp(-1),plays,
    prospective_challengers:[m,{...m,sport:'NCAAB'}]});
const menu=dom('future');
const available=()=>menu.options.filter(o=>!o.disabled && o.value).map(o=>o.value);
const select=key=>{menu.value=key;menu.change({target:menu});};
const shown=()=>Array.from(list().matchAll(/data-play-id="([^"]+)"/g),a=>a[1]);
show();
assert.equal(dom('future-label').hidden,false);
assert.equal(dom('date-label').hidden,true);
assert.deepEqual(available(),['2026-12-24','2026-12-26','2026-12-27','2026-12-29','2027-01-01']);
assert.match(menu.options.at(-1).label,/Fri, Jan 1, 2027/);
assert.deepEqual(shown(),['today']);
select('2026-12-26');
assert.deepEqual(shown(),['high','low']);
show();
assert.equal(menu.value,'2026-12-26');
change('sport','NHL');
assert.ok(!available().includes('2026-12-27'));
change('market','TOTAL');
assert.deepEqual(available(),['2026-12-29']);
assert.equal(menu.value,'2026-12-26');
assert.deepEqual(shown(),[]);
select('2026-12-29');
assert.deepEqual(shown(),['total']);
change('market','');change('sport','');
select('');
assert.deepEqual(shown(),['today','high','low','school','total','year']);
view('graded');
assert.equal(dom('future-label').hidden,true);
assert.equal(dom('date-label').hidden,false);
assert.deepEqual(shown(),['settled']);
view('upcoming');
now=Date.parse('2026-12-25T05:00:00Z');
show();
assert.ok(!available().includes('2026-12-24'));
show([games[2]]);
assert.deepEqual(available(),['2026-12-27']);
show([]);
assert.deepEqual(available(),[]);
"""
        subprocess.run(["node"], input=self.board_context() + assertions, text=True, check=True)

    @unittest.skipUnless(shutil.which("node"), "Node.js required for dashboard runtime checks")
    def test_eastern_calendar_boundaries(self):
        assertions = r"""
for(const [at,today,last,nextDay,first] of [
  ['2026-03-09T03:30:00Z','2026-03-08','2026-03-09T03:59:59Z','2026-03-09','2026-03-09T04:00:00Z'],
  ['2026-11-01T04:30:00Z','2026-11-01','2026-11-02T04:59:59Z','2026-11-02','2026-11-02T05:00:00Z'],
  ['2027-01-01T02:00:00Z','2026-12-31','2027-01-01T04:59:59Z','2027-01-01','2027-01-01T05:00:00Z']
]){
  Date.now=()=>Date.parse(at);
  const model={agent:'claude',sport:'NHL',model_version:'new',status:'ACTIVE_PROSPECTIVE',
    qualification_tier:'PROSPECTIVE_EXPERIMENTAL'};
  const plays=[last,first].map((t,i)=>({...model,provider:'claude',issuance_id:'key'+i,
    scheduled_start_utc:t,current_status:'OPEN',selection:'pick'+i}));
  modelBoard.show({generated_utc:at,plays,prospective_challengers:[model]});
  dom('days').click({target:{dataset:{day:'today'}}});
  assert.equal(dom('date').value,today);
  assert.match(list(),/pick0/);
  assert.doesNotMatch(list(),/pick1/);
  dom('days').click({target:{dataset:{day:'tomorrow'}}});
  assert.equal(dom('date').value,nextDay);
  assert.match(list(),/pick1/);
  assert.doesNotMatch(list(),/pick0/);
}
"""
        subprocess.run(["node"], input=self.board_context() + assertions, text=True, check=True)
