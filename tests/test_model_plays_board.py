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

    @unittest.skipUnless(shutil.which("node"), "Node.js required for dashboard runtime checks")
    def test_current_issued_only_and_aligned_records(self):
        # Run the actual renderer against a small DOM double, with no external dependencies.
        script = self.js[self.js.index("function _ptEsc"):self.js.index("let playRequest")]
        self.assertNotIn("fetch(", script)
        ids = re.findall(r'id="(mp-[a-z-]+)"', self.html)
        setup = r"""
const assert = require('node:assert/strict');
const ids = IDS;
const nodes = new Map(ids.map(id => [id, {
    id, value:'', hidden:false, querySelectorAll(){return [];},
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
dom('window').value='0';
""".replace("IDS", repr(ids))
        assertions = r"""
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
        subprocess.run(["node"], input=setup + script + assertions, text=True, check=True)
