"""Compare the actual in-page calculator to the Python library and test the form contract."""
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
from zipfile import ZipFile

import numpy as np
import pytest

from bt_audit.concentration import concentration

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / 'lab' / 'index.html').read_text()
CALCULATOR = PAGE.split('<script id="math">')[1].split('</script>')[0]


def node(body, data=None):
    if shutil.which("node") is None:
        pytest.skip("Node.js 20+ is needed for browser math parity checks.")
    result = subprocess.run(['node', '-e', CALCULATOR + '\n' + body],
                            input=json.dumps(data), text=True, capture_output=True, check=True)
    return json.loads(result.stdout)


def test_math_matches_both_window_types():
    rng = np.random.default_rng(7103)
    study = node("console.log(JSON.stringify(example()))")
    cases = [study["a"], study["b"], [0.0] * 20, [.001, -.001] * 30]
    cases += [rng.normal(0., .02, n).tolist() for n in (3, 8, 21, 60, 240, 4000, 10000)]
    trials = [[r, w, side] for r in cases for w in sorted({1, 2, min(5, len(r)-1),len(r)-1})
              for side in [True,False]]
    rows = node("""
    const trials=JSON.parse(require('fs').readFileSync(0,'utf8'));
    console.log(JSON.stringify(trials.map(([r,w,side])=>{
      const s=stress(r,w,side);return [s.first+1,s.last,s.beforeBP,s.afterBP]
    })));
    """, trials)
    for (r, w, side), (first, last, before, after) in zip(trials, rows, strict=True):
        engine = concentration(np.array(r),252,w,active=True)
        stress = engine["strongest_neutralized" if side else "weakest_neutralized"]
        assert (first,last) == (stress["start_period"],stress["end_period"])
        assert before == pytest.approx(10000*engine["original"]["mean_per_period"],abs=1e-9)
        assert after == pytest.approx(10000*stress["mean_per_period"],abs=1e-9)


def test_upload_validation_and_chart_scripts():
    valid = 'date,a,b\n2025-02-01,.02,1e-3\n2025-02-02,0,-0.1\n2025-02-03,0,+0.02'
    mutations = [valid.replace(a,b) for a,b in [
        ('date','timestamp'),('02-03','02-02'),('02-03','02-30'),('02-03','01-31'),
        ('.02',''),('.02','NaN'), ('.02','<b>'), ('.02','=SUM()'), ('.02','1001'),
        ('.02','2%'), ('.02','1,3'), ('.02','1e320')]]
    actual = node("""
    const files=JSON.parse(require('fs').readFileSync(0,'utf8'));
    console.log(JSON.stringify(files.map(t=>{try{return parseCSV(t).dates.length}catch{return false}})))
    """, [valid]+mutations)
    assert actual == [3]+[False]*len(mutations)
    for script in re.findall(r'<script[^>]*>(.*?)</script>', PAGE, re.S):
        subprocess.run(['node','--check'],input=script,text=True,check=True)
    assert PAGE.count('fetch(') == 1
    assert "fetch('/pack'" in PAGE
    assert 'name="csrf-token"' in PAGE
    assert 'id="consent" checked' not in PAGE


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX demo")
def test_real_page_and_pack(tmp_path):
    sys.path.insert(0,str(ROOT))
    try:
        from lab.server import Server, stats
        from lab.practice import build_pack
    finally:
        sys.path.pop(0)
    db=tmp_path.resolve()/'private'/'demo.sqlite'
    with Server(db,port=0) as http:
        th=threading.Thread(target=http.serve_forever,kwargs={"poll_interval":.02})
        th.start()
        try:
            conn=HTTPConnection(*http.server_address,timeout=3)
            conn.request('GET','/')
            page=conn.getresponse().read().decode()
            assert '{{SIGNUP_MODE}}' not in page and "mode='demo'" in page
            token=re.search('name="csrf-token" content="([^"]+)"',page)[1]
            body=json.dumps(dict(email='analyst@example.com',practice_updates=False,version='v1'))
            conn.request('POST','/pack',body,{'Content-Type':'application/json','Origin':http.origin,
                                              'X-CSRF-Token':token})
            response=conn.getresponse()
            payload=response.read()
            conn.close()
            assert response.status==200 and payload==build_pack()
            assert len(ZipFile(BytesIO(payload)).namelist())==7
            assert stats(db)=={'unique_emails':1,'practice_updates':0}
        finally:
            http.shutdown()
            th.join()
