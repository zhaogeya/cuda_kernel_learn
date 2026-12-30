"""Regenerate the offline Warp dashboard from the captured CSV, using Python 3."""
from pathlib import Path
import csv
base=Path(__file__).resolve().parent.parent
text=(base/'clock_warps.csv').read_text()
rows=list(csv.DictReader(text.splitlines()))
assert len(rows)==8880 and len(set((r['run'],r['k'],r['cta'],r['warp']) for r in rows))==8880
assert all(v.isdecimal() for row in rows for v in row.values())
template=(base/'src/pipeline.template.html').read_text()
assert template.count('__CSV__')==1
(base/'pipeline.html').write_text(template.replace('__CSV__',text.strip()))
