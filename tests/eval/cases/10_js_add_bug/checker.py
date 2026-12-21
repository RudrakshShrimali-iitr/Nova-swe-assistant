from pathlib import Path
txt = Path('math.js').read_text(encoding='utf-8')
assert 'a + b' in txt
