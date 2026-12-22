from pathlib import Path
txt = Path('arrayUtils.js').read_text(encoding='utf-8')
assert 'uniqueSorted' in txt and 'Set' in txt and 'sort' in txt
