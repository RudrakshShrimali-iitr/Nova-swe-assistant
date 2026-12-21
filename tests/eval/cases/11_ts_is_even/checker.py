from pathlib import Path
txt = Path('num.ts').read_text(encoding='utf-8')
assert 'isEven' in txt and '% 2' in txt
