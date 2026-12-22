from pathlib import Path
txt = Path('math.ts').read_text(encoding='utf-8')
assert 'min' in txt and 'max' in txt and ('Math.min' in txt or 'value > max' in txt or 'value < min' in txt)
