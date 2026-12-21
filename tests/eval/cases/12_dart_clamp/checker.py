from pathlib import Path
txt = Path('helper.dart').read_text(encoding='utf-8')
assert '< 0' in txt and '0' in txt
