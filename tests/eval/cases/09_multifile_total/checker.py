from models import Item
from service import total
assert round(total([Item(100, tax_rate=0.1)]), 2) == 110.0
