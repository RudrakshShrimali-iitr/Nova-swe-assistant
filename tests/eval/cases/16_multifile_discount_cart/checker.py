from checkout import checkout_total
assert round(checkout_total([50, 50]), 2) == 100.0
assert round(checkout_total([50, 50], 'SAVE10'), 2) == 90.0
assert round(checkout_total([50, 50], 'SAVE20'), 2) == 80.0
assert round(checkout_total([50, 50], 'NOPE'), 2) == 100.0
