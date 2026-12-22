from profile import get_city
assert get_city({'address': {'city': 'Delhi'}}) == 'Delhi'
assert get_city({'address': {}}) == 'Unknown'
assert get_city({}) == 'Unknown'
assert get_city(None) == 'Unknown'
