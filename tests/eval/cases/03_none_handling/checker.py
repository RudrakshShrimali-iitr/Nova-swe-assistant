from greeter import greet
assert greet(None) == 'Hello, Guest!'
assert greet('') == 'Hello, Guest!'
assert greet('Ada') == 'Hello, Ada!'
