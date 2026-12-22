from validators import is_valid_email
assert is_valid_email('ada@example.com') is True
assert is_valid_email('a@b') is False
assert is_valid_email('no-at.com') is False
assert is_valid_email('@example.com') is False
