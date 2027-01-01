import time
from datetime import datetime

for text, format_string, weekday in [
    ('2024-12-31 Mon', '%Y-%m-%d %a', 0),
    ('2024-12-31 Sunday', '%Y-%m-%d %A', 6),
    ('2024-12-31 0', '%Y-%m-%d %w', 6),
    ('2024-12-31 1', '%Y-%m-%d %u', 0),
    ('2024-12-31', '%Y-%m-%d', 1),
]:
    parsed = time.strptime(text, format_string)
    assert parsed[:3] == (2024, 12, 31)
    assert parsed.tm_yday == 366
    assert parsed.tm_wday == weekday

assert datetime.strptime('2024-12-31 Mon', '%Y-%m-%d %a').weekday() == 1

# %j and %W/%U preserve the computed Julian day in tm_yday even across year boundaries.
for text, format_string, ymd, wday, yday in [
    ('2019 366', '%Y %j', (2020, 1, 1), 2, 366),
    ('2021 366', '%Y %j', (2022, 1, 1), 5, 366),
    ('366', '%j', (1901, 1, 1), 1, 366),
    ('2020 00 1', '%Y %W %w', (2019, 12, 30), 0, 364),
    ('2019 52 0', '%Y %W %w', (2020, 1, 5), 6, 370),
    ('2020 53 1', '%Y %W %w', (2021, 1, 4), 0, 370),
    ('2020 00 0', '%Y %U %w', (2019, 12, 29), 6, 363),
    ('2024 53 0', '%Y %U %w', (2025, 1, 5), 6, 371),
]:
    parsed = time.strptime(text, format_string)
    assert parsed[:3] == ymd
    assert parsed.tm_wday == wday
    assert parsed.tm_yday == yday
