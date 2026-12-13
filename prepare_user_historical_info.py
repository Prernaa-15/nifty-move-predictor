#!/usr/bin/env python3
"""Build user_historical_info.csv: calendar features for every (date, stock) pair.

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --out user_historical_info.csv

Output columns
--------------
date, name          trading day (YYYYMMDD) and NSE symbol
weekday             0 = Monday ... 4 = Friday
is_monday           1 if the day is a Monday (first session after a weekend), else 0
days_to_expiry      calendar days until the monthly NSE F&O expiry (last Tuesday of the month)
is_expiry_week      1 if the monthly expiry falls within the next 6 calendar days (incl. today)
is_expiry_day       1 if the day itself is the monthly expiry Tuesday

No look-ahead
-------------
Every column is a pure function of the calendar date and the published exchange expiry
schedule, so each row dated D is fully known long before 09:15 on D. No price, volume or
volatility value is used in this file.

Note: the expiry rule used is "last Tuesday of the month" (NSE equity-derivative monthly expiry
since September 2025). Holiday-shifted expiries are not adjusted; the effect on the feature is
at most one day for a handful of months.

Why only calendar data? The sandbox in which this solution was built has no access to external
market-data APIs, so all market-based features are computed inside predict.py from the official
open-time info files (see features.py and NOTES.md).
"""
import argparse
import calendar
import csv
import datetime


def last_tuesday(year, month):
    """Date of the last Tuesday of the given month."""
    last_day = calendar.monthrange(year, month)[1]
    d = datetime.date(year, month, last_day)
    while d.weekday() != 1:            # 1 = Tuesday
        d -= datetime.timedelta(days=1)
    return d


def next_expiry(day):
    """The first monthly expiry on or after ``day``."""
    e = last_tuesday(day.year, day.month)
    if e >= day:
        return e
    y, m = (day.year + 1, 1) if day.month == 12 else (day.year, day.month + 1)
    return last_tuesday(y, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    a = ap.parse_args()
    dates = open(a.dates).read().split()
    names = open(a.names).read().split()

    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'name', 'weekday', 'is_monday', 'days_to_expiry',
                    'is_expiry_week', 'is_expiry_day'])
        for ds in dates:
            day = datetime.datetime.strptime(ds, '%Y%m%d').date()
            exp = next_expiry(day)
            dte = (exp - day).days
            row = [day.weekday(), int(day.weekday() == 0), dte, int(dte <= 6), int(dte == 0)]
            for n in names:
                w.writerow([ds, n] + row)
    print('wrote %s: %d dates x %d names' % (a.out, len(dates), len(names)))


if __name__ == '__main__':
    main()
