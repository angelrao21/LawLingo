"""Dateutil relativedelta compatibility module."""

class relativedelta:
    def __init__(self, *args, **kwargs):
        pass

class _Weekday:
    def __init__(self, n):
        self.weekday = n

MO = _Weekday(0)
TU = _Weekday(1)
WE = _Weekday(2)
TH = _Weekday(3)
FR = _Weekday(4)
SA = _Weekday(5)
SU = _Weekday(6)

weekday = _Weekday

