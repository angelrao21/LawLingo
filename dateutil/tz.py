"""Dateutil tz compatibility module."""
from datetime import timezone, tzinfo
import zoneinfo

class _MockTZ(tzinfo):
    def utcoffset(self, dt): return None
    def dst(self, dt): return None
    def tzname(self, dt): return 'UTC'

def gettz(name=None):
    if name is None:
        return timezone.utc
    try:
        return zoneinfo.ZoneInfo(name)
    except Exception:
        return timezone.utc

def tzlocal():
    return timezone.utc

def tzutc():
    return timezone.utc

tzfile = _MockTZ
tzrange = _MockTZ
tzstr = _MockTZ
tzoffset = _MockTZ

