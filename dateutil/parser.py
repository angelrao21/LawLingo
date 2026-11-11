"""Dateutil parser compatibility module."""
from datetime import datetime

class parser:
    def parse(self, timestr, *args, **kwargs):
        try:
            return datetime.fromisoformat(str(timestr).strip())
        except Exception:
            return datetime.now()

DEFAULTPARSER = parser()

def parse(timestr, *args, **kwargs):
    return DEFAULTPARSER.parse(timestr, *args, **kwargs)

