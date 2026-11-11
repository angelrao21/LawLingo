"""Dateutil easter compatibility module."""
from datetime import datetime

EASTER_WESTERN = 1
EASTER_ORTHODOX = 2
EASTER_JULIAN = 3

def easter(year, method=EASTER_WESTERN):
    return datetime(year, 4, 1).date()

