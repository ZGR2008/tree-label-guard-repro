"""Decode the three locked source matrices after the independent release."""

import csv
from hashlib import sha256
from io import StringIO
import math
from struct import pack


ROBOT_CLASSES = {
    "move-forward": "0",
    "sharp-right-turn": "1",
    "slight-left-turn": "2",
    "slight-right-turn": "3",
}
ACCENT_CLASSES = {name: str(i) for i, name in enumerate(("ES", "FR", "GE", "IT", "UK", "US"))}
MEMBERS = {
    "Robot": "sensor_readings_24.data",
    "WiFi": "wifi_localization.txt",
    "Accent": "accent-mfcc-data-1.csv",
}


def name_of(column):
    return column.removeprefix("\ufeff").strip().strip('"').strip().casefold()


def clean_field(value):
    return value.strip().strip('"').strip()


def parse_member(data, task, predictors):
    source = data.decode("utf-8-sig")
    if task == "WiFi":
        rows = [line.split() for line in source.splitlines() if line.strip()]
    else:
        rows = [row for row in csv.reader(StringIO(source, newline=""))
                if any(cell.strip() for cell in row)]

    if task == "Accent":
        header = [name_of(field) for field in rows.pop(0)]
        positions = [header.index(f"x{i}") for i in range(1, predictors + 1)]
        target = header.index("language")
        width = len(header)
    else:
        positions = range(predictors)
        target = predictors
        width = predictors + 1

    decoded = []
    for row_id, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"Unexpected source field count on {task}/{row_id}")
        values = [float(clean_field(row[pos])) for pos in positions]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Nonfinite source predictor on {task}/{row_id}")
        key = sha256(pack(f">{predictors}d", *(value if value != 0 else 0.0 for value in values))).hexdigest()
        response = clean_field(row[target])
        if task == "Robot":
            label = ROBOT_CLASSES[response.casefold()]
        elif task == "Accent":
            label = ACCENT_CLASSES[response.upper()]
        elif task == "WiFi":
            label = str(int(response))
        else:
            raise ValueError(f"Unrecognised locked task {task}")
        decoded.append((row_id, label, key))
    return decoded
