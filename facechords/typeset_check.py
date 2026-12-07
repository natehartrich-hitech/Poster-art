"""Prove every font came from fonts/ with an OFL licence beside it."""
from __future__ import annotations

import os

from cardiac import typeset as ts

LICENCES = {"InstrumentSans": "OFL-instrumentsans.txt", "InstrumentSerif": "OFL-instrumentserif.txt"}


def font_report():
    used = sorted(set(ts.LOADED_FONTS))
    ok = True
    rows = []
    for f in used:
        base = os.path.basename(f)
        lic = next((v for k, v in LICENCES.items() if base.startswith(k)), None)
        has = lic is not None and os.path.exists(os.path.join(ts.FONT_DIR, lic))
        ok &= has and os.path.dirname(f) == ts.FONT_DIR
        rows.append(dict(font=base, licence=lic, present=has))
    return dict(fonts=rows, pass_=bool(ok and rows))
