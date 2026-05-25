"""Asset definitions and Yahoo Finance symbols."""

MACRO_ASSETS = ["xu100", "usdtry", "eurtry", "gold"]

STOCK_SYMBOLS: dict[str, str] = {
    "thyao": "THYAO.IS",
    "garan": "GARAN.IS",
    "akbnk": "AKBNK.IS",
    "eregl": "EREGL.IS",
    "sise":  "SISE.IS",
    "kchol": "KCHOL.IS",
    "tuprs": "TUPRS.IS",
    "sahol": "SAHOL.IS",
    "bimas": "BIMAS.IS",
    "asels": "ASELS.IS",
}

STOCK_ASSETS = list(STOCK_SYMBOLS.keys())
ASSETS       = MACRO_ASSETS + STOCK_ASSETS

ASSET_LABELS: dict[str, str] = {
    "xu100":  "BIST-100", "usdtry": "USD/TRY",
    "eurtry": "EUR/TRY",  "gold":   "Gold",
    "thyao":  "THYAO",    "garan":  "GARAN",
    "akbnk":  "AKBNK",    "eregl":  "EREGL",
    "sise":   "SISE",     "kchol":  "KCHOL",
    "tuprs":  "TUPRS",    "sahol":  "SAHOL",
    "bimas":  "BIMAS",    "asels":  "ASELS",
}

ASSETS_WITH_VOLUME = ["xu100"] + STOCK_ASSETS

BIST_SYMBOL   = "XU100.IS"
USDTRY_SYMBOL = "USDTRY=X"
EURTRY_SYMBOL = "EURTRY=X"
GOLD_SYMBOL   = "GC=F"
