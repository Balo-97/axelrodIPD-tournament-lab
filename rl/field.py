"""The tournament field: all 48 strategies of the app, in its catalogue order.

The order matters. Tournament seeds are drawn per pairing in roster order, so
the same order is what lets a Python tournament and the app's "All" preset play
identical matches for the same seed.
"""

import axelrod as axl

from .mauk import SecondByMauk

# (app id, factory). Keep in step with CATALOGUE in js/strategies.js.
FIELD = [
    # Axelrod's second tournament, top 20 by reported rank
    ("tft", axl.TitForTat),
    ("champion", axl.SecondByChampion),
    ("borufsen", axl.SecondByBorufsen),
    ("cave", axl.SecondByCave),
    ("wmadams", axl.SecondByWmAdams),
    ("graaskampkatzen", axl.SecondByGraaskampKatzen),
    ("weiner", axl.SecondByWeiner),
    ("harrington", axl.SecondByHarrington),
    ("tidemanchieruzzi", axl.SecondByTidemanAndChieruzzi),
    ("kluepfel", axl.SecondByKluepfel),
    ("getzler", axl.SecondByGetzler),
    ("leyvraz", axl.SecondByLeyvraz),
    ("white", axl.SecondByWhite),
    ("eatherley", axl.SecondByEatherley),
    ("black", axl.SecondByBlack),
    ("richardhufford", axl.SecondByRichardHufford),
    ("yamachi", axl.SecondByYamachi),
    ("colbert", axl.SecondByColbert),
    ("mauk", SecondByMauk),
    ("mikkelson", axl.SecondByMikkelson),
    # More second-tournament entries
    ("rowsam", axl.SecondByRowsam),
    ("appold", axl.SecondByAppold),
    ("gobymajority", axl.GoByMajority),
    ("tranquilizer", axl.SecondByTranquilizer),
    ("grofman", axl.SecondByGrofman),
    ("reviseddowning", axl.RevisedDowning),
    ("gladstein", axl.SecondByGladstein),
    # Gradual
    ("gradual", axl.Gradual),
    ("originalgradual", axl.OriginalGradual),
    # Stewart & Plotkin 2012
    ("cooperator", axl.Cooperator),
    ("defector", axl.Defector),
    ("zdextort2", axl.ZDExtort2),
    ("hardgobymajority", axl.HardGoByMajority),
    ("joss", axl.FirstByJoss),
    ("hardtitfortat", axl.HardTitForTat),
    ("hardtitfor2tats", axl.HardTitFor2Tats),
    ("grudger", axl.Grudger),
    ("gtft", axl.GTFT),
    ("titfor2tats", axl.TitFor2Tats),
    ("wsls", axl.WinStayLoseShift),
    ("random", axl.Random),
    ("zdgtft2", axl.ZDGTFT2),
    ("calculator", axl.Calculator),
    ("prober", axl.Prober),
    ("prober2", axl.Prober2),
    ("prober3", axl.Prober3),
    ("hardprober", axl.HardProber),
    ("naiveprober", axl.NaiveProber),
]

FIELD_IDS = [field_id for field_id, _ in FIELD]


def field_players():
    """Fresh instances of the 48 strategies."""
    return [factory() for _, factory in FIELD]
