"""Original vector drawing programs used only to create supervised training data.

The trained model predicts primitive types, geometry and color roles at inference;
the renderer does not consult these templates when producing a model output.
"""

from __future__ import annotations

SUBJECTS = ("杯子", "書本", "盆栽", "電腦", "手機", "燈泡", "鉛筆", "相機", "雨傘", "禮物",
            "時鐘", "信封", "音符", "愛心", "地球", "雲朵", "火箭", "背包", "齒輪", "放大鏡")
TYPES = ("pad", "rect", "roundrect", "ellipse", "line", "triangle", "quad")
ROLES = ("none", "primary", "light", "dark", "white", "accent", "green")
MAX_SHAPES = 24


def make_template(subject: str) -> list[dict]:
    """Draw a compact original object program in a normalized square."""
    shapes: list[dict] = []

    def add(kind: str, points: tuple[float, ...], fill: str = "primary", stroke: str = "dark", width: float = 0.018) -> None:
        shapes.append({"type": kind, "points": points, "fill": fill, "stroke": stroke, "width": width})

    def rect(x1, y1, x2, y2, fill="primary", stroke="dark", width=0.018):
        add("rect", (x1, y1, x2, y2), fill, stroke, width)

    def rnd(x1, y1, x2, y2, fill="primary", stroke="dark", width=0.018):
        add("roundrect", (x1, y1, x2, y2), fill, stroke, width)

    def oval(x1, y1, x2, y2, fill="primary", stroke="dark", width=0.018):
        add("ellipse", (x1, y1, x2, y2), fill, stroke, width)

    def line(x1, y1, x2, y2, stroke="dark", width=0.018):
        add("line", (x1, y1, x2, y2), "none", stroke, width)

    def tri(x1, y1, x2, y2, x3, y3, fill="primary", stroke="dark", width=0.018):
        add("triangle", (x1, y1, x2, y2, x3, y3), fill, stroke, width)

    def quad(x1, y1, x2, y2, x3, y3, x4, y4, fill="primary", stroke="dark", width=0.018):
        add("quad", (x1, y1, x2, y2, x3, y3, x4, y4), fill, stroke, width)

    if subject == "杯子":
        oval(.65,.38,.84,.65,"none","dark",.035)
        rnd(.20,.30,.69,.76,"primary")
        oval(.20,.25,.69,.38,"light")
        line(.34,.17,.36,.10,"dark",.025); line(.49,.17,.51,.10,"dark",.025)
    elif subject == "書本":
        rnd(.22,.16,.75,.84,"light")
        quad(.20,.17,.68,.12,.68,.75,.20,.81,"primary")
        line(.29,.18,.29,.77,"dark",.025)
        line(.39,.32,.64,.30,"white",.024); line(.39,.40,.60,.38,"white",.024)
    elif subject == "盆栽":
        line(.50,.60,.50,.27,"dark",.025)
        line(.49,.43,.34,.32,"dark",.020); line(.51,.42,.67,.29,"dark",.020)
        oval(.22,.24,.43,.39,"green"); oval(.56,.21,.77,.37,"green"); oval(.43,.10,.58,.30,"green")
        quad(.27,.61,.73,.61,.68,.83,.32,.83,"primary")
        rnd(.23,.56,.77,.65,"light")
    elif subject == "電腦":
        rnd(.18,.19,.82,.65,"dark"); rect(.22,.23,.78,.60,"light","none")
        quad(.17,.65,.83,.65,.91,.78,.09,.78,"primary")
        line(.38,.71,.62,.71,"dark",.020)
    elif subject == "手機":
        rnd(.30,.09,.70,.91,"dark"); rnd(.34,.16,.66,.82,"light","none")
        oval(.46,.84,.54,.90,"white","none"); line(.44,.13,.56,.13,"white",.016)
    elif subject == "燈泡":
        oval(.28,.12,.72,.58,"primary"); quad(.39,.51,.61,.51,.60,.68,.40,.68,"light")
        rnd(.40,.66,.60,.79,"dark"); line(.45,.84,.55,.84,"dark",.024)
        line(.50,.05,.50,.01,"dark",.020); line(.21,.16,.15,.11,"dark",.020); line(.79,.16,.85,.11,"dark",.020)
    elif subject == "鉛筆":
        quad(.22,.66,.62,.20,.77,.33,.36,.78,"primary")
        tri(.22,.66,.36,.78,.16,.85,"accent")
        tri(.16,.85,.19,.77,.24,.82,"dark","none")
        quad(.62,.20,.68,.14,.83,.27,.77,.33,"light")
        line(.29,.68,.68,.25,"white",.018)
    elif subject == "相機":
        rnd(.14,.30,.86,.76,"primary")
        quad(.25,.30,.33,.20,.53,.20,.61,.30,"primary")
        oval(.34,.37,.67,.70,"dark"); oval(.40,.43,.61,.64,"light")
        oval(.70,.36,.78,.44,"accent"); rnd(.20,.25,.30,.30,"dark")
    elif subject == "雨傘":
        tri(.10,.46,.50,.14,.90,.46,"primary")
        tri(.10,.46,.33,.26,.32,.46,"light","none")
        tri(.68,.46,.67,.26,.90,.46,"light","none")
        line(.50,.43,.50,.77,"dark",.026); line(.50,.77,.43,.84,"dark",.026); line(.43,.84,.37,.79,"dark",.026)
    elif subject == "禮物":
        rnd(.19,.40,.81,.83,"primary"); rect(.14,.32,.86,.44,"light")
        rect(.44,.32,.56,.83,"accent","none"); line(.44,.44,.44,.82,"dark",.014); line(.56,.44,.56,.82,"dark",.014)
        oval(.25,.17,.49,.33,"light"); oval(.51,.17,.75,.33,"light"); oval(.44,.26,.56,.38,"accent")
    elif subject == "時鐘":
        oval(.14,.14,.86,.86,"light"); oval(.21,.21,.79,.79,"white","none")
        line(.50,.29,.50,.50,"dark",.027); line(.50,.50,.64,.60,"dark",.027)
        oval(.46,.46,.54,.54,"primary","none")
        line(.50,.22,.50,.26,"dark",.015); line(.50,.74,.50,.78,"dark",.015)
        line(.22,.50,.26,.50,"dark",.015); line(.74,.50,.78,.50,"dark",.015)
    elif subject == "信封":
        rnd(.13,.25,.87,.75,"light")
        line(.16,.29,.50,.53,"dark",.020); line(.84,.29,.50,.53,"dark",.020)
        line(.16,.72,.39,.52,"dark",.016); line(.84,.72,.61,.52,"dark",.016)
    elif subject == "音符":
        line(.41,.20,.41,.67,"dark",.028); line(.72,.15,.72,.59,"dark",.028)
        quad(.41,.20,.72,.15,.72,.28,.41,.33,"primary")
        oval(.19,.62,.43,.76,"primary"); oval(.50,.54,.74,.68,"primary")
    elif subject == "愛心":
        oval(.18,.19,.52,.56,"primary","none"); oval(.48,.19,.82,.56,"primary","none")
        tri(.18,.39,.82,.39,.50,.83,"primary","none")
        line(.31,.30,.39,.27,"white",.026)
    elif subject == "地球":
        oval(.14,.14,.86,.86,"light"); oval(.31,.14,.69,.86,"none","dark",.018)
        line(.15,.50,.85,.50,"dark",.018); line(.21,.32,.79,.32,"dark",.014); line(.21,.68,.79,.68,"dark",.014)
        tri(.25,.24,.42,.27,.34,.42,"green","none"); tri(.58,.54,.74,.58,.64,.72,"green","none")
    elif subject == "雲朵":
        oval(.19,.35,.47,.68,"primary","none"); oval(.31,.20,.66,.67,"primary","none")
        oval(.55,.30,.82,.68,"primary","none"); rnd(.20,.46,.81,.71,"primary","none")
        line(.29,.59,.71,.59,"white",.020)
    elif subject == "火箭":
        tri(.31,.63,.23,.79,.39,.72,"primary"); tri(.69,.63,.77,.79,.61,.72,"primary")
        oval(.32,.20,.68,.78,"light"); tri(.32,.32,.50,.09,.68,.32,"primary")
        oval(.43,.37,.57,.51,"primary"); tri(.41,.78,.50,.92,.59,.78,"accent")
    elif subject == "背包":
        oval(.35,.11,.65,.31,"none","dark",.025)
        rnd(.22,.22,.78,.85,"primary"); rnd(.31,.55,.69,.78,"light")
        line(.31,.48,.69,.48,"dark",.020); oval(.46,.42,.54,.49,"accent")
    elif subject == "齒輪":
        rect(.39,.11,.61,.89,"primary"); rect(.11,.39,.89,.61,"primary")
        quad(.20,.25,.28,.17,.80,.72,.72,.80,"primary")
        quad(.72,.17,.80,.25,.28,.80,.20,.72,"primary")
        oval(.22,.22,.78,.78,"primary"); oval(.39,.39,.61,.61,"light")
    elif subject == "放大鏡":
        line(.62,.62,.82,.82,"dark",.080)
        oval(.16,.16,.69,.69,"light","dark",.035)
        line(.28,.32,.33,.26,"white",.025)
    else:
        raise ValueError(f"Unsupported subject: {subject}")
    if not shapes or len(shapes) > MAX_SHAPES:
        raise ValueError("Invalid primitive count")
    return shapes
