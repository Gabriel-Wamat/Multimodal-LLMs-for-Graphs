"""Rebuild the workbook with XlsxWriter 3.2+ and cached values for file previews."""

import csv
from datetime import datetime
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name
from experiment_tables import OUT, T, tables


def build():
    data = tables()
    with xlsxwriter.Workbook(OUT / "resultados.xlsx", {"strings_to_urls": False}) as book:
        book.set_properties(
            {
                "title": "Leitura de gráficos | Experimentos",
                "author": "Multimodal LLMs for Graphs",
                "created": datetime(2026, 12, 14),
            }
        )

        def fmt(bg, fg, size=11, bold=False, num=None):
            props = dict(
                font_name="Arial",
                font_size=size,
                font_color=fg,
                bg_color=bg,
                bold=bold,
                valign="vcenter",
            )
            if num:
                props["num_format"] = num
            return book.add_format(props)

        title = fmt("#142B45", "#FFFFFF", 16, True)
        note = fmt("#EFF4F8", "#294860", 10)
        header = fmt("#10665F", "#FFFFFF", 10, True)
        white = "#FFFFFF"
        ink = "#1F3852"
        pct = "0.00%"
        dec = "#,##0.00"
        formats = {}

        def style(i, num=None, loud=False):
            key = (i % 2, num, loud)
            if key not in formats:
                formats[key] = fmt(
                    "#DAF2EB" if loud else ("#EFF4F8" if i % 2 else white),
                    "#075B50" if loud else ink,
                    10,
                    loud,
                    num,
                )
            return formats[key]

        cover = book.add_worksheet("Resumo")
        cover.hide_gridlines(2)
        cover.set_column(0, 5, 19)
        cover.merge_range("A1:F1", "  Leitura de gráficos   /   Resultados experimentais", title)
        cover.set_row(0, 40)
        cover.merge_range(
            "A2:F2",
            "  Apuana   •   14 dez 2026     |     Piloto exploratório e avaliação V2.1 em conjuntos distintos",
            note,
        )
        cover.set_row(1, 24)
        for i, (name, desc) in enumerate(
            [
                (
                    "Treino",
                    "Comparação de protocolos no piloto de 3.173 perguntas. Δ = duas etapas menos só projetores.",
                ),
                (
                    "Épocas",
                    "Perda, acurácia de desenvolvimento e custo. Época 0 registra a avaliação após o alinhamento.",
                ),
                (
                    "Inferência",
                    "37 modelos previstos. A/B exige dois acertos na pergunta designada de cada par.",
                ),
                (
                    "Grupos",
                    "Acertos por tipo, nível e formato, na ordem LLaVA e Qwen. U = único, D = duplicado, F = fusão.",
                ),
            ]
        ):
            r = i + 11
            cover.write_url(r, 0, f"internal:'{name}'!A1", string=name)
            cover.merge_range(r, 1, r, 5, desc, note)
            cover.set_row(r, 29)
        for r, s in [
            (
                3,
                "  01    Treino   /   277 gráficos de treino, 83 de desenvolvimento e 360 de avaliação",
            ),
            (
                7,
                "  02    Inferência   /   5.000 gráficos, 58.607 perguntas por modelo e 2.500 pares",
            ),
        ]:
            cover.merge_range(r, 0, r, 5, s, header)
            cover.set_row(r, 25)
        tr, inf = data[0][2], data[2][2]
        valid = [r for r in inf if r[4] is not None]
        for r, c, h, f, v, n in [
            (4, 0, "Melhor só projetores", "=MAX(Treino!E5:E10)", max(x[4] or 0 for x in tr), pct),
            (4, 2, "Melhor em duas etapas", "=MAX(Treino!G5:G10)", max(x[6] for x in tr), pct),
            (
                4,
                4,
                "Horas ativas em duas etapas",
                "=SUM(Treino!K5:K10)",
                sum(x[10] for x in tr),
                dec,
            ),
            (8, 0, "Modelos validados", "=COUNT('Inferência'!E5:E41)", len(valid), "0"),
            (
                8,
                2,
                "Respostas validadas",
                "=SUM('Inferência'!D5:D41)",
                sum(x[3] for x in valid),
                "#,##0",
            ),
            (
                8,
                4,
                "Maior acurácia V2.1",
                "=MAX('Inferência'!E5:E41)",
                max(x[4] for x in valid),
                pct,
            ),
        ]:
            cover.merge_range(r, c, r, c + 1, h, note)
            value = fmt("#DAF2EB", "#075B50", 17, True, n)
            cover.merge_range(r + 1, c, r + 1, c + 1, "", value)
            cover.write_formula(r + 1, c, f, value, v)
            cover.set_row(r, 22)
            cover.set_row(r + 1, 32)
        cover.merge_range(
            "A17:F17",
            "  Células vazias indicam ausência de resultado confirmado ou métrica não aplicável.",
            note,
        )
        cover.merge_range(
            "A18:F18",
            "  Fontes em results/published/   |   summary.json, training/history, training/resumo.json e inference/validated_runs",
            note,
        )
        cover.set_landscape()
        cover.merge_range("A19:F19","  V2.1 usa a tolerância de cada item sem teto de 5%. Essa escolha pode afetar 16.579 perguntas.",note)
        cover.set_row(18,24)
        cover.fit_to_pages(1, 1)
        with (T / "acertos_por_grupo.csv").open(encoding="utf-8-sig") as stream:
            groups = [r[:2] + list(map(int, r[2:])) for r in list(csv.reader(stream))[1:]]
        data.append(
            (
                T / "acertos_por_grupo.csv",
                "Corte|Grupo|Perguntas|LLaVA U|LLaVA D|LLaVA F|Qwen U|Qwen D|Qwen F",
                groups,
            )
        )
        settings = [
            (
                "Treino",
                "Piloto   /   Ajuste dos projetores e treino em duas etapas",
                "Resultados no teste. Época, desenvolvimento, custo e parâmetros referem-se ao treino em duas etapas.",
                [21, 21, 15, 17, 18, 15, 17, 14, 12, 17, 12, 13, 20, 20],
                {4: pct, 6: pct, 7: "+0.00;-0.00;0.00", 9: pct, 10: dec, 11: dec},
                {4: "D@/C@", 6: "F@/C@", 7: "(G@-E@)*100"},
            ),
            (
                "Épocas",
                "Treino   /   Histórico por configuração",
                "Atualizações cumulativas. As 632 perguntas de desenvolvimento orientam a seleção do checkpoint.",
                [21, 21, 12, 12, 16, 15, 18, 18, 16, 15],
                {4: "0.0000", 5: "0.0000", 6: pct, 8: dec, 9: dec},
                {},
            ),
            (
                "Inferência",
                "V2.1   /   Modelos pré-treinados",
                "IC de 95% da acurácia geral V2.1. A coluna Corretor V2 aplica a regra anterior às mesmas respostas.",
                [27, 21, 13, 15, 13, 16, 12, 13, 16, 15, 16, 17, 37, 44, 25, 56, 49],
                {4: pct, 7: pct, 8: pct, 9: pct, 10: pct, 11: dec},
                {4: "C@/D@", 7: "F@/G@"},
            ),
            (
                "Grupos",
                "Piloto   /   Acertos por grupo",
                "Contagens após duas etapas. U = CLIP único, D = CLIP duplicado, F = CLIP + DINOv3. Cada corte soma 3.173 perguntas.",
                [17, 32, 15, 14, 14, 14, 14, 14, 14],
                {},
                {},
            ),
        ]
        for (path, cols, rows), (name, heading, desc, widths, nums, formulas) in zip(
            data, settings
        ):
            ws = book.add_worksheet(name)
            ws.hide_gridlines(2)
            ws.freeze_panes(4, 2)
            ws.set_landscape()
            ws.fit_to_pages(1, 1)
            ws.set_paper(8)
            ws.repeat_rows(0, 3)
            ws.set_tab_color("#10665F" if name == "Inferência" else "#284B68")
            for j, w in enumerate(widths):
                ws.set_column(j, j, w)
            end = min(len(widths) - 1, 8)
            for i, (label, st) in enumerate(
                [
                    (heading, title),
                    (desc, note),
                    ("Fonte   /   " + str(path.relative_to(OUT)), note),
                ]
            ):
                ws.merge_range(i, 0, i, end, "  " + label, st)
                ws.set_row(i, 32 if i == 0 else 21)
            ws.write_row(3, 0, cols.split("|"), header)
            ws.set_row(3, 25)
            ws.autofilter(3, 0, len(rows) + 3, len(widths) - 1)
            for i, row in enumerate(rows, 4):
                ws.set_row(i, 20)
                for j, v in enumerate(row):
                    highlight = (
                        name == "Treino" and j == 4 and v == max(x[4] or 0 for x in tr)
                    ) or (name == "Inferência" and j in (4, 7) and v == max(x[j] for x in valid))
                    st = style(i, nums.get(j, "#,##0" if isinstance(v, int) else None), highlight)
                    if v is not None and j in formulas:
                        ws.write_formula(i, j, "=" + formulas[j].replace("@", str(i + 1)), st, v)
                    else:
                        ws.write(i, j, v, st)
            if name == "Inferência":
                for j in (4, 7):
                    col = xl_col_to_name(j)
                    ws.conditional_format(
                        f"{col}5:{col}41",
                        {
                            "type": "data_bar",
                            "bar_color": "#9AD3C8",
                            "min_type": "num",
                            "max_type": "num",
                            "min_value": 0,
                            "max_value": 1,
                        },
                    )
                ws.print_area(0, 0, len(rows) + 3, 11)


if __name__ == "__main__":
    build()
