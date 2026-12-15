# Catálogo das perguntas-modelo, usado pela planilha de planejamento e pelo gabarito.
# Correção: "±5%" = o número é aceito se ficar a até 5% do gabarito (padrão do ChartQA);
#           "exata" = a resposta tem de ser igual ao gabarito (contagens, anos, categorias, sim/não, listas).

TIPOS = {"BAR": "Barras", "LIN": "Linhas", "DIS": "Dispersão", "PIZ": "Pizza", "HIS": "Histograma", "BOX": "Boxplot"}

# tipo: [(nível, pergunta, formato da resposta, correção, como obter o gabarito a partir do CSV)]
PERGUNTAS = {
    "BAR": [
        ("N1", "Qual é o valor aproximado da barra {A}?", "número", "±5%", "valor de A"),
        ("N1", "Qual categoria tem a maior barra?", "categoria", "exata", "categoria de maior valor"),
        ("N1", "Quantas barras há no gráfico?", "número inteiro", "exata", "nº de categorias"),
        ("N2", "A barra {A} é maior que a barra {B}?", "sim/não", "exata", "valor(A) > valor(B)"),
        ("N2", "Ordene as categorias da maior para a menor.", "lista", "exata", "categorias em ordem decrescente"),
        ("N2", "Quantas barras ficam acima de {v}?", "número inteiro", "exata", "nº de valores > v"),
        ("N3", "Qual é a diferença entre {A} e {B}?", "número", "±5%", "valor(A) − valor(B)"),
        ("N3", "Qual é a média dos valores das barras?", "número", "±5%", "soma ÷ nº de barras"),
        ("N3", "Quanto {A} representa, em %, do total?", "número", "±5%", "100 × valor(A) ÷ soma"),
    ],
    "LIN": [
        ("N1", "Qual é o valor da {S} em {x}?", "número", "±5%", "valor da série no ano"),
        ("N1", "Em que ano a {S} atinge o valor máximo?", "ano", "exata", "ano do maior valor"),
        ("N1", "Em que ano a {S} atinge o valor mínimo?", "ano", "exata", "ano do menor valor"),
        ("N2", "A {S} sobe ou cai entre {x1} e {x2}?", "sobe/cai", "exata", "sinal de y(x2) − y(x1)"),
        ("N2", "Qual série tem o maior valor em {x}?", "categoria", "exata", "série de maior valor no ano"),
        ("N2", "Em que ano a {S1} passa a ficar {pos} da {S2} pela primeira vez?", "ano", "exata",
         "1º ano com a ordem das duas séries invertida"),
        ("N3", "Qual é a variação percentual da {S} entre {x1} e {x2}?", "número", "±5%",
         "100 × (y(x2) − y(x1)) ÷ y(x1)"),
        ("N3", "Qual é a média da {S}?", "número", "±5%", "soma ÷ nº de anos"),
        ("N3", "Qual é a diferença entre a {S1} e a {S2} em {x}?", "número", "±5%", "S1(x) − S2(x)"),
    ],
    "DIS": [
        ("N1", "Quantos pontos há no gráfico?", "número inteiro", "exata", "nº de pontos, incluindo os sobrepostos"),
        ("N1", "Qual é o maior valor de Y?", "número", "±5%", "máximo de Y"),
        ("N1", "Qual é o menor valor de Y?", "número", "±5%", "mínimo de Y"),
        ("N2", "Quando X aumenta, Y sobe, cai ou não muda?", "sobe/cai/não muda", "exata",
         "correlação r: sobe se r ≥ 0,3; cai se r ≤ −0,3; senão não muda"),
        ("N2", "Há algum ponto isolado dos demais?", "sim/não", "exata",
         "sim se um ponto fica ≥ 4× mais longe do vizinho que o típico"),
        ("N2", "Quantos pontos têm Y acima de {v}?", "número inteiro", "exata", "nº de Y > v"),
        ("N3", "A correlação entre X e Y está mais perto de −0,9, −0,5, 0, 0,5 ou 0,9?",
         "−0,9 / −0,5 / 0 / 0,5 / 0,9", "exata", "opção mais próxima de r"),
        ("N3", "Qual é a média de Y?", "número", "±5%", "soma de Y ÷ nº de pontos"),
        ("N3", "Qual é a inclinação aproximada da reta de tendência?", "número", "±5%",
         "coeficiente angular da regressão linear de Y em X"),
    ],
    "PIZ": [
        ("N1", "Qual é o percentual aproximado da fatia {A}?", "número", "±5%", "% de A"),
        ("N1", "Qual é a maior fatia?", "categoria", "exata", "categoria de maior %"),
        ("N1", "Quantas fatias há?", "número inteiro", "exata", "nº de categorias"),
        ("N2", "A fatia {A} é maior que a fatia {B}?", "sim/não", "exata", "%(A) > %(B)"),
        ("N2", "Ordene as fatias da maior para a menor.", "lista", "exata", "categorias em ordem decrescente"),
        ("N2", "A fatia {A} é maior que um quarto do total?", "sim/não", "exata", "%(A) > 25"),
        ("N3", "Quanto {A} e {B} somam, em %?", "número", "±5%", "%(A) + %(B)"),
        ("N3", "Quantas vezes {A} é maior que {B}?", "número", "±5%", "%(A) ÷ %(B)"),
        ("N3", "Se o total é {T}, qual é o valor de {A}?", "número", "±5%", "T × %(A) ÷ 100"),
    ],
    "HIS": [
        ("N1", "Qual é a frequência da faixa {f}?", "número", "±5%", "contagem da faixa"),
        ("N1", "Qual faixa tem a maior frequência?", "faixa", "exata", "faixa de maior contagem"),
        ("N1", "Quantas barras há no histograma?", "número inteiro", "exata", "nº de faixas com observações"),
        ("N2", "A distribuição é simétrica, assimétrica à direita ou assimétrica à esquerda?", "categoria", "exata",
         "forma gerada, confirmada pelo coeficiente de assimetria (não se aplica a bimodal nem com faixa isolada)"),
        ("N2", "Quantos picos a distribuição tem?", "número inteiro", "exata",
         "nº de máximos locais (não se aplica com faixa isolada)"),
        ("N2", "A faixa {f1} tem mais observações que a faixa {f2}?", "sim/não", "exata", "contagem(f1) > contagem(f2)"),
        ("N3", "Qual é o total de observações?", "número", "±5%", "soma das contagens"),
        ("N3", "Que percentual das observações fica abaixo de {v}?", "número", "±5%",
         "100 × contagem abaixo de v ÷ total"),
        ("N3", "Em qual faixa está a mediana?", "faixa", "exata", "faixa onde o acumulado passa de 50%"),
    ],
    "BOX": [
        ("N1", "Qual é a mediana do {A}?", "número", "±5%", "mediana do grupo"),
        ("N1", "Qual é o valor máximo do {A}, sem contar os outliers?", "número", "±5%", "fim do bigode superior"),
        ("N1", "Quantos outliers o {A} tem?", "número inteiro", "exata", "nº de pontos fora dos bigodes"),
        ("N2", "Qual grupo tem a maior mediana?", "categoria", "exata", "grupo de maior mediana"),
        ("N2", "Qual grupo tem a maior caixa?", "categoria", "exata", "grupo de maior intervalo interquartil"),
        ("N2", "As caixas do {A} e do {B} se sobrepõem?", "sim/não", "exata", "os intervalos [Q1, Q3] se cruzam"),
        ("N3", "Qual é o intervalo interquartil do {A}?", "número", "±5%", "Q3 − Q1"),
        ("N3", "Qual é a diferença entre as medianas do {A} e do {B}?", "número", "±5%", "mediana(A) − mediana(B)"),
        ("N3", "Qual é o limite superior para outliers do {A}?", "número", "±5%", "Q3 + 1,5 × (Q3 − Q1)"),
    ],
}


def catalogo():
    """[(id, tipo, nível, pergunta, formato, correção, como obter)] com ids como BAR-N1-1."""
    linhas = []
    for tipo, qs in PERGUNTAS.items():
        for i, (nv, perg, fmt, corr, gab) in enumerate(qs):
            n = sum(1 for q in qs[:i + 1] if q[0] == nv)
            linhas.append((f"{tipo}-{nv}-{n}", tipo, nv, perg, fmt, corr, gab))
    return linhas
