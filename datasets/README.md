# Geradores de gráficos e perguntas para avaliar modelos multimodais

Este código gera os dois datasets usados no artigo, em português. Os gráficos são sintéticos e não têm os valores escritos:
para responder, é preciso ler a geometria (altura, posição, área, cor).

| Versão | Pasta | Gráficos | Tipos | Perguntas | Uso no artigo |
|---|---|---|---|---|---|
| V1 | `gerador_v1/` | 720 | 6 | 6.380 | treino e teste do LLaVA-1.5-7B e do Qwen2-VL-2B com três codificadores visuais |
| V2 | `gerador/` | 5.000 (2.500 pares) | 12 | 58.607 | avaliação de modelos pré-treinados, sem treino |

```
pip install -r requirements.txt
```

## Como gerar a V2 (5.000 gráficos)

```
cd gerador
python gerar_v2.py --saida ../dataset --pares 2500 --processos 8
python checar_v2.py --saida ../dataset
cd ..
python verificar.py --saida dataset
```

Leva de 1 a 2 minutos com 8 a 16 processos e ocupa cerca de 300 MB. `verificar.py` compara o resultado com o dataset do
artigo.

**Para gerar mais gráficos**, aumente `--pares` (por exemplo, `--pares 50000` gera 100 mil gráficos). O plano é fixo: os
2.500 primeiros pares são sempre os do artigo.

## Como gerar a V1 (720 gráficos)

```
cd gerador_v1/codigo
python gerar_graficos.py
python gerar_gabarito.py
```

Leva de 1 a 2 minutos. As saídas ficam em `gerador_v1/`: `graficos/` (PNG), `dados/` (CSV, `parametros.json` e
`gabarito.json`), `gabarito.xlsx` e `conferencia.html`, uma página para conferir as respostas gráfico por gráfico. São 120
gráficos de cada tipo (barras, linhas, dispersão, pizza, histograma e boxplot), em 6 estilos, com 54 perguntas-modelo: 9 por
tipo, 3 de cada nível. Números valem com 5% de tolerância; o resto precisa ser igual ao gabarito (`corrigir`, em
`correcao.py`). O gerador para se alguma pergunta ficar ambígua, como num empate.

As seções seguintes tratam da V2.

## O que sai

| Arquivo | Conteúdo |
|---|---|
| `graficos/<id>.png` | imagem do gráfico, por exemplo `BAR-00012-A.png` (tipo, número do par, lado A ou B) |
| `dados/<id>.csv` | os dados do gráfico; o gabarito sai só daqui |
| `perguntas.jsonl` | o que o modelo pode ver: `id`, `grafico`, `pergunta` e `formato` da resposta |
| `gabarito.jsonl` e `gabarito.csv` | uma linha por pergunta, com a resposta certa e os campos abaixo |
| `checagem.md` | relatório das checagens automáticas |

Campos do gabarito: `tipo`, `faixa` (dificuldade), `densidade` (poucos ou muitos elementos), `estrutura` (tipo de eixo),
`estilo` (visual), `nivel` (N1, N2 ou N3), `pergunta_id` (código em `PERGUNTAS.md`), `redacao`, `pergunta`, `formato`,
`correcao`, `pergunta_do_par`, `margem` (tamanho da diferença que decide a resposta), `resposta`, `valor` (valor exato, nos
números) e `tol_segura` (ver "Correção").

## Como cada par é gerado

1. **Plano.** O par de número *k* tem tipo, faixa de dificuldade, densidade e estrutura de eixo definidos por rodízio, de
   modo que todos os tipos e faixas tenham o mesmo número de pares (diferença máxima de 1). O estilo visual é sorteado entre 6.
2. **Dados do gráfico A.** São sorteados com uma semente própria do par (semente geral 20261205 e o número do par).
3. **Gráfico B.** É o gráfico A com uma mudança mínima, que inverte a resposta de uma pergunta, a pergunta do par. O resto
   do desenho é igual: estilo, cores e escala.
4. **Perguntas.** As perguntas-modelo do tipo são preenchidas para os dois gráficos. As que ficariam ambíguas são puladas (por
   exemplo, a inclinação de uma dispersão sem tendência clara).
5. **Validação.** O par é aceito só se a resposta da pergunta do par mudar de A para B, se a diferença que decide essa
   resposta estiver na faixa de dificuldade e se nenhuma comparação depender de uma diferença pequena demais para ver. Senão,
   os dados são sorteados de novo.
6. **Desenho.** As imagens são feitas com o matplotlib.

**Faixas de dificuldade:** tamanho da diferença que decide a resposta, em relação à amplitude dos dados (ou ao maior valor,
quando o eixo começa em zero): fácil, de 15% a 30%; média, de 5% a 10%; difícil, de 1% a 4%.

**Níveis das perguntas:** N1, ler um elemento; N2, comparar elementos; N3, calcular ou resumir. A lista completa das 148
perguntas-modelo está em `PERGUNTAS.md`.

## Correção

A regra está em `correcao.py`: `corrigir_v2(item, resposta)` para o resultado principal e `curva_v2(item, resposta)` para as
tolerâncias de 1, 2, 3, 5, 10, 15, 20 e 25%.

- **Números:** certos se estiverem dentro da tolerância, em relação ao valor exato. O resultado principal usa 5%.
- **Tolerância segura (`tol_segura`):** a maior tolerância que não aceita uma resposta errada provável, como o valor de outra
  barra. O resultado principal usa a menor entre 5% e a tolerância segura da pergunta.
- **Comparação entre tolerâncias:** deve usar as mesmas perguntas em todos os pontos, isto é, só as que têm tolerância segura
  de 25% (12.579 das 22.708 perguntas numéricas).
- **Outras respostas** (categoria, ano, contagem, lista, sim ou não): precisam ser iguais ao gabarito, sem diferenciar
  maiúsculas e acentos.

## Reprodutibilidade

- **V1:** gerada de novo em 14/12/2026, saiu idêntica à original: 720 imagens, 720 CSVs e gabarito.
- **Dados e gabarito da V2** foram iguais, arquivo por arquivo, em dois ambientes: Windows 11 (Python 3.14, numpy 2.5.2,
  matplotlib 3.11.1, pandas 3.0.6), usado no artigo, e Linux (Python 3.10, numpy 2.1.0, matplotlib 3.10.1, pandas 2.2.3).
- **Imagens** só são idênticas com as mesmas fontes e a mesma versão do matplotlib. Os estilos usam fontes do Windows (Arial,
  Segoe UI, Tahoma, Georgia e Trebuchet MS); se uma fonte não estiver instalada, entra outra, e mudam a aparência do texto e
  pequenos detalhes do desenho. Para comparar com os resultados do artigo, use as imagens originais.
