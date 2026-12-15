# Resultados e rastreabilidade

[Planilha de resultados](../results/published/resultados.xlsx) · [CSV de treino](../results/published/training/protocolos.csv) · [CSV de inferência](../results/published/inference/modelos.csv)

O recorte de 14 de dezembro de 2026 separa o piloto exploratório da campanha de inferência. As proporções nos CSVs usam escala de 0 a 1. A planilha exibe percentuais. Um campo vazio significa que a medida não se aplica ou que não há avaliação confirmada.

## Piloto de treinamento

| Dados V1 | Gráficos | Perguntas | Uso |
|---|---:|---:|---|
| Treino | 277 | 2.475 | Ajuste supervisionado |
| Desenvolvimento | 83 | 632 | Seleção do checkpoint |
| Piloto | 360 | 3.173 | Comparação exploratória |

No [ajuste só de projetores](../configs/alignment_training_v1.json), os projetores recebem diretamente pares de perguntas e respostas durante três épocas, com taxa de aprendizado de 0,0001. O modelo de linguagem permanece congelado.

No [treino em duas etapas](../configs/graph_full_sft_v1.json), a primeira etapa usa uma descrição por gráfico de treino, derivada do CSV, com taxa de 0,002. A segunda usa as 2.475 perguntas e respostas com taxa de 0,00002. O modelo de linguagem inteiro e os projetores recebem gradientes nessa etapa. Cada etapa tem três épocas. CLIP e DINOv3 permanecem congelados. O checkpoint histórico do ajuste só de projetores não inicializa o treino em duas etapas.

A acurácia é a fração de perguntas aceitas pelo [corretor](evaluation.md). Respostas numéricas aproximadas seguem os limites inclusivos do gabarito. As respostas exatas passam por normalização, inclusive equivalência binária em inglês. Uma resposta fora do formato pode receber zero mesmo contendo a informação correta. As diferenças são exploratórias, com uma semente e exposição prévia ao piloto.

| Evidência | Interpretação |
|---|---|
| [Resumo histórico](../results/published/summary.json) | O campo `pilot_results[].after` contém o ajuste apenas dos projetores. |
| [Resumo por configuração](../results/published/training/resumo.json) | Contagens sobre os mesmos IDs. Os hashes identificam os arquivos de origem. |
| [Históricos](../results/published/training/history/) e [épocas](../results/published/training/epocas.csv) | Época zero corresponde ao desenvolvimento após alinhamento. Hora ativa soma o tempo registrado pelo treinador. O pico em GiB usa o maior valor de memória alocada pelo PyTorch. |
| [Comparações](../results/published/training/comparacoes.csv) | Saldo do segundo modelo em relação ao primeiro. Cada linha inclui acertos compartilhados, erros compartilhados e os dois sentidos de discordância. |

## Inferência V2.1

O [catálogo](../inference/catalog.json) contém 37 modelos. O [plano congelado](../inference/manifests/v21/plan.snapshot.json) identifica os três modelos adiados por dimensionamento. Os demais modelos sem validação podem ter saídas parciais. A tabela não descreve a fila atual do SLURM.

No [diretório de evidências](../results/published/inference/validated_runs/), cada modelo validado tem três registros.

- `run.json` identifica checkpoint, revisão, motor, hardware, prompt e configuração de geração disponível.
- `validated/metrics.json` contém as métricas dos dois corretores sobre as mesmas respostas e os intervalos de 95% obtidos por bootstrap com 2.000 reamostragens.
- `validated/complete.json` registra os hashes de previsões, métricas e pontuações. Somente o arquivo de métricas integra o pacote público desses três itens.

O denominador geral é 58.607. Na métrica A/B, a unidade é o par de imagens. As duas respostas à pergunta designada precisam estar corretas. O denominador é 2.500. O corretor V2.1 flexibiliza a leitura de listas, faixas, unidades e algumas variações textuais. As colunas V2 e V2.1 da planilha se referem aos corretores aplicados à mesma geração.

### Tolerância numérica

A campanha aplica `abs(predição − alvo) ≤ abs(alvo) × tol_segura`. O [protocolo do gerador](../datasets/README.md) recomenda `min(0,05, tol_segura)`. Das 22.708 perguntas com alvo numérico e tolerância, 16.579 têm tolerância superior a 5%. Esse é o total de critérios que mudariam, não a quantidade de acertos que mudaria. Para informar o resultado com teto, será preciso reaplicar a regra aos JSONL originais, calcular novamente os pares e guardar as métricas com outro identificador. Os resultados publicados aqui mantêm a regra executada.

## Verificação e exportação

A partir da raiz, sem pesos ou acesso ao cluster, execute:

```bash
python3 scripts/local/experiment_tables.py --check
```

O script confere contagens de treino por nível e tipo, épocas selecionadas, catálogo, revisões, hashes dos protocolos e das métricas, denominadores e valores dos CSVs. A reprodução dos acertos a partir das respostas brutas exige os arquivos privados.

Para recriar as tabelas e a planilha, use Python 3.10–3.12. XlsxWriter é uma dependência exclusiva da exportação.

```bash
python3 scripts/local/experiment_tables.py
uv run --no-project --with xlsxwriter==3.2.5 python scripts/local/results_workbook.py
python3 scripts/local/experiment_tables.py --check
```

Para incorporar outro modelo, copie apenas os três registros indicados acima para uma pasta com o ID do catálogo. Confira a revisão, a presença do marcador de validação, as versões do protocolo, a data do recorte, a situação dos adiados e os números do README antes de publicar. Os dados completos e pesos continuam no Apuana.
