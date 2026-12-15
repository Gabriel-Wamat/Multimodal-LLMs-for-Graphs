# Multimodal LLMs for Graphs

**Quanto da resposta de um modelo multimodal depende do que ele vê no gráfico?** Este repositório reúne os geradores de gráficos em português, os experimentos com CLIP e DINOv3 e a avaliação de modelos pré-treinados em pares de imagens.

[Planilha Excel](results/published/resultados.xlsx) · [Treinamento em CSV](results/published/training/protocolos.csv) · [Inferência em CSV](results/published/inference/modelos.csv) · [Reprodução](docs/resultados.md)

## Dois experimentos, duas perguntas

| Experimento | Dados | O que medimos |
|---|---|---|
| [Treinamento V1](docs/graph_full_sft.md) | 720 gráficos, 6.380 perguntas, 6 tipos | Quanto a fusão com DINOv3 acrescenta ao CLIP? |
| [Inferência V2.1](inference/README.md) | 5.000 gráficos, 58.607 perguntas, 12 tipos | O modelo acompanha uma mudança visual que altera a resposta? |

| Imagem A | Imagem B |
|:---:|:---:|
| ![Gráfico A do par de barras 00012](datasets/exemplos/BAR-00012-A.png) | ![Gráfico B do par de barras 00012](datasets/exemplos/BAR-00012-B.png) |

No V2, a pergunta designada é a mesma para as duas imagens. O par só pontua quando o modelo acerta ambas. A [coleção de exemplos](datasets/exemplos/) e o [catálogo de perguntas](datasets/PERGUNTAS.md) mostram como o teste foi construído.

## Treinamento em gráficos

O piloto exploratório contém 360 gráficos e 3.173 perguntas. As seis configurações usam os mesmos gráficos de treino e desenvolvimento. O CLIP duplicado controla o comprimento da sequência visual ao repetir os tokens projetados. A fusão usa um projetor por encoder.

| Modelo | Representação | Só projetores | Duas etapas | Acertos em duas etapas |
|---|---|---:|---:|---:|
| LLaVA-1.5-7B | CLIP único | — | 24,52% | 778 |
| LLaVA-1.5-7B | CLIP duplicado | **27,92%** | 24,58% | 780 |
| LLaVA-1.5-7B | CLIP + DINOv3 | 24,27% | **24,71%** | 784 |
| Qwen2-VL-2B | CLIP único | — | 22,60% | 717 |
| Qwen2-VL-2B | CLIP duplicado | 24,30% | 24,33% | 772 |
| Qwen2-VL-2B | CLIP + DINOv3 | — | 24,11% | 765 |

**Só projetores** é um experimento independente com 2.475 perguntas e respostas. O treino em duas etapas começa com 277 descrições derivadas dos CSVs. Depois, atualiza projetores e modelo de linguagem com as mesmas 2.475 perguntas. Os encoders ficam congelados. O travessão indica ausência de resultado confirmado.

O LLaVA com CLIP duplicado acertou **886 perguntas** no primeiro protocolo e 780 no segundo. Como a supervisão e as taxas de aprendizado também mudaram, essa diferença não isola o efeito de descongelar o modelo de linguagem. Com duas etapas, trocar CLIP duplicado por CLIP + DINOv3 trouxe quatro acertos líquidos no LLaVA e sete a menos no Qwen.

[Histórico por época](results/published/training/epocas.csv) · [Acertos por grupo](results/published/training/acertos_por_grupo.csv) · [Comparações pareadas](results/published/training/comparacoes.csv) · [Protocolo de avaliação](docs/evaluation.md)

## Inferência na versão expandida

Em 14 de dezembro de 2026, o recorte reunia **25 de 37 modelos validados** e **1.465.175 respostas**. Cada modelo respondeu às 58.607 perguntas sem ajuste adicional nos gráficos do projeto. A classificação abaixo usa o corretor V2.1.

| Modelo | Acertos | Acurácia | Pares corretos em 2.500 | Acurácia A/B |
|---|---:|---:|---:|---:|
| Qwen3.5-27B | 44.576 | **76,06%** | 1.596 | **63,84%** |
| Gemma 4 12B | 40.517 | 69,13% | 1.370 | 54,80% |
| Gemma 4 26B-A4B | 39.216 | 66,91% | 1.211 | 48,44% |
| Qwen3.5-9B | 38.105 | 65,02% | 1.208 | 48,32% |
| Qwen2.5-VL-7B | 35.354 | 60,32% | 1.012 | 40,48% |

**Limite de comparação.** Os corretores desta campanha usam a tolerância segura de cada pergunta. O [gerador](datasets/README.md) recomenda também um teto de 5%, que mudaria o critério em 16.579 perguntas. Os números acima preservam a regra executada. Uma avaliação com teto precisa de uma nova correção das respostas. V1 e V2 diferem em dados, modelos e critérios de acerto.

[Todos os modelos e revisões](results/published/inference/modelos.csv) · [Métricas e intervalos por execução](results/published/inference/validated_runs/) · [Operação no Apuana](inference/README.md)

## Como começar

Para verificar a consistência dos CSVs publicados, use Python 3.10 a 3.12. Esta etapa lê somente os agregados do repositório.

```bash
git clone https://github.com/Gabriel-Wamat/Multimodal-LLMs-for-Graphs.git
cd Multimodal-LLMs-for-Graphs
python3 scripts/local/experiment_tables.py --check
```

| Objetivo | Ponto de entrada |
|---|---|
| Gerar os datasets e inspecionar exemplos | [Geradores V1 e V2](datasets/README.md) |
| Instalar dependências, treinar e avaliar um PNG | [Guia do piloto](docs/uso.md) e [arquitetura](docs/architecture.md) |
| Recriar os CSVs e a planilha | [Fontes e validação](docs/resultados.md) |
| Examinar os experimentos históricos | [Notebook](notebooks/resultados_experimentos.ipynb) e [registros](results/published/README.md) |
| Preparar e executar a campanha V2.1 | [Pipeline isolado](inference/README.md) |
| Consultar requisitos e arquivos privados | [Reprodutibilidade](docs/reproducibility.md) |

## Referência

A adaptação parte de [Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs](https://arxiv.org/abs/2401.06209), de Tong et al., e do [código oficial MMVP](https://github.com/tsb0601/MMVP). O trabalho original combina CLIP e DINOv2. Aqui investigamos DINOv3 em outras bases e com supervisão específica para gráficos.
