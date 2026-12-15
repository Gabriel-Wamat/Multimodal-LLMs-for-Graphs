# Inferência em gráficos V2.1

[Resultados consolidados](../results/published/inference/modelos.csv) · [Plano de recursos](manifests/v21/plan.snapshot.json) · [Revisões dos modelos](manifests/registry.json) · [Critérios de avaliação](../docs/resultados.md)

Cada pergunta recebe uma conversa nova, com um PNG e uma instrução de formato em português. Os 37 checkpoints são avaliados sem ajuste adicional. As entradas representam 2.500 pares de gráficos e 58.607 perguntas por modelo. Os arquivos deste diretório formam uma unidade independente do treinamento.

## Fluxo no Apuana

| Etapa | Implementação | Contrato |
|---|---|---|
| Preparação | [data.py](v2/data.py) | Confere os dois SHA-256 de entrada, mantém pares juntos e separa o gabarito. |
| Planejamento | [plan.py](v2/v21/plan.py) e [ajustes](manifests/v21/overrides.json) | Ordena por peso estimado e define classe e número de GPUs. O plano é um arquivo local, sem jobs pendentes no SLURM. |
| Download | [v21_fetch.sh](scripts/v21_fetch.sh) | Usa o ambiente existente em job CPU, sem GPU, e baixa as revisões fixadas. |
| Supervisão | [supervise.py](v2/v21/supervise.py) e [launch.py](v2/v21/launch.py) | Consulta cotas e previsão de início. Cancela a oferta no primeiro estado PENDING observado. |
| Execução | [runner.py](v2/v21/runner.py) | Seleciona o modelo após alocação, com pesos prontos, trava por modelo e retomada compatível com o hardware. |
| Geração | [vLLM](v2/v21/produce.py) e [Transformers](v2/v21/hfproduce.py) | Inferência offline em GPU. Verifica isolamento da geração antes de prosseguir. |
| Avaliação | [finalize.py](v2/v21/finalize.py) | Confere cobertura, hash das previsões e protocolo, aplica os dois corretores e grava o marcador de validação. |

A campanha usa o [prompt V2.1](v2/v21/protocol.py), com instruções explícitas para listas, faixas e opções. O motor vLLM reutiliza prefixos quando compatível. O plano restringe Qwen3.5 a uma sequência e desativa esse cache. Qwen-VL-Chat e duas variantes LLaVA-OV usam o caminho Transformers. A configuração efetiva de cada execução está no respectivo [run.json](../results/published/inference/validated_runs/).

## Preparar uma nova campanha

Use uma pasta isolada, sem copiar os diretórios de saída de uma campanha ativa. Execute os comandos nesta pasta. Os caminhos das duas entradas são variáveis fornecidas pelo operador.

```bash
python3 -m v2.data prepare --zip "$DATASET_ZIP" --xlsx "$MODELOS_XLSX" --root "$PWD"
python3 -m v2.data verify --data data
python3 -m v2.v21.plan --root "$PWD"
```

O preparador exige os bytes dos arquivos originais `Dataset_Graficos_v2.zip` e `Modelos_LLaVA_Qwen_Gemma.xlsx`. A [planilha de resultados](../results/published/resultados.xlsx) é uma saída distinta. Os [geradores](../datasets/) permitem construir outra coleção, mas fontes, empacotamento e versões podem mudar os hashes. Preserve os identificadores originais ao registrar uma nova versão.

Para validar apenas o plano sem os arquivos privados, a partir de `inference/`:

```bash
python3 -m unittest discover -s tests
```

## Requisitos operacionais

- No Apuana, a raiz ativa é `~/experimentos/inferencia-graficos-v2`. O treinamento usa `~/sistemas-inteligentes-hibridos`. A distribuição consolidada fica separada dos dois diretórios.
- O supervisor depende de SLURM, dos nós de login do Apuana e do ambiente de controle já instalado em `~/sistemas-inteligentes-hibridos/.venv-control`. Confira partições, limites da conta e espaço livre. O catálogo contém checkpoints com acesso condicionado à licença.
- Os caminhos relativos dos ambientes de GPU são `envs/vllm`, `envs/custom` e `envs/legacy`. As execuções vLLM registram versões por modelo, incluindo vLLM 0.32.0, PyTorch 2.13.0+cu130 e Transformers 5.18.0. Um checkout novo não instala essas dependências.
- Depois de validar os ambientes e garantir que não há outro supervisor na mesma raiz, o comando operacional é `python3 -m v2.v21.supervise --root "$PWD" --interval 60`. Ele pode submeter jobs. A presença de `manifests/v21/PAUSE` suspende novas ofertas.
- Consulte `reports/v21/estado.json`, `logs/v21/supervisor.jsonl` e `runs/apuana-v21/<id>/validated/complete.json`. Um journal parcial não comprova conclusão. O processo pode parar com código 75 após persistir um bloco. A retomada exige o mesmo protocolo.

As saídas primárias desta versão são JSONL e JSON. O [módulo de armazenamento](v2/storage.py) inclui a consolidação Parquet da campanha anterior. Não se deve inferir a existência de um Parquet V2.1 apenas pelo marcador JSON.
