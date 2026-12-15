# Gera os gráficos (N_POR_TIPO de cada tipo) em graficos/, os dados em dados/ e os marcadores
# das perguntas ({A}, {B}, {x}, {v}...) escolhidos para cada gráfico em dados/parametros.json.
# Cada gráfico tem semente própria, então o resultado é o mesmo rodando em paralelo ou não.
# Uso: python gerar_graficos.py            (todos os tipos)
#      python gerar_graficos.py BAR BOX    (só os tipos indicados)
import json
import sys
from multiprocessing import Pool

import graf_barras
import graf_boxplot
import graf_dispersao
import graf_histograma
import graf_linhas
import graf_pizza
from graf_comum import DADOS, GRAFICOS, N_POR_TIPO

MODULOS = {"BAR": graf_barras, "LIN": graf_linhas, "DIS": graf_dispersao,
           "PIZ": graf_pizza, "HIS": graf_histograma, "BOX": graf_boxplot}


def _gerar(tarefa):
    tipo, i = tarefa
    return MODULOS[tipo].gerar(i)


if __name__ == "__main__":
    tipos = sys.argv[1:] or list(MODULOS)
    arq = DADOS / "parametros.json"
    parametros = json.loads(arq.read_text(encoding="utf-8")) if arq.exists() and sys.argv[1:] else {}
    for tipo in tipos:                        # apaga a versão anterior dos tipos que serão refeitos
        parametros = {k: v for k, v in parametros.items() if not k.startswith(tipo)}
        for f in [*GRAFICOS.glob(f"{tipo}-*.png"), *DADOS.glob(f"{tipo}-*.csv")]:
            f.unlink()

    tarefas = [(t, i) for t in tipos for i in range(N_POR_TIPO)]
    with Pool() as pool:
        for k, (gid, p) in enumerate(pool.imap_unordered(_gerar, tarefas), 1):
            parametros[gid] = p
            if k % N_POR_TIPO == 0:
                print(f"{k}/{len(tarefas)}", flush=True)

    ordem = list(MODULOS)
    parametros = dict(sorted(parametros.items(), key=lambda kv: (ordem.index(kv[0][:3]), kv[0])))
    arq.write_text(json.dumps(parametros, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ok:", len(parametros), "gráficos")
