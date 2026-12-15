"""
Baixa os dados brutos do projeto para data/raw/.

Fontes agregadas (pequenas):
  - brasilio_caso_full.csv.gz : Brasil.IO — casos e óbitos diários por município e UF (até 27/03/2022)
  - wcota_estados.csv         : wcota/covid19br — casos, óbitos e VACINAÇÃO diária por UF
  - owid_vacinacao.csv        : Our World in Data — vacinação por país (usar para validar o total Brasil)

Microdados (grandes, ~280 MB no total):
  - sivep/INFLUD20.parquet ... INFLUD23.parquet : SIVEP-Gripe (OpenDataSUS) — uma linha por
    hospitalização por SRAG, com idade, data de sintomas, evolução (óbito/cura), classificação
    (COVID-19 = CLASSI_FIN 5) e, a partir de 2021, doses de vacina recebidas.
    O SIVEP é um "banco vivo": o Ministério republica os arquivos com a data no nome
    (ex.: INFLUD21-23-03-2026.parquet). Por isso as URLs são DESCOBERTAS na página do portal,
    e o arquivo local é salvo sem a data. A versão baixada fica registrada no MANIFESTO.json.

Uso (a partir da raiz do projeto):
    venv/bin/python src/baixar_dados.py                    # baixa só o que ainda não existe
    venv/bin/python src/baixar_dados.py --sem-sivep        # pula os microdados grandes
    venv/bin/python src/baixar_dados.py --forcar           # baixa tudo de novo
    venv/bin/python src/baixar_dados.py --apenas sivep/INFLUD21.parquet

Usa a biblioteca padrão para baixar; `pyarrow` só é necessário para validar os .parquet.
Ao final grava data/raw/MANIFESTO.json com URL, data do download, tamanho e SHA-256 de cada arquivo.
"""

import argparse
import gzip
import hashlib
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DIR_RAW = RAIZ / "data" / "raw"
USER_AGENT = "analise-covid-estudo/1.0 (python-urllib)"

# ---------------------------------------------------------------------------------------------
# Fontes com URL fixa
# ---------------------------------------------------------------------------------------------
FONTES = {
    "brasilio_caso_full.csv.gz": {
        "url": "https://data.brasil.io/dataset/covid19/caso_full.csv.gz",
        "descricao": "Brasil.IO — casos/óbitos por município e UF (boletins das secretarias estaduais)",
        "colunas_esperadas": ["date", "state", "city", "place_type", "new_confirmed", "new_deaths",
                              "estimated_population"],
    },
    "wcota_estados.csv": {
        "url": "https://raw.githubusercontent.com/wcota/covid19br/master/cases-brazil-states.csv",
        "descricao": "wcota/covid19br — casos, óbitos e doses aplicadas por UF",
        "colunas_esperadas": ["date", "state", "newDeaths", "newCases", "vaccinated", "vaccinated_second"],
    },
    "owid_vacinacao.csv": {
        "url": "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/vaccinations/vaccinations.csv",
        "descricao": "Our World in Data — vacinação por país (filtrar location == 'Brazil')",
        "colunas_esperadas": ["location", "date", "people_vaccinated", "people_fully_vaccinated",
                              "total_boosters"],
    },
}

# ---------------------------------------------------------------------------------------------
# SIVEP-Gripe (URL descoberta na hora)
# ---------------------------------------------------------------------------------------------
# Se o Ministério renomear o conjunto de novo (ex.: "srag-2019-a-2027"), passe --sivep-dataset.
SIVEP_DATASET = "srag-2019-a-2026"
SIVEP_PAGINA = "https://dadosabertos.saude.gov.br/dataset/{}"
SIVEP_ANOS = [2020, 2021, 2022, 2023]  # a análise vai de fev/2020 a fev/2023

COLUNAS_SIVEP = ["DT_SIN_PRI", "DT_EVOLUCA", "EVOLUCAO", "CLASSI_FIN", "NU_IDADE_N", "TP_IDADE", "SG_UF"]
COLUNAS_SIVEP_VACINA = ["VACINA_COV", "DOSE_1_COV", "DOSE_2_COV"]  # só existem a partir de 2021

for _ano in SIVEP_ANOS:
    FONTES[f"sivep/INFLUD{_ano % 100:02d}.parquet"] = {
        "sivep_ano": _ano,
        "descricao": f"SIVEP-Gripe {_ano} — microdados de hospitalizações e óbitos por SRAG",
        "colunas_esperadas": COLUNAS_SIVEP + (COLUNAS_SIVEP_VACINA if _ano >= 2021 else []),
    }


def descobrir_urls_sivep(dataset: str) -> dict[int, str]:
    """Lê a página do conjunto no portal dadosabertos.saude.gov.br e devolve {ano: url do .parquet}.

    O portal é um app Next.js: os metadados do conjunto (no formato CKAN) vêm embutidos
    no <script id="__NEXT_DATA__">, em props.pageProps.resources.
    """
    url = SIVEP_PAGINA.format(dataset)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', html, re.S)
    if not m:
        raise RuntimeError(f"a página {url} não tem __NEXT_DATA__ (o portal mudou de formato?)")
    recursos = json.loads(m.group(1)).get("props", {}).get("pageProps", {}).get("resources", [])

    padrao = re.compile(r"/SRAG/(\d{4})/INFLUD\d{2}-[\d-]+\.parquet$", re.I)
    urls = {}
    for r in recursos:
        achado = padrao.search(r.get("url") or "")
        if achado:
            urls[int(achado.group(1))] = r["url"]
    if not urls:
        raise RuntimeError(f"nenhum .parquet do SIVEP encontrado em {url} — confira o nome do conjunto "
                           f"no portal e passe --sivep-dataset <nome>")
    return urls


# ---------------------------------------------------------------------------------------------
# Download e validação
# ---------------------------------------------------------------------------------------------
def baixar(url: str, destino: Path) -> None:
    """Baixa `url` para `destino` mostrando o progresso. Escreve num .part e renomeia no fim,
    para que um download interrompido nunca deixe um arquivo incompleto com o nome final."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    temp = destino.with_suffix(destino.suffix + ".part")
    interativo = sys.stdout.isatty()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp, open(temp, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        baixado, ultimo_decil = 0, -1
        while bloco := resp.read(1024 * 256):
            f.write(bloco)
            baixado += len(bloco)
            if not total:
                continue
            pct = baixado / total * 100
            if interativo:
                print(f"\r  {baixado / 1e6:7.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)", end="", flush=True)
            elif int(pct // 10) > ultimo_decil:  # fora do terminal (log), só a cada 10%
                ultimo_decil = int(pct // 10)
                print(f"  {pct:3.0f}% de {total / 1e6:.1f} MB", flush=True)
    if interativo:
        print()
    if total and baixado != total:
        temp.unlink(missing_ok=True)
        raise IOError(f"download incompleto: {baixado} de {total} bytes")
    temp.replace(destino)


def ler_colunas(caminho: Path) -> list[str]:
    if caminho.suffix == ".parquet":
        import pyarrow.parquet as pq  # import tardio: só é necessário para o SIVEP
        return pq.read_schema(caminho).names
    abrir = gzip.open if caminho.suffix == ".gz" else open
    with abrir(caminho, "rt", encoding="utf-8") as f:
        return f.readline().strip().split(",")


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forcar", action="store_true", help="baixa de novo mesmo se o arquivo já existir")
    parser.add_argument("--apenas", nargs="+", choices=FONTES, metavar="ARQUIVO",
                        help=f"baixa só os arquivos indicados: {', '.join(FONTES)}")
    parser.add_argument("--sem-sivep", action="store_true", help="não baixa os microdados do SIVEP-Gripe")
    parser.add_argument("--sivep-dataset", default=SIVEP_DATASET,
                        help=f"nome do conjunto SRAG no portal (padrão: {SIVEP_DATASET})")
    args = parser.parse_args()

    selecionados = {
        nome: fonte for nome, fonte in FONTES.items()
        if (not args.apenas or nome in args.apenas) and not (args.sem_sivep and "sivep_ano" in fonte)
    }

    DIR_RAW.mkdir(parents=True, exist_ok=True)
    manifesto_path = DIR_RAW / "MANIFESTO.json"
    manifesto = json.loads(manifesto_path.read_text()) if manifesto_path.exists() else {}

    urls_sivep = {}
    if any("sivep_ano" in f for f in selecionados.values()):
        print(f"Procurando os arquivos do SIVEP-Gripe no portal ({args.sivep_dataset})...")
        try:
            urls_sivep = descobrir_urls_sivep(args.sivep_dataset)
            print(f"  encontrados: {', '.join(str(a) for a in sorted(urls_sivep))}\n")
        except Exception as e:
            print(f"  ERRO: {e}\n")

    erros = []
    for nome, fonte in selecionados.items():
        destino = DIR_RAW / nome
        print(f"[{nome}] {fonte['descricao']}")

        url = fonte.get("url") or urls_sivep.get(fonte.get("sivep_ano"))
        if url is None and not destino.exists():
            print("  ERRO: URL não encontrada no portal")
            erros.append(nome)
            continue

        baixou = False
        if destino.exists() and not args.forcar:
            print("  já existe — pulando (use --forcar para baixar de novo)")
            url_local = manifesto.get(nome, {}).get("url")
            if url and url_local and url != url_local:
                print(f"  aviso: há uma versão mais nova no portal ({Path(url).name}); a local é "
                      f"{Path(url_local).name}. Para atualizar: --forcar --apenas {nome}")
            url = url_local or url
        else:
            try:
                print(f"  baixando {url}")
                baixar(url, destino)
                baixou = True
            except Exception as e:  # rede, HTTP 404, timeout...
                print(f"  ERRO: {e}")
                erros.append(nome)
                continue

        # Validação mínima: o arquivo tem as colunas que o projeto usa?
        try:
            colunas = ler_colunas(destino)
        except Exception as e:
            print(f"  ERRO ao ler o arquivo: {e}")
            erros.append(nome)
            continue
        faltando = [c for c in fonte["colunas_esperadas"] if c not in colunas]
        if faltando:
            print(f"  AVISO: colunas esperadas ausentes: {faltando} (a fonte pode ter mudado de formato)")
            erros.append(nome)
        else:
            print(f"  ok — {len(colunas)} colunas, {destino.stat().st_size / 1e6:.1f} MB")

        anterior = manifesto.get(nome, {})
        manifesto[nome] = {
            "url": url,
            "descricao": fonte["descricao"],
            "baixado_em": datetime.now(timezone.utc).isoformat(timespec="seconds")
            if baixou or "baixado_em" not in anterior else anterior["baixado_em"],
            "bytes": destino.stat().st_size,
            "sha256": sha256(destino),
        }

    manifesto_path.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False))
    print(f"\nManifesto gravado em {manifesto_path.relative_to(RAIZ)}")

    if erros:
        print(f"Arquivos com problema: {erros}")
        return 1
    print("Todos os arquivos estão prontos.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
