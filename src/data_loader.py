"""
Monta a base consolidada (casos, óbitos e vacinação) por UF, Região e Brasil.

Fonte principal: wcota/covid19br (casos, óbitos e doses por UF, fev/2020 → mar/2023).
População: estimativa IBGE usada pelo Brasil.IO (`estimated_population` das linhas de estado).

Também agrega os microdados do SIVEP-Gripe (hospitalizações e óbitos por COVID-19)
por semana epidemiológica × UF × faixa etária.

Uso:
    from data_loader import carregar_base, carregar_sivep
    base = carregar_base()                 # lê data/processed/ (ou gera, se não existir)
    br = base[base['local'] == 'Brasil']
    sivep = carregar_sivep()               # semana × UF × faixa etária

Ou pela linha de comando, para (re)gerar o arquivo processado:
    venv/bin/python src/data_loader.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
DIR_RAW = RAIZ / "data" / "raw"
DIR_PROC = RAIZ / "data" / "processed"
ARQ_BASE = DIR_PROC / "base_vacinacao_mortalidade.csv.gz"
ARQ_SIVEP = DIR_PROC / "sivep_semanal_faixa_etaria.csv.gz"

REGIOES = {
    "Norte": ["AC", "AM", "AP", "PA", "RO", "RR", "TO"],
    "Nordeste": ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"],
    "Centro-Oeste": ["DF", "GO", "MS", "MT"],
    "Sudeste": ["ES", "MG", "RJ", "SP"],
    "Sul": ["PR", "RS", "SC"],
}
UF_PARA_REGIAO = {uf: reg for reg, ufs in REGIOES.items() for uf in ufs}

INICIO_VACINACAO = pd.Timestamp("2021-01-17")
# Antes disso, os valores de `vaccinated_third` são ruído de registro (ex.: 143 "reforços" em jan/2021).
INICIO_REFORCO = pd.Timestamp("2021-08-15")
# A partir de mar/2023 a coleta do wcota se degrada (vários dias zerados seguidos): cortamos a série aqui.
DATA_FIM = pd.Timestamp("2023-02-28")

# Contagens diárias (somáveis entre UFs) que formam a base antes dos indicadores derivados
CONTAGENS = ["casos", "obitos", "dose1_acum", "completo_acum", "reforco_acum"]


def carregar_populacao() -> pd.Series:
    """População estimada por UF (IBGE, via Brasil.IO)."""
    b = pd.read_csv(
        DIR_RAW / "brasilio_caso_full.csv.gz",
        usecols=["state", "place_type", "is_last", "estimated_population"],
    )
    pop = b[(b["place_type"] == "state") & b["is_last"]].set_index("state")["estimated_population"]
    return pop.astype("int64").rename("populacao")


def carregar_wcota() -> pd.DataFrame:
    """Lê o wcota (só UFs, sem a linha TOTAL) e padroniza nomes de colunas."""
    w = pd.read_csv(DIR_RAW / "wcota_estados.csv", parse_dates=["date"])
    w = w[(w["state"] != "TOTAL") & (w["date"] <= DATA_FIM)]
    w = w.rename(columns={
        "date": "data", "state": "uf",
        "newCases": "casos", "newDeaths": "obitos",
        "vaccinated": "dose1_acum", "vaccinated_third": "reforco_acum",
    })
    # Esquema completo = 2ª dose + dose única (Janssen)
    w["completo_acum"] = w["vaccinated_second"].fillna(0) + w["vaccinated_single"].fillna(0)
    w = w[["data", "uf"] + CONTAGENS].sort_values(["uf", "data"])

    # Vacinação: antes do início é 0; lacunas no meio da série repetem o último acumulado
    for col in ["dose1_acum", "completo_acum", "reforco_acum"]:
        w.loc[w["data"] < INICIO_VACINACAO, col] = 0
        w[col] = w.groupby("uf")[col].ffill().fillna(0)
    w.loc[w["data"] < INICIO_REFORCO, "reforco_acum"] = 0
    return w


def _agregar(w: pd.DataFrame, pop: pd.Series) -> pd.DataFrame:
    """Empilha UF, Região e Brasil numa mesma tabela longa (coluna `nivel`)."""
    soma = CONTAGENS + ["populacao"]

    # Completa todas as datas para todas as UFs antes de agregar (UFs começam em datas diferentes)
    datas = pd.date_range(w["data"].min(), w["data"].max())
    idx = pd.MultiIndex.from_product([sorted(w["uf"].unique()), datas], names=["uf", "data"])
    w = w.set_index(["uf", "data"]).reindex(idx).reset_index()
    w["regiao"] = w["uf"].map(UF_PARA_REGIAO)
    w["populacao"] = w["uf"].map(pop)
    w[["casos", "obitos"]] = w[["casos", "obitos"]].fillna(0)
    w[["dose1_acum", "completo_acum", "reforco_acum"]] = (
        w.groupby("uf")[["dose1_acum", "completo_acum", "reforco_acum"]].ffill().fillna(0)
    )

    uf = w.assign(nivel="UF", local=w["uf"])
    reg = w.groupby(["regiao", "data"], as_index=False)[soma].sum().assign(nivel="Região")
    reg["local"] = reg["regiao"]
    br = w.groupby("data", as_index=False)[soma].sum().assign(nivel="Brasil", local="Brasil", regiao="Brasil")
    cols = ["nivel", "local", "regiao", "data"] + soma
    return pd.concat([uf[cols], reg[cols], br[cols]], ignore_index=True)


def _indicadores(df: pd.DataFrame) -> pd.DataFrame:
    """Médias móveis (7 e 14 dias), taxas por 100 mil e cobertura vacinal (%)."""
    df = df.sort_values(["local", "data"]).copy()
    g = df.groupby("local")

    df["obitos_acum"] = g["obitos"].cumsum()
    df["casos_acum"] = g["casos"].cumsum()
    for dose in ["dose1", "completo", "reforco"]:
        df[f"{dose}_novas"] = g[f"{dose}_acum"].diff().fillna(0)
        df[f"{dose}_pct"] = df[f"{dose}_acum"] / df["populacao"] * 100

    g = df.groupby("local")  # recria após novas colunas
    for col in ["casos", "obitos", "dose1_novas", "completo_novas", "reforco_novas"]:
        for janela in (7, 14):
            df[f"{col}_mm{janela}"] = g[col].transform(lambda s: s.rolling(janela, min_periods=1).mean())
    for col in ["casos", "obitos"]:
        df[f"{col}_mm7_100k"] = df[f"{col}_mm7"] / df["populacao"] * 100_000
    return df.reset_index(drop=True)


def montar_base(salvar: bool = True) -> pd.DataFrame:
    base = _indicadores(_agregar(carregar_wcota(), carregar_populacao()))
    if salvar:
        DIR_PROC.mkdir(parents=True, exist_ok=True)
        base.to_csv(ARQ_BASE, index=False, float_format="%.6g")
    return base


def carregar_base(recriar: bool = False) -> pd.DataFrame:
    """Lê a base processada; gera a partir de data/raw/ se não existir (ou se recriar=True)."""
    if recriar or not ARQ_BASE.exists():
        return montar_base()
    return pd.read_csv(ARQ_BASE, parse_dates=["data"])


def cfr_defasada(df_local: pd.DataFrame, lag: int = 14, janela: int = 28, min_casos: int = 100) -> pd.Series:
    """Letalidade aparente (%): óbitos na janela ÷ casos na mesma janela deslocada `lag` dias para trás.

    Ex.: com lag=14 e janela=28, a CFR de 31/05 compara óbitos de 04/05–31/05
    com casos de 20/04–17/05 (quem morre hoje se infectou ~2 semanas antes).
    """
    s = df_local.set_index("data")
    obitos = s["obitos"].rolling(janela).sum()
    casos = s["casos"].shift(lag).rolling(janela).sum()
    return (obitos / casos.where(casos >= min_casos) * 100).rename(f"cfr_lag{lag}")


# =============================================================================================
# SIVEP-Gripe: hospitalizações e óbitos por COVID-19 por faixa etária
# =============================================================================================
# Cada arquivo INFLUDaa traz os casos com início de sintomas no ano epidemiológico `aa`
# (os arquivos não se sobrepõem). Códigos do dicionário de dados:
#   CLASSI_FIN = 5 → SRAG por COVID-19      EVOLUCAO = 2 → óbito por SRAG (1 = cura, 3 = óbito por outra causa)
#   TP_IDADE: 1 = dias, 2 = meses, 3 = anos (NU_IDADE_N é o número nessa unidade)
SIVEP_ANOS = [2020, 2021, 2022, 2023]
SIVEP_COLUNAS = ["DT_SIN_PRI", "DT_EVOLUCA", "EVOLUCAO", "CLASSI_FIN", "NU_IDADE_N", "TP_IDADE", "SG_UF"]

FAIXAS_ETARIAS = {  # rótulo: (idade mínima, idade máxima)
    "0-19": (0, 19), "20-39": (20, 39), "40-59": (40, 59), "60-69": (60, 69),
    "70-79": (70, 79), "80-89": (80, 89), "90+": (90, 120),
}

# Data de referência ("ponto zero") da vacinação de cada faixa etária, conferida em dez/2026 com:
#   - Informes Técnicos do PNI/Ministério da Saúde: 3º (23/02/2021, 5ª pauta: 85-89 a 100% e 80-84 a 24%)
#     e 14º (16ª pauta, fim de abr/2021: 65-69 a 100%; 60-64 de 2,4% a 100% entre a 13ª e a 16ª pauta;
#     depois comorbidades 55-59 e população geral por idade decrescente)
#     https://www.gov.br/saude/pt-br/assuntos/saude-de-a-a-z/c/covid-19/informes-tecnicos/2021
#   - Documento Técnico da SES-SP (31ª atualização, 21/12/2021), com o início de cada idade em SP.
# Os informes só definem a distribuição de doses; o início em cada idade foi decidido pelos estados.
# Regra: data em que cerca de METADE da faixa já tinha sido chamada no cronograma de SP (cada faixa
# levou de 2 a 6 semanas para ser chamada inteira), coerente com a ordem e as pautas nacionais.
#   90+ 08/02 (SP: 08/02) · 80-89 22/02 (85-89 em 12/02, 80-84 em 27/02) · 70-79 15/03 (77-79 em 03/03 ... 70-71 em 27/03)
#   60-69 12/04 (69 em 27/03 ... 60-62 em 06/05) · 40-59 01/06 (comorbidades 55-59 em 12/05; geral 50-59 em 16/06, 40-42 em 30/06)
#   20-39 15/07 (37-39 em 08/07 ... 30-34 em 19/07) · 0-19 30/08 (15-17 em SP; MS recomendou 12-17 a partir de 15/09/2021;
#   crianças de 5 a 11 anos só a partir de jan/2022). 40-59 é a data mais incerta (comorbidades × público geral).
# Sensibilidade (notebook 03, seção 7): com as datas de SP o cenário moderado vai de 37,5 mil para cerca de 34,5 mil.
CALENDARIO_VACINAL = {
    "90+": "2021-02-08", "80-89": "2021-02-22", "70-79": "2021-03-15",
    "60-69": "2021-04-12", "40-59": "2021-06-01", "20-39": "2021-07-15", "0-19": "2021-08-30",
}
CALENDARIO_VACINAL = {k: pd.Timestamp(v) for k, v in CALENDARIO_VACINAL.items()}


def _numerico(s: pd.Series) -> pd.Series:
    """Os arquivos misturam '2' (texto) e 2.0 (número) na mesma coluna: comparar sem converter perde linhas."""
    return pd.to_numeric(s, errors="coerce")


def carregar_sivep_microdados() -> pd.DataFrame:
    """Lê os .parquet do SIVEP (só as colunas usadas), corrige tipos e mantém só os casos de COVID-19."""
    partes = []
    for ano in SIVEP_ANOS:
        arq = DIR_RAW / "sivep" / f"INFLUD{ano % 100:02d}.parquet"
        if not arq.exists():
            raise FileNotFoundError(f"{arq} não encontrado — rode `venv/bin/python src/baixar_dados.py`")
        partes.append(pd.read_parquet(arq, columns=SIVEP_COLUNAS))
    df = pd.concat(partes, ignore_index=True)

    for col in ["EVOLUCAO", "CLASSI_FIN", "NU_IDADE_N", "TP_IDADE"]:
        df[col] = _numerico(df[col])
    df = df[df["CLASSI_FIN"] == 5].copy()

    # Idade em anos: menores de 1 ano (TP_IDADE 1 ou 2) contam como 0
    df["idade"] = np.where(df["TP_IDADE"] == 3, df["NU_IDADE_N"], 0)
    df = df[df["idade"].between(0, 120)]
    rotulos = list(FAIXAS_ETARIAS)
    limites = [-1] + [maximo for _, maximo in FAIXAS_ETARIAS.values()]
    df["faixa"] = pd.cut(df["idade"], bins=limites, labels=rotulos).astype(str)

    df["obito"] = df["EVOLUCAO"] == 2
    df["uf"] = df["SG_UF"].astype("string").str.strip()
    return df[["DT_SIN_PRI", "DT_EVOLUCA", "uf", "idade", "faixa", "obito"]]


def _semana(datas: pd.Series) -> pd.Series:
    """Domingo que inicia a semana epidemiológica (SE vai de domingo a sábado)."""
    return datas.dt.to_period("W-SAT").dt.start_time


def montar_sivep(salvar: bool = True) -> pd.DataFrame:
    """Agrega por semana × UF × faixa etária (inclui também as linhas de Brasil, com uf='BR').

    Colunas:
      hosp             hospitalizações por COVID-19, pela semana de início dos sintomas
      obitos_sintoma   óbitos, pela semana de INÍCIO DOS SINTOMAS (melhor p/ ligar à data da infecção)
      obitos_evolucao  óbitos, pela semana do ÓBITO (comparável às séries de boletins, como o wcota)
    """
    df = carregar_sivep_microdados()
    df["sem_sintoma"] = _semana(df["DT_SIN_PRI"])
    df["sem_obito"] = _semana(df["DT_EVOLUCA"])
    df = df[(df["sem_sintoma"] >= "2020-02-23") & (df["sem_sintoma"] <= DATA_FIM)]

    chaves = ["uf", "faixa"]
    por_sintoma = (df.groupby(["sem_sintoma"] + chaves)
                     .agg(hosp=("obito", "size"), obitos_sintoma=("obito", "sum"))
                     .rename_axis(["semana"] + chaves))
    por_obito = (df[df["obito"] & df["sem_obito"].notna() & (df["sem_obito"] <= DATA_FIM)]
                   .groupby(["sem_obito"] + chaves).size().rename("obitos_evolucao")
                   .rename_axis(["semana"] + chaves))
    uf = pd.concat([por_sintoma, por_obito], axis=1).fillna(0).astype("int64").reset_index()
    uf = uf[uf["uf"].isin(UF_PARA_REGIAO)]  # descarta UF vazia/inválida (~0,02% dos registros)

    br = uf.groupby(["semana", "faixa"], as_index=False)[["hosp", "obitos_sintoma", "obitos_evolucao"]].sum()
    br["uf"] = "BR"
    sivep = pd.concat([uf, br[uf.columns]], ignore_index=True).sort_values(["uf", "semana", "faixa"])

    if salvar:
        DIR_PROC.mkdir(parents=True, exist_ok=True)
        sivep.to_csv(ARQ_SIVEP, index=False)
    return sivep.reset_index(drop=True)


def carregar_sivep(recriar: bool = False) -> pd.DataFrame:
    """Lê a agregação semanal do SIVEP; gera a partir de data/raw/sivep/ se não existir (ou se recriar=True)."""
    if recriar or not ARQ_SIVEP.exists():
        return montar_sivep()
    return pd.read_csv(ARQ_SIVEP, parse_dates=["semana"])


if __name__ == "__main__":
    base = montar_base()
    print(f"Base gravada em {ARQ_BASE.relative_to(RAIZ)}: {len(base):,} linhas, "
          f"{base['local'].nunique()} locais, {base['data'].min().date()} → {base['data'].max().date()}")
    sivep = montar_sivep()
    print(f"SIVEP gravado em {ARQ_SIVEP.relative_to(RAIZ)}: {len(sivep):,} linhas, "
          f"{sivep.loc[sivep['uf'] == 'BR', 'obitos_sintoma'].sum():,} óbitos por COVID-19 (Brasil)")
