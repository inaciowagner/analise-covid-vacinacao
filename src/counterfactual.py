"""
Motor do contrafactual: "quantos óbitos seriam evitados se a vacinação começasse N dias antes?"

Ideia (diferença-em-diferenças por faixa etária, com dados do SIVEP-Gripe):

1. Sem vacina, a razão entre os óbitos de uma faixa `g` e os de uma faixa de comparação `c` (ainda não
   vacinada) ficaria no nível pré-vacina `razao_pre[g]`, corrigido pelo efeito da variante Gama:
       esperados_g(t) = razao_pre[g] × fator_gama_g(t) × obitos_c(t)
2. O fator Gama varia no tempo conforme a prevalência p(t) da variante:
       fator_gama_g(t) = 1 − p(t) × (1 − f_g)
   em que f_g é a queda da razão observada em estados-controle (Gama sem vacina) e p(t) é estimada
   pelos próprios dados (faixas 60–69 e 70–79 antes de serem vacinadas) com uma curva logística.
3. A proteção da faixa `g`, τ semanas após o início da sua vacinação, é
       R_g(τ) = 1 − observados_g / esperados_g
   e é suavizada por uma rampa: R(τ) = Rmax × clip((τ − atraso) / duracao_rampa, 0, 1).
4. Contrafactual com antecipação de N dias: a curva de proteção começa N dias antes.
       sem_vacina_g(t) = observados_g(t) / (1 − R_g(τ))
       antecipado_g(t) = sem_vacina_g(t) × (1 − R_g(τ + N/7))
   Óbitos evitados a mais = Σ_t [observados_g(t) − antecipado_g(t)].

Premissas principais (detalhadas no notebook 03): o ritmo de vacinação dentro de cada faixa seria o
mesmo, só deslocado (haveria doses para isso); a faixa de comparação não é afetada pela antecipação
das outras (sem efeito indireto de redução de transmissão, o que é conservador); só óbitos
hospitalizados do SIVEP.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from data_loader import CALENDARIO_VACINAL

# Faixa-alvo → faixa de comparação (vacinada depois, por isso serve de controle por algumas semanas)
CONTROLE = {"90+": "40-59", "80-89": "40-59", "70-79": "40-59", "60-69": "40-59", "40-59": "20-39"}
GRUPOS = list(CONTROLE)
# A comparação vale até ~2 semanas após o início da vacinação da faixa de comparação
VALIDO_ATE = {c: CALENDARIO_VACINAL[c] + pd.Timedelta(days=13) for c in set(CONTROLE.values())}

BASE_2020 = ("2020-06-01", "2021-01-16")              # razão pré-vacina (média mensal)
BASE_FATOR = ("2020-06-01", "2020-11-28")             # linha de base para o fator Gama
JANELA_GAMA_SEM_VACINA = ("2020-12-27", "2021-02-07")  # Gama nos estados-controle, antes da vacina
# Faixas usadas para estimar a prevalência da Gama, cada uma até ~1 semana antes de ser vacinada
REF_PREVALENCIA = {"60-69": "2021-04-04", "70-79": "2021-03-07"}

UFS_CONTROLE = {
    "Amazonas": ["AM"],
    "6 UFs com onda forte": ["AC", "AM", "MG", "PA", "RO", "RR"],
}


# --------------------------------------------------------------------------------------------
# Blocos
# --------------------------------------------------------------------------------------------
def matriz_obitos(sivep: pd.DataFrame, ufs=None) -> pd.DataFrame:
    """Semana × faixa etária com os óbitos (semana de início dos sintomas). ufs=None → Brasil."""
    df = sivep[sivep["uf"] == "BR"] if ufs is None else sivep[sivep["uf"].isin(ufs)]
    return df.pivot_table(index="semana", columns="faixa", values="obitos_sintoma", aggfunc="sum").fillna(0)


def razoes_pre(ob: pd.DataFrame) -> dict:
    mensal = ob.loc[BASE_2020[0]:BASE_2020[1]].resample("MS").sum()
    return {g: float((mensal[g] / mensal[c]).mean()) for g, c in CONTROLE.items()}


def fatores_gama(ob_controle: pd.DataFrame) -> dict:
    """f_g: (razão g÷c na janela Gama-sem-vacina) ÷ (razão g÷c na base de 2020), nos estados-controle."""
    jan = ob_controle.loc[JANELA_GAMA_SEM_VACINA[0]:JANELA_GAMA_SEM_VACINA[1]].sum()
    base = ob_controle.loc[BASE_FATOR[0]:BASE_FATOR[1]].sum()
    return {g: float((jan[g] / jan[c]) / (base[g] / base[c])) for g, c in CONTROLE.items()}


def _logistica(dias, centro, escala):
    return 1 / (1 + np.exp(-(dias - centro) / escala))


def prevalencia_gama(ob: pd.DataFrame, rp: dict, f: dict) -> pd.Series:
    """p(t) da Gama, estimada pela queda da razão de faixas ainda não vacinadas: p = (1 − r/r_pre) / (1 − f).
    Ajusta uma logística (centro e escala) por mínimos quadrados numa grade e devolve p para todas as semanas."""
    t0 = pd.Timestamp("2021-01-01")
    pontos = []
    for g, fim in REF_PREVALENCIA.items():
        c = CONTROLE[g]
        janela = ob.loc["2020-11-29":fim]
        r = janela[g].rolling(3, center=True, min_periods=1).sum() / janela[c].rolling(3, center=True, min_periods=1).sum()
        p = (1 - r / rp[g]) / (1 - f[g])
        pontos.append(pd.DataFrame({"dias": (janela.index - t0).days, "p": p.values}))
    pts = pd.concat(pontos).dropna()
    centros = np.arange(-20, 91, 1.0)
    escalas = np.arange(3, 40, 0.5)
    C, E = np.meshgrid(centros, escalas, indexing="ij")
    pred = _logistica(pts["dias"].to_numpy()[None, None, :], C[..., None], E[..., None])
    erro = ((pred - pts["p"].to_numpy()[None, None, :]) ** 2).sum(axis=-1)
    i, j = np.unravel_index(erro.argmin(), erro.shape)
    dias_todas = (ob.index - t0).days
    p = pd.Series(_logistica(dias_todas, centros[i], escalas[j]), index=ob.index, name="prevalencia_gama")
    p.attrs["centro"] = t0 + pd.Timedelta(days=float(centros[i]))
    p.attrs["escala_dias"] = float(escalas[j])
    return p


def protecao_observada(ob: pd.DataFrame, g: str, rp: float, f: float, p: pd.Series) -> pd.DataFrame:
    """R_g(t) = 1 − observados / esperados, semana a semana, enquanto a faixa de comparação vale."""
    c = CONTROLE[g]
    fim = VALIDO_ATE[c]
    janela = ob.loc["2020-12-06":fim]
    obs = janela[g].rolling(3, center=True, min_periods=1).sum()
    ctrl = janela[c].rolling(3, center=True, min_periods=1).sum()
    esperados = rp * (1 - p.loc[janela.index] * (1 - f)) * ctrl
    tau = (janela.index - CALENDARIO_VACINAL[g]).days / 7
    return pd.DataFrame({"tau": tau, "protecao": 1 - obs / esperados}, index=janela.index)


@dataclass
class Curva:
    rmax: float
    atraso: float      # semanas até a proteção começar
    rampa: float       # semanas para ir de 0 a rmax

    def __call__(self, tau):
        tau = np.asarray(tau, dtype=float)
        return self.rmax * np.clip((tau - self.atraso) / self.rampa, 0, 1)


_RMAX = np.arange(0.0, 0.951, 0.01)
_ATRASO = np.arange(0.0, 6.01, 0.25)
_RAMPA = np.arange(1.0, 14.01, 0.25)


def ajustar_curva(pontos: pd.DataFrame, tau_min: float = -4) -> Curva:
    """Ajusta a rampa por mínimos quadrados numa grade, usando τ ≥ tau_min (inclui semanas antes da
    vacinação, onde a proteção deve ser ~0: isso ancora o atraso)."""
    pts = pontos[(pontos["tau"] >= tau_min)].dropna()
    tau, y = pts["tau"].to_numpy(), pts["protecao"].to_numpy()
    R, A, M = np.meshgrid(_RMAX, _ATRASO, _RAMPA, indexing="ij")
    pred = R[..., None] * np.clip((tau[None, None, None, :] - A[..., None]) / M[..., None], 0, 1)
    erro = ((pred - y) ** 2).sum(axis=-1)
    i, j, k = np.unravel_index(erro.argmin(), erro.shape)
    return Curva(float(_RMAX[i]), float(_ATRASO[j]), float(_RAMPA[k]))


def aplicar_antecipacao(ob: pd.DataFrame, curvas: dict, dias: float, grupos=GRUPOS,
                        fim: str = "2021-11-30") -> pd.DataFrame:
    """Tabela longa semana × faixa com óbitos observados, sem vacina e com antecipação de `dias`."""
    linhas = []
    for g in grupos:
        serie = ob.loc["2020-10-01":fim, g]  # começa antes: antecipações longas afetam dez/2020
        tau = (serie.index - CALENDARIO_VACINAL[g]).days / 7
        r_real, r_ant = curvas[g](tau), curvas[g](tau + dias / 7)
        sem_vacina = serie / (1 - r_real)
        linhas.append(pd.DataFrame({
            "semana": serie.index, "faixa": g, "observados": serie.values,
            "sem_vacina": sem_vacina.values, "antecipado": (sem_vacina * (1 - r_ant)).values,
        }))
    return pd.concat(linhas, ignore_index=True)


# --------------------------------------------------------------------------------------------
# Cenário completo (com bootstrap)
# --------------------------------------------------------------------------------------------
# As curvas de proteção NÃO dependem de N (dias de antecipação). Por isso estimamos as curvas (e as
# réplicas de bootstrap) uma vez por controle, e aplicamos qualquer N depois, de forma instantânea.
FIM_PADRAO = "2021-11-30"  # antes da Ômicron: não atribuir à vacina o efeito da variante


@dataclass
class Estimativa:
    controle: str
    fatores: dict
    prevalencia: pd.Series
    pontos: dict                      # proteção observada por faixa (para gráficos)
    curvas: dict
    curvas_boot: list = field(default_factory=list)


def _estimar(ob_br, ob_ctrl):
    rp = razoes_pre(ob_br)
    f = fatores_gama(ob_ctrl)
    p = prevalencia_gama(ob_br, rp, f)
    pontos = {g: protecao_observada(ob_br, g, rp[g], f[g], p) for g in GRUPOS}
    return f, p, pontos, {g: ajustar_curva(pontos[g]) for g in GRUPOS}


def estimar(sivep: pd.DataFrame, controle: str = "Amazonas", n_boot: int = 0, semente: int = 42) -> Estimativa:
    """Estima fatores Gama, prevalência e curvas de proteção. Com n_boot > 0, refaz a estimação com
    contagens reamostradas (Poisson) no Brasil e nos estados-controle, para intervalos de confiança."""
    ob_br = matriz_obitos(sivep)
    ob_ctrl = matriz_obitos(sivep, UFS_CONTROLE[controle])
    f, p, pontos, curvas = _estimar(ob_br, ob_ctrl)
    est = Estimativa(controle, f, p, pontos, curvas)
    rng = np.random.default_rng(semente)
    for _ in range(n_boot):
        b_br = pd.DataFrame(rng.poisson(ob_br.to_numpy()), index=ob_br.index, columns=ob_br.columns)
        b_ct = pd.DataFrame(rng.poisson(ob_ctrl.to_numpy()), index=ob_ctrl.index, columns=ob_ctrl.columns)
        est.curvas_boot.append(_estimar(b_br, b_ct)[3])
    return est


@dataclass
class Resultado:
    estimativa: Estimativa
    dias: int
    grupos: list
    tabela: pd.DataFrame              # semana × faixa: observados, sem_vacina, antecipado
    evitados_antecipacao: float       # óbitos a mais evitados com a antecipação
    evitados_vacina_real: float       # óbitos evitados pela vacinação real (no período)
    boot_antecipacao: np.ndarray
    boot_vacina_real: np.ndarray

    def ic(self, qual: str = "antecipacao", nivel: float = 0.95):
        b = self.boot_antecipacao if qual == "antecipacao" else self.boot_vacina_real
        if b.size == 0:
            return (np.nan, np.nan)
        a = (1 - nivel) / 2
        return tuple(np.quantile(b, [a, 1 - a]))

    def por_faixa(self) -> pd.DataFrame:
        t = self.tabela.groupby("faixa")[["observados", "sem_vacina", "antecipado"]].sum()
        t["evitados pela vacina real"] = t["sem_vacina"] - t["observados"]
        t["evitados a mais com antecipação"] = t["observados"] - t["antecipado"]
        return t.loc[[g for g in GRUPOS if g in t.index]]


def simular(sivep_ou_ob, est: Estimativa, dias: int = 30, grupos=GRUPOS, fim: str = FIM_PADRAO) -> Resultado:
    """Aplica a antecipação de `dias` às curvas estimadas (e às réplicas de bootstrap, se houver)."""
    grupos = [g for g in GRUPOS if g in grupos]
    ob_br = sivep_ou_ob if "faixa" not in getattr(sivep_ou_ob, "columns", []) else matriz_obitos(sivep_ou_ob)
    tab = aplicar_antecipacao(ob_br, est.curvas, dias, grupos, fim)
    # Bootstrap vetorizado (NumPy): mesmas contas de aplicar_antecipacao, sem montar DataFrames
    janela = ob_br.loc["2020-10-01":fim]
    obs = {g: janela[g].to_numpy(dtype=float) for g in grupos}
    tau = {g: ((janela.index - CALENDARIO_VACINAL[g]).days / 7).to_numpy() for g in grupos}
    ant, real = np.zeros(len(est.curvas_boot)), np.zeros(len(est.curvas_boot))
    for i, cb in enumerate(est.curvas_boot):
        for g in grupos:
            sem_vacina = obs[g] / (1 - cb[g](tau[g]))
            ant[i] += (obs[g] - sem_vacina * (1 - cb[g](tau[g] + dias / 7))).sum()
            real[i] += (sem_vacina - obs[g]).sum()
    return Resultado(est, dias, grupos, tab,
                     float((tab["observados"] - tab["antecipado"]).sum()),
                     float((tab["sem_vacina"] - tab["observados"]).sum()),
                     ant, real)


# Cenários do projeto: variam o controle da Gama e as faixas que teriam a vacinação antecipada
CENARIOS = {
    "Conservador": {"controle": "Amazonas", "grupos": ["90+", "80-89", "70-79", "60-69"],
                    "descricao": "fator Gama do Amazonas (o que melhor se ajusta à pré-tendência); antecipação só para 60+"},
    "Moderado": {"controle": "Amazonas", "grupos": GRUPOS,
                 "descricao": "fator Gama do Amazonas; antecipação para todas as faixas de 40+"},
    "Otimista": {"controle": "6 UFs com onda forte", "grupos": GRUPOS,
                 "descricao": "fator Gama dos 6 estados (ajuste mais fraco); antecipação para 40+"},
}
