"""
Dashboard: COVID-19 no Brasil — Vacinação ❌ Mortalidade e o contrafactual da antecipação.

Rodar (a partir da raiz do projeto):
    venv/bin/streamlit run app.py

Pré-requisito: dados baixados (`venv/bin/python src/baixar_dados.py`). As bases processadas são
geradas automaticamente na primeira execução, se ainda não existirem.
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent / "src"))
import counterfactual as cf  # noqa: E402
from data_loader import (ARQ_SIVEP, CALENDARIO_VACINAL, FAIXAS_ETARIAS, INICIO_VACINACAO,  # noqa: E402
                         REGIOES, carregar_base, carregar_sivep, cfr_defasada)

st.set_page_config(page_title="COVID-19: Vacinação ❌ Mortalidade", layout="wide", page_icon="💉", initial_sidebar_state="expanded")

N_BOOT = 100
FAIXAS = list(FAIXAS_ETARIAS)
COR_OBITOS, COR_VACINA, COR_CASOS, COR_GAMA = "#b33a3a", "#3182bd", "#e08214", "#e08214"
CORES_FAIXA = ["#fde0c5", "#facba6", "#f8b58b", "#f59e72", "#e2725b", "#b33a3a", "#6e1f1f"]
MARCOS = {
    "Início vacinação": "2021-01-17", "Gama predominante": "2021-03-01", "Delta": "2021-08-01",
    "Reforço (idosos)": "2021-09-06", "Ômicron": "2021-12-25",
}
CENARIO_PADRAO, DIAS_PADRAO = "Moderado", 30


# =============================================================================================
# Dados (com cache)
# =============================================================================================
@st.cache_data(show_spinner="Carregando casos, óbitos e vacinação...")
def dados_base():
    return carregar_base()


@st.cache_data(show_spinner="Carregando microdados do SIVEP-Gripe...")
def dados_sivep():
    return carregar_sivep()


@st.cache_resource(show_spinner="Estimando curvas de proteção e bootstrap (só na primeira vez, ~20 s por controle)...")
def estimativa(controle: str):
    """Estimação + bootstrap são lentos: ficam salvos em disco e são refeitos se o SIVEP processado mudar."""
    versao = int(ARQ_SIVEP.stat().st_mtime) if ARQ_SIVEP.exists() else 0
    nome = controle.lower().replace(" ", "_")
    arq = ARQ_SIVEP.parent / f"estimativa_{nome}_boot{N_BOOT}_{versao}.pkl"
    if arq.exists():
        with open(arq, "rb") as f:
            return pickle.load(f)
    est = cf.estimar(dados_sivep(), controle, n_boot=N_BOOT)
    with open(arq, "wb") as f:
        pickle.dump(est, f)
    return est


@st.cache_data
def matriz_br():
    return cf.matriz_obitos(dados_sivep())


@st.cache_data(show_spinner=False, max_entries=500)
def simular_resumo(cenario: str, dias: int):
    """Só os números (centro e IC) — usado na curva de sensibilidade, que pede muitos valores de N."""
    r = simular(cenario, dias)
    return r.evitados_antecipacao, *r.ic()


def simular(cenario_ou_controle: str, dias: int, grupos=None):
    if cenario_ou_controle in cf.CENARIOS:
        c = cf.CENARIOS[cenario_ou_controle]
        return cf.simular(matriz_br(), estimativa(c["controle"]), dias, c["grupos"])
    return cf.simular(matriz_br(), estimativa(cenario_ou_controle), dias, grupos or cf.GRUPOS)


# =============================================================================================
# Utilidades de gráfico
# =============================================================================================
def marcar_datas(fig, datas: dict, row=None, col=None, cor="gray", rotulo=True):
    """Linhas verticais com rótulo (add_vline com datas e anotação falha em algumas versões do Plotly)."""
    for i, (nome, data) in enumerate(datas.items()):
        kw = {} if row is None else {"row": row, "col": col}
        fig.add_vline(x=pd.Timestamp(data).timestamp() * 1000, line_dash="dot", line_color=cor, line_width=1, **kw)
        if rotulo:
            fig.add_annotation(x=pd.Timestamp(data), y=1 - 0.07 * i, yref="paper", text=nome, showarrow=False,
                               xanchor="left", font=dict(size=10, color="dimgray"))


def layout(fig, altura=420, **kw):
    opcoes = dict(height=altura, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                  legend=dict(orientation="h", y=-0.15)) | kw
    fig.update_layout(**opcoes)
    return fig


def fmt(n: float) -> str:
    return f"{n:,.0f}".replace(",", ".")


# =============================================================================================
# Barra lateral
# =============================================================================================
base = dados_base()
st.sidebar.title("Filtros")
nivel = st.sidebar.radio("Recorte geográfico", ["Brasil", "Região", "UF"], horizontal=True)
if nivel == "Brasil":
    local = "Brasil"
elif nivel == "Região":
    local = st.sidebar.selectbox("Região", list(REGIOES))
else:
    ufs_lista = sorted(base.loc[base["nivel"] == "UF", "local"].unique())
    local = st.sidebar.selectbox("UF", ufs_lista, index=ufs_lista.index("SP"))
periodo = st.sidebar.slider("Período", min_value=base["data"].min().date(), max_value=base["data"].max().date(),
                            value=(base["data"].min().date(), base["data"].max().date()), format="MM/YYYY")
st.sidebar.caption("O filtro geográfico vale para as abas *Visão geral* e *Casos, óbitos e letalidade*. "
                   "A análise por idade e o simulador usam o Brasil inteiro (SIVEP-Gripe).")

serie = base[(base["local"] == local)].set_index("data")
serie_p = serie.loc[str(periodo[0]):str(periodo[1])]

st.title("COVID-19 no Brasil: Vacinação ❌ Mortalidade")
st.caption("Fontes: wcota/covid19br, Brasil.IO, SIVEP-Gripe (OpenDataSUS) e Our World in Data · fev/2020–fev/2023")

abas = st.tabs(["Visão geral", "Casos, óbitos e letalidade", "Faixas etárias", "O efeito Gama",
                "Simulador: e se…?", "Metodologia"])

# =============================================================================================
# 1. Visão geral
# =============================================================================================
with abas[0]:
    res_padrao = simular(CENARIO_PADRAO, DIAS_PADRAO)
    lo, hi = res_padrao.ic()
    k = st.columns(4)
    k[0].metric(f"Óbitos no período — {local}", fmt(serie_p["obitos"].sum()))
    k[1].metric("Óbitos por 100 mil hab.", f"{serie_p['obitos'].sum() / serie_p['populacao'].iloc[-1] * 1e5:,.0f}")
    k[2].metric("Esquema vacinal completo (fim do período)", f"{serie_p['completo_pct'].iloc[-1]:.0f}%")
    k[3].metric("Óbitos evitáveis com 30 dias de antecipação (Brasil, 40+)", f"≈ {fmt(round(res_padrao.evitados_antecipacao, -3))}",
                help=f"Cenário moderado, IC 95%: {fmt(lo)} – {fmt(hi)}. Veja a aba Simulador.")

    st.subheader("Principais conclusões")
    st.markdown(f"""
1. **A vacinação derrubou a mortalidade.** De 26,5 óbitos/100 mil por mês em jan–jun/2021 para 8,0 em jul–dez/2021 e 2,6 na Ômicron.
   No pico da Ômicron houve 2,4× mais casos que no pico da Gama, mas 3,5× menos óbitos.
2. **A letalidade agregada (CFR) engana.** No 2º semestre de 2021 ela volta ao nível de 2020 (cerca de 2%) e só desaba com a Ômicron. O efeito aparece com clareza **por faixa etária**.
3. **A variante Gama confunde a análise.** Sozinha, sem vacina, ela já reduzia a participação dos idosos nos óbitos (Amazonas, RR, MA, CE, AC em jan/2021).
   Ignorar isso infla o efeito estimado da vacina nos idosos em 2 a 4 vezes.
4. **Antecipar a vacinação em 30 dias teria evitado cerca de {fmt(round(res_padrao.evitados_antecipacao, -3))} óbitos** entre pessoas de 40+ hospitalizadas
   (IC 95%: {fmt(lo)} – {fmt(hi)}; faixa entre os cenários: cerca de 31 mil a 45 mil), sobretudo em mar–mai/2021, no pico da Gama.
""")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=serie_p.index, y=serie_p["obitos_mm7_100k"], name="Óbitos/100 mil (MM7)",
                             fill="tozeroy", line=dict(color=COR_OBITOS)), secondary_y=False)
    for col, nome, cor in [("dose1_pct", "1ª dose", "#9ecae1"), ("completo_pct", "Esquema completo", COR_VACINA),
                           ("reforco_pct", "Reforço", "#08306b")]:
        fig.add_trace(go.Scatter(x=serie_p.index, y=serie_p[col], name=nome, line=dict(color=cor, width=2)), secondary_y=True)
    fig.update_yaxes(title_text="óbitos diários por 100 mil", secondary_y=False)
    fig.update_yaxes(title_text="% da população", range=[0, 100], secondary_y=True)
    marcar_datas(fig, {k_: v for k_, v in MARCOS.items() if periodo[0] <= pd.Timestamp(v).date() <= periodo[1]})
    st.plotly_chart(layout(fig, 460, title=f"{local}: mortalidade diária e cobertura vacinal"), width="stretch")

# =============================================================================================
# 2. Casos, óbitos e letalidade
# =============================================================================================
with abas[1]:
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=serie_p.index, y=serie_p["casos_mm7"] / serie["casos_mm7"].max(), name="Casos (% do pico)",
                                 line=dict(color=COR_CASOS)))
        fig.add_trace(go.Scatter(x=serie_p.index, y=serie_p["obitos_mm7"] / serie["obitos_mm7"].max(), name="Óbitos (% do pico)",
                                 line=dict(color=COR_OBITOS)))
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(layout(fig, title="Descolamento entre casos e óbitos (MM7, % do pico)"), width="stretch")
    with c2:
        lag = st.radio("Defasagem casos → óbitos (dias)", [14, 21, 28], index=1, horizontal=True,
                       help="A CFR compara óbitos com casos de `lag` dias antes. 21 dias foi o valor estimado no notebook 02.")
        cfr = cfr_defasada(serie.reset_index(), lag=lag).loc[str(periodo[0]):str(periodo[1])]
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=cfr.index, y=cfr, name=f"CFR (lag {lag}d)", line=dict(color="#5b2a86", width=2)))
        fig.add_trace(go.Scatter(x=serie_p.index, y=serie_p["completo_pct"], name="Esquema completo (%)", fill="tozeroy",
                                 line=dict(color=COR_VACINA, width=0), opacity=0.3), secondary_y=True)
        fig.update_yaxes(title_text="CFR (%)", range=[0, 6], secondary_y=False)
        fig.update_yaxes(title_text="% esquema completo", range=[0, 100], secondary_y=True)
        st.plotly_chart(layout(fig, title="Letalidade aparente com defasagem (eixo cortado em 6%)"), width="stretch")
    st.info("**Leitura:** a CFR sobe na onda Gama (colapso hospitalar), volta a cerca de 2% no 2º semestre de 2021, o mesmo nível de 2020, "
            "e só despenca com a Ômicron. Como mistura testagem, variante e idade, ela não isola o efeito da vacina.")

    cortes = [pd.Timestamp("2020-01-01"), INICIO_VACINACAO, pd.Timestamp("2021-07-01"), pd.Timestamp("2021-12-25"), pd.Timestamp("2023-03-01")]
    nomes = ["Pré-vacina", "Vacinação inicial + Gama (jan–jun/21)", "Cobertura crescente + Delta (jul–dez/21)", "Ômicron (dez/21+)"]
    sel = serie.reset_index()
    sel["fase"] = pd.cut(sel["data"], bins=cortes, labels=nomes, right=False)
    res = sel.groupby("fase", observed=True).agg(dias=("data", "size"), casos=("casos", "sum"), obitos=("obitos", "sum"),
                                                 populacao=("populacao", "first"), cobertura_fim=("completo_pct", "last"))
    tabela = pd.DataFrame({
        "Óbitos": res["obitos"].map(fmt),
        "Óbitos/100 mil por mês": (res["obitos"] / res["populacao"] * 1e5 / res["dias"] * 30).round(1),
        "CFR bruta (%)": (res["obitos"] / res["casos"] * 100).round(2),
        "Esquema completo ao fim (%)": res["cobertura_fim"].round(0),
    })
    st.subheader(f"Resumo por fase — {local}")
    st.dataframe(tabela, width="stretch")

# =============================================================================================
# 3. Faixas etárias (SIVEP)
# =============================================================================================
sivep = dados_sivep()
ob = matriz_br()[FAIXAS]
with abas[2]:
    st.markdown("Óbitos por COVID-19 de pacientes hospitalizados (SIVEP-Gripe, cerca de 97% dos óbitos dos boletins), pela semana de início dos sintomas.")
    mensal = ob.resample("MS").sum().loc[:"2023-01"]
    part = mensal.div(mensal.sum(axis=1), axis=0) * 100
    fig = go.Figure()
    for faixa, cor in zip(FAIXAS, CORES_FAIXA):
        fig.add_trace(go.Bar(x=part.index, y=part[faixa], name=faixa, marker_color=cor))
    fig.update_layout(barmode="stack", yaxis_title="% dos óbitos do mês", bargap=0.05)
    marcar_datas(fig, {"Início vacinação": INICIO_VACINACAO}, cor="white")
    st.plotly_chart(layout(fig, 430, title="Participação de cada faixa etária nos óbitos"), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        razao = ((ob["80-89"] + ob["90+"]).rolling(3, center=True).sum() / ob["40-59"].rolling(3, center=True).sum()).loc["2020-04":"2022-12"]
        fig = go.Figure(go.Scatter(x=razao.index, y=razao, line=dict(color="#6e1f1f", width=2), name="80+ ÷ 40–59"))
        fig.add_vrect(x0=CALENDARIO_VACINAL["90+"], x1=CALENDARIO_VACINAL["40-59"], fillcolor=COR_VACINA, opacity=0.08, line_width=0)
        fig.add_annotation(x=CALENDARIO_VACINAL["90+"], y=1, yref="paper", text="80+ vacinados, 40–59 não",
                           showarrow=False, xanchor="left", font=dict(size=10, color="dimgray"))
        fig.add_hrect(y0=1.38, y1=1.74, fillcolor="gray", opacity=0.12, line_width=0)
        st.plotly_chart(layout(fig, title="Razão de óbitos 80+ ÷ 40–59 (MM 3 semanas)"), width="stretch")
    with c2:
        calendario = pd.DataFrame({"Faixa": list(CALENDARIO_VACINAL),
                                   "Início de referência": [d.strftime("%d/%m/%Y") for d in CALENDARIO_VACINAL.values()]})
        st.markdown("**Calendário vacinal por idade**")
        st.dataframe(calendario, hide_index=True, width="stretch")
        st.caption("Data em que cerca de metade da faixa já tinha sido chamada, segundo o cronograma da SES-SP, "
                   "conferida com os Informes Técnicos do PNI. Os estados variaram algumas semanas. "
                   "Crianças de 5 a 11 anos só começaram em janeiro de 2022.")
        st.info("**Leitura:** a razão cai de cerca de 1,5 para cerca de 0,3 na onda Gama e volta a subir quando os 40–59 se vacinam. "
                "Mas a queda **começa antes** de a vacina dos idosos fazer efeito. A aba *O efeito Gama* mostra por quê.")

# =============================================================================================
# 4. O efeito Gama
# =============================================================================================
BASE_2020, JANELA_PRE = ("2020-06-01", "2020-11-28"), ("2020-12-27", "2021-02-07")
ALVO = ["80-89", "90+"]


@st.cache_data
def fatores_por_uf():
    ufs = sivep[sivep["uf"] != "BR"]
    linhas = []
    for uf_, d in ufs.groupby("uf"):
        p = d.pivot_table(index="semana", columns="faixa", values="obitos_sintoma", aggfunc="sum").fillna(0)
        soma = lambda per, fx: p.loc[per[0]:per[1], fx].to_numpy().sum()
        a, b, c, dd = soma(JANELA_PRE, ALVO), soma(JANELA_PRE, ["40-59"]), soma(BASE_2020, ALVO), soma(BASE_2020, ["40-59"])
        f = (a / b) / (c / dd)
        ep = np.sqrt(1 / a + 1 / b + 1 / c + 1 / dd)
        tot = p.sum(axis=1)
        intens = tot.loc[JANELA_PRE[0]:JANELA_PRE[1]].mean() / tot.loc[BASE_2020[0]:BASE_2020[1]].mean()
        serie20 = tot.loc["2020-03-15":"2020-11-28"]
        picos = serie20.nlargest(8).index
        demais = serie20.index.difference(picos)
        plc = (p.loc[picos, ALVO].to_numpy().sum() / p.loc[picos, "40-59"].sum()) / \
              (p.loc[demais, ALVO].to_numpy().sum() / p.loc[demais, "40-59"].sum())
        linhas.append({"uf": uf_, "fator": f, "ic_inf": f * np.exp(-1.96 * ep), "ic_sup": f * np.exp(1.96 * ep),
                       "intensidade": intens, "placebo_1a_onda": plc})
    return pd.DataFrame(linhas).set_index("uf").sort_values("fator")


with abas[3]:
    st.markdown("""
**Pergunta:** a queda da proporção de idosos nos óbitos no início de 2021 foi efeito da vacina ou da **variante Gama**?
Testamos com estados onde a Gama chegou **antes** de qualquer vacina, entre 27/12/2020 e 07/02/2021.
O **fator** compara a razão de óbitos 80+ ÷ 40–59 nessa janela com a de jun–nov/2020. Um fator menor que 1 indica que os idosos foram proporcionalmente menos atingidos.
""")
    fu = fatores_por_uf()
    c1, c2 = st.columns([1.1, 1])
    with c1:
        fig = go.Figure(go.Scatter(
            x=fu["fator"], y=fu.index, mode="markers",
            error_x=dict(type="data", symmetric=False, array=fu["ic_sup"] - fu["fator"], arrayminus=fu["fator"] - fu["ic_inf"], color="#bbb"),
            marker=dict(size=10, color=fu["intensidade"].clip(upper=3), colorscale="Oranges", cmin=0, cmax=3,
                        line=dict(color="#555", width=1), colorbar=dict(title="intensidade<br>da onda")),
            hovertemplate="%{y}: fator %{x:.2f}<extra></extra>"))
        fig.add_vline(x=1, line_color="gray")
        fig.update_xaxes(type="log", title="fator (escala log, IC 95%)")
        st.plotly_chart(layout(fig, 640, title="Razão 80+ ÷ 40–59 antes da vacina, por UF", hovermode="closest"),
                        width="stretch")
    with c2:
        rho = fu[["intensidade", "fator"]].corr(method="spearman").iloc[0, 1]
        fig = go.Figure(go.Scatter(x=fu["intensidade"], y=fu["fator"], mode="markers+text", text=fu.index,
                                   textposition="top right", marker=dict(color=COR_GAMA, size=9, line=dict(color="#555", width=1))))
        fig.update_xaxes(type="log", title="intensidade da onda pré-vacina (× base 2020)")
        fig.update_yaxes(type="log", title="fator 80+ ÷ 40–59")
        fig.add_hline(y=1, line_color="gray")
        st.plotly_chart(layout(fig, 320, title=f"Dose-resposta (Spearman = {rho:.2f})", hovermode="closest"), width="stretch")
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=fu["placebo_1a_onda"], name="picos da 1ª onda (2020, sem Gama)", marker_color="#bbb",
                                   xbins=dict(start=0.2, end=2, size=0.1)))
        fig.add_trace(go.Histogram(x=fu["fator"], name="jan/2021 (Gama, sem vacina)", marker_color=COR_GAMA,
                                   xbins=dict(start=0.2, end=2, size=0.1)))
        fig.update_layout(barmode="group", xaxis_title="fator", yaxis_title="nº de UFs")
        st.plotly_chart(layout(fig, 300, title="Placebo: ondas sem Gama mexem pouco na razão", hovermode="closest"),
                        width="stretch")
    st.success(f"""
**Conclusões:**
- RR, MA, AM, CE e AC tiveram a razão caindo para cerca de 0,4–0,6 **antes da vacina**, e a queda acompanha a intensidade da onda (Spearman = {rho:.2f}).
- Nos picos da 1ª onda (2020, sem Gama), o fator nunca ficou abaixo de cerca de 0,72. **No Amazonas, mesmo com o colapso de abr–mai/2020, ele ficou em cerca de 1,06.**
  Logo, a queda de 2021 é um efeito da **própria variante**, e não do colapso hospitalar.
- Ignorar a Gama faz o efeito da vacina nos idosos parecer 2 a 4 vezes maior. O simulador desconta esse efeito.
""")

# =============================================================================================
# 5. Simulador
# =============================================================================================
with abas[4]:
    st.markdown("Quantos óbitos teriam sido evitados se a vacinação de **cada faixa etária** tivesse começado **N dias antes**, no mesmo ritmo?")
    c1, c2, c3 = st.columns([1.2, 1, 1.4])
    dias = c1.slider("Dias de antecipação", 15, 90, DIAS_PADRAO, step=5)
    cenario = c2.selectbox("Cenário", list(cf.CENARIOS) + ["Personalizado"], index=1)
    if cenario == "Personalizado":
        controle = c3.radio("Controle da Gama", list(cf.UFS_CONTROLE), horizontal=True)
        grupos = c3.multiselect("Faixas com vacinação antecipada", cf.GRUPOS, default=cf.GRUPOS)
        if not grupos:
            st.warning("Escolha ao menos uma faixa."); st.stop()
        r = simular(controle, dias, grupos)
    else:
        c3.caption(f"**{cenario}:** {cf.CENARIOS[cenario]['descricao']}.")
        r = simular(cenario, dias)
    lo, hi = r.ic()
    lo_r, hi_r = r.ic("real")

    k = st.columns(3)
    k[0].metric(f"Óbitos evitados a mais com {dias} dias", fmt(r.evitados_antecipacao), help="Intervalo de confiança de 95% por bootstrap")
    k[0].caption(f"IC 95%: {fmt(lo)} – {fmt(hi)}")
    k[1].metric("Óbitos evitados pela vacinação real (até nov/21)", fmt(r.evitados_vacina_real))
    k[1].caption(f"IC 95%: {fmt(lo_r)} – {fmt(hi_r)} · faixas selecionadas, sem efeito indireto")
    k[2].metric("Redução sobre os óbitos observados", f"{r.evitados_antecipacao / r.tabela['observados'].sum() * 100:.1f}%")
    k[2].caption("faixas selecionadas, out/2020–nov/2021")

    sem = r.tabela.groupby("semana")[["observados", "sem_vacina", "antecipado"]].sum().loc["2020-11-01":"2021-11-30"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sem.index, y=sem["sem_vacina"], name="sem vacina (estimado)", line=dict(color="gray", dash="dash")))
    fig.add_trace(go.Scatter(x=sem.index, y=sem["observados"], name="observado (vacinação real)", line=dict(color=COR_OBITOS, width=2.5)))
    fig.add_trace(go.Scatter(x=sem.index, y=sem["antecipado"], name=f"antecipada em {dias} dias", line=dict(color=COR_VACINA, width=2.5),
                             fill="tonexty", fillcolor="rgba(49,130,189,0.2)"))
    marcar_datas(fig, {f"{g}": CALENDARIO_VACINAL[g] for g in r.grupos})
    fig.update_yaxes(title="óbitos por semana")
    st.plotly_chart(layout(fig, 450, title="Óbitos semanais por COVID-19 nas faixas selecionadas (área azul = óbitos evitados a mais)"),
                    width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        pf = r.por_faixa()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=pf.index, y=pf["evitados pela vacina real"], name="evitados pela vacinação real", marker_color="#9ecae1"))
        fig.add_trace(go.Bar(x=pf.index, y=pf["evitados a mais com antecipação"], name=f"a mais com {dias} dias", marker_color=COR_VACINA))
        fig.update_layout(barmode="group", xaxis_title="faixa etária", yaxis_title="óbitos")
        st.plotly_chart(layout(fig, 380, title="Óbitos evitados por faixa etária", hovermode="closest"), width="stretch")
    with c2:
        grade = np.arange(0, 91, 5)
        fig = go.Figure()
        for nome, cor in zip(cf.CENARIOS, ["#9ecae1", COR_VACINA, "#08306b"]):
            rs = np.array([simular_resumo(nome, int(d)) for d in grade])
            ic = rs[:, 1:]
            fig.add_trace(go.Scatter(x=np.r_[grade, grade[::-1]], y=np.r_[ic[:, 1], ic[::-1, 0]], fill="toself",
                                     fillcolor=cor, opacity=0.15, line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=grade, y=rs[:, 0], name=nome, line=dict(color=cor, width=2)))
        fig.add_vline(x=dias, line_dash="dot", line_color="gray")
        fig.update_layout(xaxis_title="dias de antecipação", yaxis_title="óbitos evitados a mais")
        st.plotly_chart(layout(fig, 380, title="Sensibilidade aos dias de antecipação (faixas: IC 95%)"), width="stretch")

    calendario = pd.DataFrame({
        "Faixa": r.grupos,
        "Início real": [CALENDARIO_VACINAL[g].strftime("%d/%m/%Y") for g in r.grupos],
        "Início antecipado": [(CALENDARIO_VACINAL[g] - pd.Timedelta(days=dias)).strftime("%d/%m/%Y") for g in r.grupos],
        "Proteção máxima estimada": [f"{r.estimativa.curvas[g].rmax:.0%}" for g in r.grupos],
        "Semanas até a proteção máxima": [f"{r.estimativa.curvas[g].atraso + r.estimativa.curvas[g].rampa:.1f}" for g in r.grupos],
    })
    st.dataframe(calendario, hide_index=True, width="stretch")
    if dias > 60:
        st.warning("Com mais de 60 dias, a vacinação começaria antes da aprovação das vacinas pela Anvisa (17/01/2021). "
                   "É um cenário hipotético, que supõe doses disponíveis.")

# =============================================================================================
# Meu portifólio / Landing page
st.html('<br/><p>🌐 Conheça nosso trabalho em <strong><a href="https://inaciowagner.tech" target="_blank" rel="noopener noreferrer">inaciowagner.tech</a></strong> & Perfil no Github <strong><a href="https://github.com/inaciowagner" target="_blank" rel="noopener noreferrer">github.com/inaciowagner</a></strong></p>')
# =============================================================================================

# =============================================================================================
# 6. Metodologia
# =============================================================================================
with abas[5]:
    est = estimativa("Amazonas")
    st.markdown(f"""
### Fontes de dados
| Fonte | Conteúdo | Uso |
|---|---|---|
| wcota/covid19br | casos, óbitos e doses por UF (diário) | visão geral, letalidade, cobertura |
| Brasil.IO | casos e óbitos por município; população (IBGE) | população, validação |
| SIVEP-Gripe (OpenDataSUS) | hospitalizações e óbitos por SRAG, com idade | análise por idade e contrafactual |
| Our World in Data | vacinação nacional | validação |

### Tratamento
- Médias móveis de 7 e 14 dias; taxas por 100 mil habitantes; correções negativas mantidas, e não zeradas, para preservar o total.
- Série cortada em 28/02/2023, quando a coleta do wcota se degrada.
- SIVEP: só COVID-19 confirmada (`CLASSI_FIN = 5`), óbito = `EVOLUCAO = 2`; tipos misturados (`'2'` e `2.0`) convertidos antes de filtrar.

### Modelo contrafactual (diferença-em-diferenças por faixa etária)
1. **Óbitos esperados sem vacina** na faixa *g*: `razão_pré[g] × fator_Gama_g(t) × óbitos da faixa de comparação(t)`,
   com comparação 40–59 para os idosos e 20–39 para 40–59, válida até a faixa de comparação ser vacinada.
2. **Fator Gama variável no tempo:** `1 − p(t)·(1 − f_g)`. `f_g` vem dos estados-controle, e `p(t)` é uma logística estimada pelos próprios dados
   (50% da Gama em {est.prevalencia.attrs['centro']:%d/%m/%Y} com o controle do Amazonas).
3. **Proteção** `R_g(τ) = 1 − observados/esperados`, ajustada por uma rampa `Rmax × clip((τ − atraso)/rampa, 0, 1)`.
   **Teste de pré-tendência:** antes da vacinação da faixa, R ≈ 0 em todas as faixas.
4. **Antecipação de N dias:** `antecipado = observados / (1 − R(τ)) × (1 − R(τ + N/7))`.
5. **Incerteza:** bootstrap paramétrico ({N_BOOT} réplicas, Poisson) das contagens semanais no Brasil e nos estados-controle.

### Cenários
""" + "\n".join(f"- **{n}:** {c['descricao']}." for n, c in cf.CENARIOS.items()) + """

### Premissas e limitações
| Premissa | Se estiver errada |
|---|---|
| Mesmo ritmo de vacinação, só deslocado (haveria doses) | o ganho seria menor |
| Sem efeito indireto (menos transmissão) | o ganho real seria **maior** |
| A proteção não diminui até nov/2021 | superestima o efeito da vacinação real no 2º semestre; pouco efeito na antecipação |
| Só óbitos hospitalizados (SIVEP, ~97% dos boletins) e faixas de 40+ | subestima um pouco |
| Calendário por idade conferido com os informes do PNI e o cronograma de SP; os estados variaram algumas semanas | testado: com as datas de SP, o cenário moderado vai de 37,5 mil para cerca de 34,5 mil (notebook 03, seção 7) |

Detalhes e todos os testes: `notebooks/02_vacinacao_mortalidade.ipynb` e `notebooks/03_modelagem_contrafactual.ipynb`.
""")
