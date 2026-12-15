"""
Gera o artigo "Trinta dias antes" nas duas versões, a partir dos notebooks e da base do SIVEP:

  - artigo_vacinacao_antecipada.odt  : versão para editor de texto (LibreOffice)
  - artigo_vacinacao_antecipada.html : versão para publicação na web (CSS editorial, abertura animada)

Etapas: (1) extrai as figuras já renderizadas dos notebooks 02 e 03; (2) monta o HTML-base com o
texto e converte para ODT com o LibreOffice; (3) calcula os dados da abertura (calendário vacinal e
óbitos semanais de 40+) e (4) gera a versão web.

Uso (a partir da raiz do projeto):
    venv/bin/python src/gerar_artigo.py            # gera ODT e HTML
    venv/bin/python src/gerar_artigo.py --sem-odt  # só o HTML (não precisa do LibreOffice)

Para mudar o TEXTO, edite html_base(); para mudar o VISUAL, edite html_web() (CSS na variável CSS).
Os notebooks precisam estar executados (as figuras vêm das saídas salvas neles).
"""

import argparse
import base64
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import nbformat

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from data_loader import CALENDARIO_VACINAL, carregar_sivep  # noqa: E402

SAIDA_ODT = RAIZ / "artigo_vacinacao_antecipada.odt"
SAIDA_HTML = RAIZ / "artigo_vacinacao_antecipada.html"

# Figura do artigo → (notebook, trecho único do código da célula que a desenha)
FIGURAS = {
    "fig_composicao.png": ("02_vacinacao_mortalidade", "ax.stackplot"),
    "fig_amazonas.png": ("02_vacinacao_mortalidade", "for df_uf, nome, cor in [(am, 'Amazonas'"),
    "fig_contrafactual.png": ("03_modelagem_contrafactual", "semanal = res.tabela.groupby"),
}


def extrair_figuras(destino: Path) -> None:
    for arquivo, (notebook, trecho) in FIGURAS.items():
        nb = nbformat.read(RAIZ / "notebooks" / f"{notebook}.ipynb", as_version=4)
        celulas = [c for c in nb.cells if c.cell_type == "code" and trecho in c.source]
        if len(celulas) != 1:
            raise RuntimeError(f"{arquivo}: esperava 1 célula com {trecho!r} em {notebook}, achei {len(celulas)}")
        imagens = [o["data"]["image/png"] for o in celulas[0].outputs if "image/png" in o.get("data", {})]
        if not imagens:
            raise RuntimeError(f"{arquivo}: a célula não tem gráfico salvo — execute o notebook {notebook}")
        (destino / arquivo).write_bytes(base64.b64decode(imagens[0]))


def dados_abertura() -> dict:
    """Óbitos semanais (40+, Brasil, semana de sintomas) e calendário vacinal, para o gráfico da abertura."""
    s = carregar_sivep()
    br = s[(s["uf"] == "BR") & s["faixa"].isin(["40-59", "60-69", "70-79", "80-89", "90+"])]
    ob = br.groupby("semana")["obitos_sintoma"].sum().loc["2020-12-20":"2021-07-25"]
    return {"semanas": [d.strftime("%Y-%m-%d") for d in ob.index], "obitos": ob.astype(int).tolist(),
            "cal": {k: v.strftime("%Y-%m-%d") for k, v in CALENDARIO_VACINAL.items()}}


def html_base(D: Path) -> str:
    """HTML-base do artigo (texto + figuras embutidas), usado para gerar o ODT."""
    def img(nome, legenda, largura=16):
        b64 = base64.b64encode((D / nome).read_bytes()).decode()
        return (f'<p class="fig"><img src="data:image/png;base64,{b64}" style="width:{largura}cm"></p>'
                f'<p class="legenda">{legenda}</p>')

    html = f"""<!DOCTYPE html>
    <html lang="pt-BR"><head><meta charset="utf-8">
    <title>Trinta dias antes: quantas mortes por COVID-19 a vacinação antecipada teria evitado no Brasil</title>
    <style>
    body {{ font-family: 'Liberation Serif', serif; font-size: 12pt; line-height: 1.5; }}
    h1 {{ font-family: 'Liberation Sans', sans-serif; font-size: 20pt; }}
    h2 {{ font-family: 'Liberation Sans', sans-serif; font-size: 14pt; margin-top: 18pt; }}
    p.sub {{ font-size: 13pt; font-style: italic; color: #444; }}
    p.data {{ font-size: 10pt; color: #666; }}
    p.fig {{ text-align: center; }}
    p.legenda {{ font-size: 9.5pt; color: #555; text-align: center; }}
    table {{ border-collapse: collapse; margin: 8pt auto; }}
    td, th {{ border: 1px solid #999; padding: 3pt 8pt; font-size: 10.5pt; }}
    th {{ background: #e8eef5; }}
    p.box {{ font-size: 10.5pt; background: #f3f3f3; padding: 6pt; }}
    </style></head><body>

    <h1>Trinta dias antes: quantas mortes por COVID-19 a vacinação antecipada teria evitado no Brasil</h1>
    <p class="sub">Uma análise de 680 mil óbitos registrados no SIVEP-Gripe estima entre 31 mil e 45 mil mortes evitáveis entre pessoas com 40 anos ou mais. No caminho, a variante Gama quase distorceu o cálculo.</p>
    <p class="data">Dezembro de 2026</p>

    <p>A vacinação contra a COVID-19 começou no Brasil em 17 de janeiro de 2021, no mesmo dia em que a Anvisa autorizou o uso emergencial das duas primeiras vacinas. Nas semanas seguintes, o país entrou na pior fase da pandemia: a onda da variante Gama, que levou hospitais ao colapso entre março e maio.</p>

    <p>Esta análise faz uma pergunta contrafactual. Se o calendário de vacinação de cada faixa etária tivesse começado 30 dias antes, no mesmo ritmo, quantas pessoas teriam deixado de morrer? A estimativa central é de <b>37,5 mil óbitos a menos entre pessoas com 40 anos ou mais</b>, com intervalo de confiança de 95% entre 33 mil e 43 mil. Somando os cenários mais e menos favoráveis, a faixa vai de 31 mil a 45 mil.</p>

    <p>Chegar a esse número exigiu abandonar duas leituras que pareciam óbvias. A primeira era que a queda da letalidade mostraria o efeito da vacina. A segunda, que a queda da proporção de idosos entre os mortos no início de 2021 seria obra da vacinação. Os dados mostram que as duas leituras exageram, e a segunda exagera muito.</p>

    <h2>A queda que todos viram</h2>

    <p>Os boletins estaduais somam 699 mil óbitos por COVID-19 entre fevereiro de 2020 e fevereiro de 2023. A curva tem três momentos bem marcados. Antes da vacina, o país registrava em média 9,1 óbitos por 100 mil habitantes por mês. No primeiro semestre de 2021, com a Gama, esse número quase triplicou, para 26,5. No segundo semestre, enquanto a parcela da população com esquema vacinal completo subia de 13% para 67%, caiu para 8,0. Na onda Ômicron, ficou em 2,6.</p>

    <p>O contraste entre os picos mostra a mesma coisa de outro ângulo. No auge da Ômicron, o Brasil registrou cerca de 189 mil casos por dia (média de 7 dias), 2,4 vezes o pico da Gama. Os óbitos diários, porém, ficaram em 893, contra 3.111 no pico da Gama. Foram cerca de 40 mortes para cada mil casos registrados no pico da Gama e menos de 5 no da Ômicron.</p>

    <h2>A letalidade não conta a história sozinha</h2>

    <p>A medida mais citada na pandemia era a letalidade: óbitos divididos por casos. Calculada com cuidado, comparando os óbitos de hoje com os casos de três semanas antes (a mediana entre o início dos sintomas e o óbito foi de 16 dias), ela sobe de cerca de 2% no fim de 2020 para perto de 4% no auge da Gama, quando faltavam leitos.</p>

    <p>No segundo semestre de 2021, já com a maioria dos adultos vacinada, a letalidade volta para cerca de 2%, o mesmo patamar do fim de 2020. Só despenca, para cerca de 0,5%, com a chegada da Ômicron em 2022. Quem olhasse apenas esse indicador concluiria que a vacina pouco mudou em 2021.</p>

    <p>A explicação está no denominador. A vacina reduz também o número de casos registrados, e a testagem e a idade média de quem testava positivo mudaram ao longo do tempo. A letalidade mistura tudo isso. Para isolar o efeito da vacina, era preciso outro caminho.</p>

    <h2>A pista dos idosos</h2>

    <p>Os microdados do SIVEP-Gripe trazem a idade de cada paciente hospitalizado com síndrome respiratória grave. Entre fevereiro de 2020 e fevereiro de 2023, foram 680 mil óbitos confirmados por COVID-19, o equivalente a 97% dos óbitos dos boletins no período.</p>

    <p>A vacinação seguiu um calendário por idade. Pelo calendário nacional, as pessoas com 90 anos ou mais começaram em fevereiro de 2021; as de 70 a 79, em março; as de 60 a 69, em abril; e os adultos de 40 a 59, só a partir de junho. Se a vacina funciona, os mais velhos deveriam desaparecer primeiro das estatísticas de óbito. Foi o que aconteceu. Os idosos de 80 anos ou mais eram cerca de 27% dos mortos até janeiro de 2021 e passaram a 12% em abril. No mesmo período, os adultos de 40 a 59 anos chegaram a 44% dos óbitos.</p>

    {img('fig_composicao.png', 'Figura 1. Participação de cada faixa etária nos óbitos por COVID-19, por mês de início dos sintomas (SIVEP-Gripe). A linha branca marca o início da vacinação.')}

    <p>Antes da vacina, morriam cerca de 1,5 idosos com 80 anos ou mais para cada adulto de 40 a 59 anos. Em maio de 2021, eram 0,3. Um cálculo direto, supondo que essa razão teria ficado no nível de 2020 sem a vacina, aponta cerca de 101 mil mortes evitadas entre os maiores de 80 anos só de fevereiro a junho de 2021.</p>

    <p>Há um problema nesse cálculo. A queda da razão começa na semana de 17 de janeiro, antes que a primeira dose dos nonagenários, a partir de 8 de fevereiro, pudesse ter qualquer efeito.</p>

    <h2>A variante que imitou a vacina</h2>

    <p>Manaus oferece um teste natural. A onda da Gama atingiu a cidade em dezembro de 2020 e janeiro de 2021, antes de qualquer vacina. Se a queda da proporção de idosos fosse efeito exclusivo da vacinação, ela não deveria aparecer ali. Apareceu: no Amazonas, a razão entre óbitos de idosos e de adultos caiu para menos da metade do nível de 2020 (fator de 0,47).</p>

    {img('fig_amazonas.png', 'Figura 2. Razão de óbitos entre idosos (80+) e adultos (40–59, à esquerda; 70–79, à direita). Em laranja, o Amazonas; em vermelho escuro, o restante do país. A faixa laranja marca a onda Gama em Manaus, antes da vacina; a linha azul, o início da vacinação dos 90+.', 17)}

    <p>O Amazonas não ficou sozinho. Entre o fim de dezembro de 2020 e o início de fevereiro de 2021, a mesma queda aparece em Roraima (fator de 0,36), Maranhão (0,45), Ceará (0,48) e Acre (0,59). Entre os 27 estados, quanto mais forte foi a onda nesse período, maior foi a queda (correlação de Spearman de −0,67).</p>

    <p>Restava uma explicação alternativa. Em um colapso hospitalar, idosos podem morrer em casa e não entrar nos registros de internação. Para testar essa hipótese, a análise repetiu o cálculo nos picos da primeira onda, em 2020, quando não havia Gama nem vacina. Nesses picos, a razão mudou pouco: mediana de 0,95 entre os estados e mínimo de 0,72. No próprio Amazonas, que viveu colapso e enterros em massa em abril e maio de 2020, o fator ficou em 1,06. O colapso, sozinho, não derruba a razão. A explicação mais consistente com os dados é a própria variante, que atingiu proporcionalmente mais os adultos de meia-idade do que os idosos.</p>

    <p>Descontado o efeito da Gama, a estimativa de mortes evitadas entre os maiores de 80 anos em fevereiro a junho de 2021 cai de 101 mil para algo entre 25 mil, com o Amazonas como referência, e 44 mil, com um grupo de seis estados que tiveram onda forte antes da vacina. Ignorar a variante teria inflado o efeito da vacina nos idosos de duas a quatro vezes.</p>

    <h2>Como se calcula uma morte que não aconteceu</h2>

    <p>O modelo final compara cada faixa etária com outra que ainda não tinha sido vacinada. Para os idosos, a comparação são os adultos de 40 a 59 anos; para estes, os de 20 a 39. Os óbitos esperados sem vacina em uma faixa são a razão anterior à vacina, corrigida pela presença da Gama naquela semana, multiplicada pelos óbitos da faixa de comparação.</p>

    <p>A presença da Gama foi estimada com os próprios dados de mortalidade, sem dados genômicos. As faixas de 60 a 69 e de 70 a 79 anos, antes de serem vacinadas, forneceram duas estimativas independentes. As duas desenham a mesma curva: a variante passa de quase zero em meados de dezembro de 2020 para metade dos casos em 26 de janeiro de 2021 e cerca de 90% no início de março.</p>

    <p>Com isso, mede-se a proteção de cada faixa semana a semana após o início da sua vacinação. Ela chega a uma redução de 47% nos óbitos dos maiores de 90 anos, 53% entre 80 e 89 anos, 62% entre 70 e 79 e 60% entre 60 e 69, em cinco a oito semanas. Os valores ficam abaixo da eficácia individual das vacinas porque medem a faixa inteira, incluindo quem ainda não tinha tomado a segunda dose ou não se vacinou. Nas semanas anteriores à vacinação de cada faixa, a proteção estimada fica perto de zero, como deveria. Esse teste de pré-tendência é o principal sinal de que o modelo descreve bem o período sem vacina.</p>

    <p>O contrafactual desloca cada curva de proteção 30 dias para trás e recalcula os óbitos semana a semana. A incerteza vem de 200 reamostragens das contagens semanais (bootstrap).</p>

    <h2>O resultado</h2>

    <table>
    <tr><th>Cenário</th><th>Premissa</th><th>Óbitos evitados com 30 dias</th><th>IC 95%</th></tr>
    <tr><td>Conservador</td><td>Gama medida pelo Amazonas; antecipação só para 60+</td><td>30,9 mil</td><td>26,9 a 36,1 mil</td></tr>
    <tr><td><b>Moderado</b></td><td>Gama medida pelo Amazonas; antecipação para 40+</td><td><b>37,5 mil</b></td><td>33,3 a 43,0 mil</td></tr>
    <tr><td>Otimista</td><td>Gama medida por seis estados; antecipação para 40+</td><td>44,5 mil</td><td>42,8 a 46,9 mil</td></tr>
    </table>

    {img('fig_contrafactual.png', 'Figura 3. Óbitos semanais por COVID-19 entre pessoas com 40 anos ou mais: estimativa sem vacina (tracejado), vacinação real (vermelho) e vacinação antecipada em 30 dias (azul). A área azul corresponde aos óbitos evitados a mais. Cenário moderado.')}

    <p>O ganho se concentra entre março e maio de 2021, no pico da Gama. As faixas de 70 a 79 e de 60 a 69 anos respondem por cerca de 12 mil e 11 mil dos 37,5 mil óbitos do cenário moderado. Pelo calendário real, essas pessoas foram vacinadas quando a onda já estava no auge; com um mês de antecedência, estariam protegidas antes dele.</p>

    <p>Cada dia de antecipação vale cerca de 1.250 óbitos até 60 dias. Com dois meses de antecedência, seriam cerca de 78 mil. Esse cenário já supõe vacinas aplicadas antes da autorização da Anvisa e é apenas um exercício. Para comparação, o mesmo modelo estima que a vacinação real evitou entre 125 mil e 185 mil óbitos entre pessoas com 40 anos ou mais até novembro de 2021.</p>

    <h2>O que estes números não dizem</h2>

    <p>O modelo supõe que, com o calendário antecipado, haveria doses para manter o mesmo ritmo de aplicação. Se faltassem vacinas, o ganho seria menor.</p>

    <p>Ele também ignora o efeito indireto: vacinar mais cedo reduziria a transmissão e, com ela, os óbitos de quem ainda não estava vacinado. Por isso, as estimativas tendem a ser um piso.</p>

    <p>Só entram óbitos de pacientes hospitalizados registrados no SIVEP-Gripe, que somam 97% dos óbitos dos boletins no período, e só as faixas de 40 anos ou mais, que concentram cerca de 94% das mortes. As datas de início da vacinação por faixa seguem o calendário nacional de forma aproximada, e os estados variaram algumas semanas. O ajuste pela Gama depende de estados usados como controle, e o Amazonas, o mais informativo deles, tem uma série ruidosa fora das ondas. A proteção estimada também não diminui com o tempo dentro do modelo, o que superestima o efeito da vacinação real no fim de 2021, mas pesa pouco na comparação de 30 dias.</p>

    <h2>Uma janela de oito semanas</h2>

    <p>Quase todo o ganho da antecipação vem de um intervalo curto: as semanas entre março e maio de 2021 em que a Gama atingiu o pico e as faixas de 60 a 79 anos ainda esperavam sua vez. É ali que 30 dias fariam diferença.</p>

    <p>O segundo resultado é metodológico. A comparação entre faixas etárias, que parecia a evidência mais limpa do efeito da vacina, carregava o efeito de uma variante que mudou o perfil de idade dos mortos. Sem o teste com estados onde a Gama chegou antes da vacina, a análise teria atribuído à vacinação nos idosos um efeito duas a quatro vezes maior. Cruzar estes resultados com dados de vigilância genômica por estado permitiria medir a chegada da Gama diretamente, em vez de inferi-la da mortalidade.</p>

    <p class="box"><b>Dados e métodos.</b> Fontes públicas: wcota/covid19br (casos, óbitos e doses por estado), Brasil.IO (população), SIVEP-Gripe/OpenDataSUS (hospitalizações e óbitos por idade) e Our World in Data (validação da vacinação). Desenho: diferença-em-diferenças por faixa etária, com fator da variante Gama variável no tempo, curvas de proteção estimadas por faixa e intervalos de confiança por bootstrap paramétrico. A análise completa está em notebooks Jupyter e em um painel interativo em Streamlit, que permite simular antecipações de 15 a 90 dias.</p>

    </body></html>"""
    return html


def html_web(fonte: str, dados: dict) -> str:
    """Versão para publicação: abertura com o calendário deslocado, CSS editorial."""
    corpo = re.search(r"<body>(.*)</body>", fonte, re.S).group(1)
    titulo = re.search(r"<h1>(.*?)</h1>", corpo, re.S).group(1)
    linha_fina = re.search(r'<p class="sub">(.*?)</p>', corpo, re.S).group(1)
    corpo = re.sub(r"<h1>.*?</h1>\s*<p class=\"sub\">.*?</p>\s*<p class=\"data\">.*?</p>", "", corpo, flags=re.S)

    # Figuras: <p class="fig"><img ...></p><p class="legenda">...</p>  →  <figure>…<figcaption>
    def figura(m):
        src = re.search(r'src="([^"]+)"', m.group(1)).group(1)
        legenda = m.group(2)
        num, resto = re.match(r"(Figura \d+\.)\s*(.*)", legenda, re.S).groups()
        alt = resto.split(". ")[0]
        return (f'<figure class="larga"><img src="{src}" alt="{alt}" loading="lazy">'
                f'<figcaption><span class="num">{num}</span> {resto}</figcaption></figure>')
    corpo = re.sub(r'<p class="fig">(.*?)</p>\s*<p class="legenda">(.*?)</p>', figura, corpo, flags=re.S)

    # Tabela de cenários
    corpo = corpo.replace("<table>", '<figure class="larga tabela"><table>')
    corpo = corpo.replace("</table>", "</table><figcaption>Óbitos evitados a mais entre pessoas com 40 anos ou mais "
                          "se a vacinação de cada faixa começasse 30 dias antes. IC 95% por bootstrap (200 réplicas).</figcaption></figure>")
    corpo = re.sub(r"<tr><td><b>Moderado</b></td>", '<tr class="central"><td>Moderado</td>', corpo)
    corpo = re.sub(r"<td><b>(37,5 mil)</b></td>", r"<td>\1</td>", corpo)
    corpo = corpo.replace("<tr><th>Cenário</th><th>Premissa</th><th>Óbitos evitados com 30 dias</th><th>IC 95%</th></tr>",
                          "<thead><tr><th>Cenário</th><th>Premissa</th><th class=\"n\">Óbitos evitados</th><th class=\"n\">IC 95%</th></tr></thead><tbody>")
    corpo = corpo.replace("</table>", "</tbody></table>")
    corpo = re.sub(r"(<tr[^>]*><td>[^<]*</td><td>[^<]*</td>)<td>", r'\1<td class="n">', corpo)
    corpo = re.sub(r'(<td class="n">[^<]*</td>)<td>', r'\1<td class="n">', corpo)

    # Quadro final
    corpo = re.sub(r'<p class="box"><b>Dados e métodos\.</b>(.*?)</p>',
                   r'<aside class="metodos" aria-label="Dados e métodos"><h2>Dados e métodos</h2><p>\1</p></aside>',
                   corpo, flags=re.S)

    # ------------------------------------------------------------------------------------------
    # Abertura: o calendário vacinal deslocado 30 dias, sobre a curva real de óbitos semanais
    # ------------------------------------------------------------------------------------------
    D = lambda s: date.fromisoformat(s)
    INI, FIM = date(2020, 12, 27), date(2021, 7, 18)
    L, R, TOPO, ALT_CURVA = 150, 940, 52, 140          # área de desenho no viewBox 960 × 360
    LINHA0, PASSO = 214, 30
    x = lambda d: L + (d - INI).days / (FIM - INI).days * (R - L)

    semanas = [D(s) for s in dados["semanas"]]
    obitos = dados["obitos"]
    ymax = 24000
    base_y = TOPO + ALT_CURVA
    pts = [(x(s + timedelta(days=3)), base_y - o / ymax * ALT_CURVA) for s, o in zip(semanas, obitos) if INI <= s <= FIM]
    area = f"M{pts[0][0]:.1f},{base_y} " + " ".join(f"L{px:.1f},{py:.1f}" for px, py in pts) + f" L{pts[-1][0]:.1f},{base_y} Z"
    contorno = "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    pico_x, pico_y = max(pts, key=lambda p: -p[1])

    meses = [(date(2021, m, 1), n) for m, n in [(1, "jan"), (2, "fev"), (3, "mar"), (4, "abr"), (5, "mai"), (6, "jun"), (7, "jul")]]
    grade = "".join(f'<line class="grade" x1="{x(d):.1f}" x2="{x(d):.1f}" y1="{TOPO - 6}" y2="{LINHA0 + PASSO * 4 + 16}"/>'
                    f'<text class="mes" x="{x(d) + 4:.1f}" y="{LINHA0 + PASSO * 4 + 34}">{n}</text>' for d, n in meses)

    faixas = [("90+", "90 anos ou mais"), ("80-89", "80 a 89 anos"), ("70-79", "70 a 79 anos"),
              ("60-69", "60 a 69 anos"), ("40-59", "40 a 59 anos")]
    linhas = []
    for i, (k, rotulo) in enumerate(faixas):
        real = D(dados["cal"][k])
        ant = real - timedelta(days=30)
        y = LINHA0 + i * PASSO
        xr, xa = x(real), x(ant)
        linhas.append(f"""
        <g class="faixa" style="--atraso:{0.25 + i * 0.12:.2f}s; --dist:{xr - xa:.1f}px">
          <text class="rotulo" x="{L - 14}" y="{y + 5}" text-anchor="end">{rotulo}</text>
          <line class="trilho" x1="{L}" x2="{R}" y1="{y}" y2="{y}"/>
          <line class="salto" x1="{xa:.1f}" x2="{xr:.1f}" y1="{y}" y2="{y}"/>
          <circle class="real" cx="{xr:.1f}" cy="{y}" r="6"><title>Início real: {real:%d/%m/%Y}</title></circle>
          <g class="antecipa"><circle class="ant" cx="{xa:.1f}" cy="{y}" r="6.5"><title>Início antecipado: {ant:%d/%m/%Y}</title></circle></g>
        </g>""")

    svg = f"""<svg class="calendario" viewBox="0 0 960 380" role="img" aria-labelledby="cal-t cal-d">
      <title id="cal-t">Calendário vacinal de 2021 por faixa etária, real e antecipado em 30 dias</title>
      <desc id="cal-d">Cinco faixas etárias, de 90 anos ou mais a 40 a 59 anos. Cada uma mostra o início real da vacinação, entre fevereiro e junho de 2021, e o mesmo início 30 dias antes. Ao fundo, os óbitos semanais por COVID-19 entre pessoas de 40 anos ou mais, com pico de cerca de 23 mil por semana no início de março de 2021.</desc>
      {grade}
      <path class="area" d="{area}"/>
      <path class="curva" d="{contorno}"/>
      <text class="nota-curva" x="{L + 8}" y="{TOPO + 40}">óbitos semanais por COVID-19,</text>
      <text class="nota-curva" x="{L + 8}" y="{TOPO + 56}">40 anos ou mais (SIVEP-Gripe)</text>
      <line class="guia" x1="{pico_x:.1f}" x2="{pico_x:.1f}" y1="{pico_y - 4:.1f}" y2="{TOPO - 22}"/>
      <text class="nota-curva forte" x="{pico_x + 6:.1f}" y="{TOPO - 26}">pico: 23 mil na semana de 7 de março</text>
      {''.join(linhas)}
    </svg>"""

    legenda_hero = ('<figcaption><span class="chave"><svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="5.5" class="ant"/></svg>'
                    ' início 30 dias antes</span><span class="chave"><svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="5" class="real"/></svg>'
                    ' início real (calendário nacional, datas aproximadas)</span></figcaption>')

    # ------------------------------------------------------------------------------------------
    CSS = r"""
    :root {
      --papel: #F3F5F4;
      --branco: #FFFFFF;
      --tinta: #1C2B34;
      --tinta-suave: #52616A;
      --regra: #D3DADD;
      --vacina: #2F6DA8;
      --obito: #A83434;
      --gama: #D9822B;
      --serifa: "Literata", "Georgia", serif;
      --grotesca: "Archivo", "Arial Narrow", "Helvetica Neue", sans-serif;
      --texto: 36rem;
      --largo: 60rem;
    }
    * { box-sizing: border-box; }
    html { background: var(--papel); color: var(--tinta); -webkit-text-size-adjust: 100%; }
    body { margin: 0; font: 400 1.125rem/1.7 var(--serifa); font-optical-sizing: auto; }

    .pagina { max-width: calc(var(--largo) + 2.5rem); margin: 0 auto; padding: clamp(2.5rem, 6vw, 5rem) 1.25rem 4rem; }
    .pagina > p, .pagina > h2, .pagina > aside { max-width: var(--texto); }

    /* Abertura ------------------------------------------------------------------ */
    .abertura h1 {
      font: 800 clamp(2.4rem, 5.6vw, 4.25rem)/1.02 var(--grotesca);
      font-stretch: 72%;
      letter-spacing: -0.012em;
      max-width: 22ch;
      margin: 0 0 1.25rem;
      text-wrap: balance;
    }
    .abertura .linha-fina {
      font: 400 clamp(1.15rem, 2vw, 1.35rem)/1.5 var(--serifa);
      color: var(--tinta-suave);
      max-width: 38rem;
      margin: 0 0 0.75rem;
    }
    .abertura .data { font: 500 0.875rem/1.4 var(--grotesca); color: var(--tinta-suave); margin: 0 0 2rem; }
    .abertura { margin-bottom: 3rem; }
    .abertura figure { margin: 0; padding: 1.25rem 0 0; border-top: 2px solid var(--tinta); }
    .abertura figcaption { display: flex; flex-wrap: wrap; gap: 0.4rem 1.5rem; font: 400 0.875rem/1.4 var(--grotesca); color: var(--tinta-suave); margin-top: 0.25rem; }
    .chave { display: inline-flex; align-items: center; gap: 0.45rem; }

    .rolagem { overflow-x: auto; overscroll-behavior-x: contain; }
    .calendario { display: block; width: 100%; min-width: 600px; height: auto; overflow: visible; }
    .calendario text { font-family: var(--grotesca); }
    .calendario .grade { stroke: var(--regra); stroke-width: 1; }
    .calendario .mes { font-size: 13px; fill: var(--tinta-suave); }
    .calendario .area { fill: var(--obito); opacity: 0.12; }
    .calendario .curva { fill: none; stroke: var(--obito); stroke-width: 1.6; opacity: 0.7; }
    .calendario .nota-curva { font-size: 12.5px; fill: var(--obito); }
    .calendario .nota-curva.forte { font-weight: 600; }
    .calendario .guia { stroke: var(--obito); stroke-width: 1; opacity: 0.6; }
    .calendario .rotulo { font-size: 15px; font-weight: 600; font-stretch: 85%; fill: var(--tinta); }
    .calendario .trilho { stroke: var(--regra); stroke-width: 1; stroke-dasharray: 2 4; }
    .calendario .salto { stroke: var(--vacina); stroke-width: 3; opacity: 0.35; }
    .real { fill: var(--papel); stroke: var(--tinta); stroke-width: 2; }
    .ant { fill: var(--vacina); }

    /* O único movimento da página: o calendário recua 30 dias ao carregar */
    @media (prefers-reduced-motion: no-preference) {
      .calendario .antecipa { animation: recua 1.1s cubic-bezier(.2,.7,.2,1) var(--atraso) both; }
      .calendario .salto { animation: estica 1.1s cubic-bezier(.2,.7,.2,1) var(--atraso) both; transform-box: fill-box; transform-origin: right center; }
    }
    @keyframes recua { from { transform: translateX(var(--dist)); } to { transform: translateX(0); } }
    @keyframes estica { from { transform: scaleX(0); } to { transform: scaleX(1); } }

    /* Texto corrido ------------------------------------------------------------- */
    .pagina > p { margin-top: 0; margin-bottom: 1.15em; hyphens: auto; }
    .pagina > p:first-of-type { font-size: 1.25rem; line-height: 1.6; }
    .pagina h2 {
      font: 700 1.6rem/1.15 var(--grotesca);
      font-stretch: 80%;
      margin-top: 2.75em;
      margin-bottom: 0.6em;
      text-wrap: balance;
    }
    b, strong { font-weight: 650; }

    /* Figuras e tabela ---------------------------------------------------------- */
    figure.larga { margin: 2.5rem 0 2.75rem; }
    figure.larga img { display: block; width: 100%; height: auto; background: var(--branco); border: 1px solid var(--regra); }
    figure.larga figcaption {
      max-width: var(--texto);
      margin: 0.75rem 0 0;
      font: 400 0.9rem/1.5 var(--grotesca);
      color: var(--tinta-suave);
    }
    figcaption .num { font-weight: 700; color: var(--tinta); }

    .tabela { overflow-x: auto; }
    .tabela table { width: 100%; border-collapse: collapse; font: 400 1rem/1.4 var(--grotesca); font-variant-numeric: tabular-nums lining-nums; }
    .tabela th { text-align: left; font-weight: 600; font-size: 0.875rem; color: var(--tinta-suave); padding: 0 0.9rem 0.6rem 0; border-bottom: 2px solid var(--tinta); }
    .tabela td { padding: 0.75rem 0.9rem 0.75rem 0; border-bottom: 1px solid var(--regra); vertical-align: top; }
    .tabela .n { text-align: right; white-space: nowrap; }
    .tabela td:first-child { font-weight: 600; }
    .tabela tr.central td { background: #E3ECF5; }
    .tabela tr.central td:first-child { box-shadow: inset 3px 0 var(--vacina); padding-left: 0.75rem; }
    .tabela tr.central td:nth-child(3) { font-weight: 700; color: var(--vacina); font-size: 1.125rem; }
    .tabela td:first-child, .tabela th:first-child { padding-left: 0.75rem; }

    /* Dados e métodos ----------------------------------------------------------- */
    .metodos { margin-top: 3.5rem; padding-top: 1.25rem; border-top: 2px solid var(--tinta); font: 400 0.95rem/1.6 var(--grotesca); color: var(--tinta-suave); }
    .metodos h2 { font-size: 1rem; margin: 0 0 0.4rem; color: var(--tinta); }
    .metodos p { margin: 0; }

    :focus-visible { outline: 3px solid var(--vacina); outline-offset: 3px; }

    @media (max-width: 40rem) {
      body { font-size: 1.0625rem; }
      .calendario .rotulo { font-size: 17px; }
      .calendario .mes, .calendario .nota-curva { font-size: 14px; }
      .tabela td:nth-child(2), .tabela th:nth-child(2) { display: none; }
    }
    @media print {
      html { background: #fff; }
      .pagina { padding: 0; }
      figure { break-inside: avoid; }
      .calendario .antecipa, .calendario .salto { animation: none; }
    }
    """

    html = f"""<!DOCTYPE html>
    <html lang="pt-BR">
    <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{titulo}</title>
    <meta name="description" content="{re.sub('<[^>]+>', '', linha_fina)}">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&family=Literata:ital,opsz,wght@0,7..72,400..700;1,7..72,400&display=swap" rel="stylesheet">
    <style>{CSS}</style>
    </head>
    <body>
    <article class="pagina">
      <header class="abertura">
        <h1>{titulo}</h1>
        <p class="linha-fina">{linha_fina}</p>
        <p class="data">Dezembro de 2026</p>
        <figure>
          <div class="rolagem" tabindex="0" aria-label="Calendário vacinal (role para os lados em telas pequenas)">{svg}</div>
          {legenda_hero}
        </figure>
      </header>
    {corpo}
    </article>
    </body>
    </html>"""
    return html


def converter_odt(html_base_path: Path, destino: Path) -> None:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise RuntimeError("LibreOffice (soffice) não encontrado — instale-o ou use --sem-odt")
    subprocess.run([soffice, "--headless", "--convert-to", "odt:writer8", "--outdir", str(html_base_path.parent),
                    str(html_base_path)], check=True, capture_output=True)
    shutil.copy(html_base_path.with_suffix(".odt"), destino)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sem-odt", action="store_true", help="gera só a versão web (HTML)")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        extrair_figuras(tmp)
        base = html_base(tmp)
        (tmp / "artigo.html").write_text(base, encoding="utf-8")
        if not args.sem_odt:
            converter_odt(tmp / "artigo.html", SAIDA_ODT)
            print(f"ODT:  {SAIDA_ODT.relative_to(RAIZ)}")
        SAIDA_HTML.write_text(html_web(base, dados_abertura()), encoding="utf-8")
        print(f"HTML: {SAIDA_HTML.relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
