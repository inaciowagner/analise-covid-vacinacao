# Análise de Dados de COVID-19: Vacinação × Mortalidade ao Longo do Tempo

Este projeto tem como objetivo analisar a evolução e a projeção da mortalidade por COVID-19 no Brasil **antes e depois do início da vacinação**, avaliando o impacto do avanço da imunização nas tendências de óbitos e na taxa de letalidade ao longo do tempo. Ao final, busca-se estimar, por meio de modelagem contrafactual, **quantas mortes poderiam ter sido evitadas** caso a campanha de vacinação tivesse sido antecipada em, pelo menos, **1 mês** (30 dias).

**Dashboard interativo:** em breve no Streamlit Community Cloud.
<!-- Quando o app for publicado, troque a linha acima por:
**Dashboard interativo:** [abrir o app no Streamlit](https://ENDERECO-DO-APP.streamlit.app) -->

---

## Etapas e Ferramentas

1. **Coleta de dados:** baixar as séries históricas de casos, óbitos e vacinação a partir do [Brasil.IO](https://brasil.io/home/) (complementadas, se necessário, pelo OpenDataSUS).
2. **Marcos temporais e epidemiológicos:** levantar as datas de referência da pandemia no Brasil (início dos casos/óbitos, início da vacinação, aplicação da 2ª dose e doses de reforço, além da circulação das principais variantes, como Gama e Ômicron).
3. **Tratamento e cruzamento de indicadores:** limpar os dados, aplicar médias móveis e confrontar o progresso da cobertura vacinal com a série temporal de mortalidade e letalidade.
4. **Análise e modelagem:** desenvolver a exploração, o tratamento estatístico e as simulações em **Python** e **Pandas**, utilizando notebooks **Jupyter (`.ipynb`)** para garantir reprodutibilidade.
5. **Visualização interativa:** construir um painel analítico em **Python** e **Streamlit** (com gráficos interativos em **Plotly**) para apresentar tabelas (*dataframes*), visualizações anotadas e simulações dinâmicas.

---

## Refinamentos Metodológicos

Para evitar distorções comuns em séries epidemiológicas, a análise contemplará:

* **Efeito *Lag* (Defasagem Temporal):** aplicação de um deslocamento (*shift*) de **14 a 28 dias** entre a aplicação das doses e a curva de óbitos, refletindo o tempo necessário para a resposta imunológica e o ciclo clínico da doença.
* **Médias Móveis e Normalização:** uso de **médias móveis de 7 e 14 dias** para suavizar represamentos de registros aos finais de semana, além da normalização das taxas por **100 mil habitantes** para permitir comparações justas entre estados.
* **Estratificação por Doses e Faixa Etária:** distinção entre **1ª dose, esquema vacinal completo (2ª dose/dose única) e doses de reforço**, observando também a queda precoce da mortalidade nos grupos prioritários (como idosos) em relação à população geral.
* **Contexto de Variantes:** sinalização da entrada de variantes de preocupação nos gráficos para diferenciar picos de transmissão (casos) da redução real na gravidade e na **Taxa de Letalidade (CFR)**.

---

## Modelagem do Cenário Contrafactual ("E se...")

Para estimar as vidas que poderiam ter sido salvas com a antecipação do calendário vacinal de forma estatisticamente defensável:

* **Deslocamento da Curva de Redução de Mortalidade:** aplicação da taxa de queda de mortalidade observada após o início real da vacinação sobre o período imediatamente anterior, respeitando a janela de defasagem (*lag*) imunológica.
* **Cenários de Estimativa:** apresentação dos resultados em três faixas (**conservador, moderado e otimista**), acompanhadas das premissas e limitações do modelo.

---

## Recursos Planejados para o Dashboard (Streamlit)

* **Simulador Interativo ("E se..."):** controle deslizante (*slider*) permitindo ao usuário ajustar a quantidade de dias de antecipação da vacinação (ex.: de 15 a 90 dias) e visualizar o recálculo dinâmico das mortes evitadas.
* **Filtros Geográficos e Temporais:** segmentação por **Brasil (geral), Regiões e Estados (UF)**, além de recorte por períodos específicos da pandemia.
* **Gráficos Anotados (Plotly):** linhas do tempo interativas com marcações verticais dos principais eventos (início da imunização, chegada de grandes lotes, início das doses de reforço e surgimento de variantes).
* **Transparência Metodológica:** seção dedicada a explicar as fontes de dados, o tratamento aplicado aos registros e as fórmulas utilizadas nas projeções.

---

## Estrutura Sugerida do Repositório

```text
├── data/
│   ├── raw/            # Dados brutos extraídos do Brasil.IO / OpenDataSUS
│   └── processed/      # Bases tratadas, médias móveis e indicadores cruzados
├── notebooks/
│   ├── 01_eda_limpeza.ipynb
│   └── 02_modelagem_contrafactual.ipynb
├── app.py              # Aplicação principal em Streamlit
├── requirements.txt    # Dependências do dashboard (usadas pelo Streamlit Community Cloud)
├── requirements-dev.txt  # Ambiente completo: dados, notebooks e artigo
└── README.md           # Documentação e objetivos do estudo
```
---

## Como executar

```bash
python -m venv venv && venv/bin/pip install -r requirements-dev.txt

venv/bin/python src/baixar_dados.py    # baixa os dados brutos para data/raw/ (~400 MB; use --sem-sivep para pular os microdados)
venv/bin/python src/data_loader.py     # gera as bases tratadas em data/processed/
venv/bin/streamlit run app.py          # abre o dashboard (a 1ª execução estima o modelo em ~30 s e guarda em cache)
venv/bin/python src/gerar_artigo.py    # gera o artigo em HTML a partir dos notebooks executados
```

Para ver só o dashboard, basta `pip install -r requirements.txt`: as bases tratadas de `data/processed/` já estão no repositório.
No **Streamlit Community Cloud**, aponte para este repositório, branch `main` e arquivo `app.py`. A primeira abertura leva cerca de 30 s,
porque o modelo é estimado e guardado em cache.

Estrutura atual:

```text
├── data/raw/                              # Brasil.IO, wcota, Our World in Data, SIVEP-Gripe (+ MANIFESTO.json)
├── data/processed/                        # bases tratadas e cache das estimativas do modelo
├── notebooks/
│   ├── 02_vacinacao_mortalidade.ipynb     # defasagem, letalidade, faixas etárias e o efeito da variante Gama
│   └── 03_modelagem_contrafactual.ipynb   # curvas de proteção e cenários de antecipação
├── src/
│   ├── baixar_dados.py                    # download com validação e manifesto (SHA-256)
│   ├── data_loader.py                     # limpeza, médias móveis, taxas por 100 mil, agregação do SIVEP
│   ├── counterfactual.py                  # motor do contrafactual (diferença-em-diferenças por faixa etária)
│   └── gerar_artigo.py                    # gera artigo_vacinacao_antecipada.html
├── analise.ipynb                          # EDA inicial (Areia Branca/RN)
└── app.py                                 # dashboard Streamlit + Plotly
```
