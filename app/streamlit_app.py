"""Interface do ibov-ranker.  Rodar com:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ibov_ranker import DISCLAIMER
from ibov_ranker.config import ROOT, load_config
from ibov_ranker.features.dataset import to_wide
from ibov_ranker.features.technical import FEATURE_LABELS
from ibov_ranker.insights.explain import explain_portfolio, explain_stock, top_drivers
from ibov_ranker.insights.llm import ollama_available, rewrite_with_llm
from ibov_ranker.portfolio.metrics import analyze, read_positions
from ibov_ranker.reporting import MODEL_LABELS
from ibov_ranker.snapshot import data_dirs

st.set_page_config(page_title="ibov-ranker", page_icon="📈", layout="wide")
cfg = load_config()


@st.cache_data(show_spinner="Carregando dados…")
def load_all():
    raw, art = data_dirs(cfg)
    needed = [raw / "prices.parquet", raw / "macro.parquet",
              art / "ranking_latest.parquet", art / "contrib_latest.parquet"]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        return None
    prices = pd.read_parquet(needed[0])
    macro = pd.read_parquet(needed[1]).set_index("date")
    ranking = pd.read_parquet(needed[2])
    contrib = pd.read_parquet(needed[3])
    close, _, ibov = to_wide(prices)
    metrics_path = ROOT / "reports" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    return close, ibov, macro, ranking, contrib, metrics


data = load_all()
st.title("📈 ibov-ranker")
st.caption("Probabilidade de cada ação da B3 superar o Ibovespa nos próximos 21 pregões · insights de carteira")
st.warning(DISCLAIMER, icon="⚠️")

if data is None:
    st.error("Artefatos não encontrados. Rode primeiro:  `ibov-ranker all`  (baixa dados, treina e pontua).")
    st.stop()

close, ibov, macro, ranking, contrib, metrics = data
as_of = pd.Timestamp(ranking["data"].iloc[0]).date()
sectors = cfg.universe().set_index("ticker")["setor"]
SIGNAL_COLORS = {"Favorável": "#2e9e6b", "Neutro": "#9aa0a6", "Desfavorável": "#d9534f"}

tab_rank, tab_stock, tab_port, tab_model = st.tabs(["🏆 Ranking", "🔎 Ação", "💼 Carteira", "🧪 Modelo"])

# ---------------------------------------------------------------- Ranking
with tab_rank:
    st.subheader(f"Ranking em {as_of:%d/%m/%Y}")
    c1, c2 = st.columns(2)
    setores_sel = c1.multiselect("Setores", sorted(ranking["setor"].unique()))
    sinais_sel = c2.multiselect("Sinal", list(SIGNAL_COLORS))
    view = ranking.copy()
    if setores_sel:
        view = view[view["setor"].isin(setores_sel)]
    if sinais_sel:
        view = view[view["sinal"].isin(sinais_sel)]

    fig = px.bar(view.sort_values("prob"), x="prob", y="ticker", color="sinal", orientation="h",
                 color_discrete_map=SIGNAL_COLORS, height=max(400, 16 * len(view)),
                 labels={"prob": "probabilidade de superar o Ibovespa", "ticker": ""})
    fig.add_vline(x=0.5, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, width="stretch")

    show = view[["rank", "ticker", "setor", "close", "prob", "sinal", "ret_1m", "ret_6m", "mom_12_1", "vol_60d"]]
    st.dataframe(
        show.rename(columns={"close": "preço", "prob": "probabilidade", "ret_1m": "ret. 1m",
                             "ret_6m": "ret. 6m", "mom_12_1": "momentum 12-1", "vol_60d": "vol. 60d"}),
        hide_index=True, width="stretch",
        column_config={
            "probabilidade": st.column_config.ProgressColumn(format="%.3f", min_value=0.3, max_value=0.7),
            "preço": st.column_config.NumberColumn(format="R$ %.2f"),
            **{c: st.column_config.NumberColumn(format="percent") for c in ["ret. 1m", "ret. 6m", "momentum 12-1", "vol. 60d"]},
        },
    )
    st.caption("Sinal: Favorável = 20% com maior probabilidade; Desfavorável = 20% com menor. "
               "As probabilidades ficam próximas de 50% porque o sinal estatístico é fraco — veja a aba Modelo.")

# ---------------------------------------------------------------- Ação
with tab_stock:
    ticker = st.selectbox("Ação", ranking["ticker"].tolist())
    st.markdown(explain_stock(ticker, ranking, contrib))

    row = ranking.set_index("ticker").loc[ticker]
    pos, neg = top_drivers(contrib.loc[ticker], row, k=20)
    drivers = pd.DataFrame(pos + neg).sort_values("contrib")
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = go.Figure(go.Bar(
            x=drivers["contrib"], y=[f"{l} ({v})" for l, v in zip(drivers["label"], drivers["valor"])],
            orientation="h", marker_color=["#2e9e6b" if c > 0 else "#d9534f" for c in drivers["contrib"]]))
        fig.update_layout(title="Contribuição de cada fator (SHAP, log-odds)", height=480, margin=dict(l=10))
        st.plotly_chart(fig, width="stretch")
    with c2:
        s = close[ticker].dropna().iloc[-504:]
        b = ibov.reindex(s.index)
        df = pd.DataFrame({ticker: s / s.iloc[0] * 100, "Ibovespa": b / b.iloc[0] * 100,
                           "Média 200d": (close[ticker].rolling(200).mean().reindex(s.index)) / s.iloc[0] * 100})
        fig = px.line(df, labels={"value": "base 100", "index": "", "variable": ""},
                      title="Últimos 2 anos (base 100)")
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- Carteira
with tab_port:
    st.subheader("Sua carteira")
    st.caption("Os dados ficam só nesta sessão local; nada é enviado para servidores.")
    up = st.file_uploader("CSV com colunas ticker, quantidade, preco_medio", type="csv")
    default = read_positions(up) if up else pd.read_csv(ROOT / "examples" / "carteira_exemplo.csv")
    positions = st.data_editor(default, num_rows="dynamic", width="stretch", key="positions")

    rep = None
    try:
        positions = positions.dropna(subset=["ticker"])
        positions["ticker"] = positions["ticker"].astype(str).str.upper().str.strip()
        rep = analyze(positions, close, ibov, macro["cdi_daily_pct"], sectors)
    except Exception as exc:  # entrada do usuário
        st.error(f"Não foi possível analisar a carteira: {exc}")

with tab_port:
    if rep is not None:
        s = rep.stats
        k = st.columns(6)
        k[0].metric("Valor", f"R$ {s['valor_total']:,.0f}".replace(",", "."), f"{s['resultado_total_pct']:+.1%} vs custo")
        k[1].metric("Retorno 12m", f"{s['retorno_12m']:+.1%}", f"{s['retorno_12m'] - s['ibov_12m']:+.1%} vs Ibov")
        k[2].metric("Volatilidade", f"{s['volatilidade']:.0%}")
        k[3].metric("Sharpe", f"{s['sharpe']:.2f}")
        k[4].metric("Queda máx. 12m", f"{s['max_drawdown']:.0%}")
        k[5].metric("Beta", f"{s['beta']:.2f}")

        summary = explain_portfolio(rep, ranking)
        st.info(summary)
        if ollama_available():
            if st.toggle("Reescrever resumo com LLM local (Ollama)"):
                model_name = st.text_input("Modelo Ollama", "llama3.1:8b")
                with st.spinner("Gerando…"):
                    txt = rewrite_with_llm(summary, rep.alerts, model=model_name)
                if txt:
                    st.success(txt)
                else:
                    st.error("Falha ao chamar o Ollama.")
        else:
            st.caption("Dica: com o Ollama rodando localmente, aparece a opção de resumo por LLM.")

        for a in rep.alerts:
            st.warning(a, icon="🚩")

        pos = rep.positions.merge(ranking[["ticker", "prob", "sinal"]], on="ticker", how="left")
        st.dataframe(pos[["ticker", "setor", "quantidade", "preco_medio", "preco_atual", "valor", "peso",
                          "resultado_pct", "prob", "sinal"]],
                     hide_index=True, width="stretch",
                     column_config={"peso": st.column_config.NumberColumn(format="percent"),
                                    "resultado_pct": st.column_config.NumberColumn("resultado", format="percent"),
                                    "prob": st.column_config.NumberColumn("probabilidade", format="%.3f"),
                                    "valor": st.column_config.NumberColumn(format="R$ %.0f"),
                                    "preco_medio": st.column_config.NumberColumn(format="R$ %.2f"),
                                    "preco_atual": st.column_config.NumberColumn(format="R$ %.2f")})
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(px.line(rep.equity, title="Carteira atual nos últimos 12 meses vs Ibovespa e CDI",
                                    labels={"value": "R$ 1 investido", "index": "", "variable": ""}),
                            width="stretch")
            st.plotly_chart(px.pie(values=rep.sectors.values, names=rep.sectors.index, title="Exposição por setor",
                                   hole=0.45), width="stretch")
        with c2:
            st.plotly_chart(px.imshow(rep.corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                                      title="Correlação dos retornos diários (12m)"), width="stretch")

# ---------------------------------------------------------------- Modelo
with tab_model:
    st.subheader("Como o modelo se saiu")
    if metrics is None:
        st.info("Rode `ibov-ranker train` para gerar as métricas.")
    else:
        cols = ["roc_auc", "f1", "accuracy", "rank_ic_mean", "precision_top20"]
        for key, title in [("cv_mean", "Walk-forward (média dos anos 2016 → holdout)"),
                           ("holdout", f"Holdout (a partir de {metrics['config']['holdout_start']})")]:
            df = pd.DataFrame(metrics[key]).T.reindex(list(MODEL_LABELS))[cols]
            df.index = [MODEL_LABELS[i] for i in df.index]
            st.markdown(f"**{title}**")
            st.dataframe(df.style.format("{:.4f}"), width="stretch")
        fig_dir = cfg.figures_dir
        for name, cap in [("backtest_cv.png", "Backtest fora da amostra"), ("backtest_holdout.png", "Backtest no holdout"),
                          ("cv_por_ano.png", "Métricas por ano"), ("importancia_features.png", "Importância das features")]:
            if (fig_dir / name).exists():
                st.image(str(fig_dir / name), caption=cap)
    st.markdown("""
**Limitações importantes**
- O sinal é fraco: AUC perto de 0,51 e Rank IC perto de 0,01–0,05. Isso é o esperado para dados só de preço em mercado líquido.
- *Survivorship bias*: o universo é a composição **atual** do Ibovespa; empresas que saíram ou quebraram não aparecem, o que infla backtests.
- Backtest com custo fixo de 10 bps por lado, sem impostos, sem impacto de mercado.
- Mudanças de regime (juros, crises) podem invalidar padrões históricos.
""")
