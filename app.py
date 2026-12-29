from pathlib import Path
import re
import pandas as pd
import numpy as np
import streamlit as st
import networkx as nx
import plotly.graph_objects as go

st.set_page_config(page_title="TRACE Lite | Synapse", page_icon="🔎", layout="wide")

# -------------------- Column detection --------------------
ALIASES = {
    "transaction_id": ["transaction_id", "transactionid", "txn_id", "id", "operation_id", "транзакция", "номер транзакции"],
    "sender": ["sender", "from", "source", "sender_account", "from_account", "account_from", "отправитель", "счет отправителя", "счёт отправителя"],
    "receiver": ["receiver", "to", "target", "receiver_account", "to_account", "account_to", "получатель", "счет получателя", "счёт получателя"],
    "amount": ["amount", "sum", "value", "transaction_amount", "сумма", "сумма перевода"],
    "timestamp": ["timestamp", "datetime", "date_time", "date", "time", "transaction_date", "время", "дата", "дата и время"]
}

def norm(s):
    return re.sub(r"[^a-zа-я0-9]+", "", str(s).lower())

def detect_columns(df):
    normalized = {norm(c): c for c in df.columns}
    found = {}
    for key, names in ALIASES.items():
        for name in names:
            if norm(name) in normalized:
                found[key] = normalized[norm(name)]
                break
    missing = [k for k in ["transaction_id", "sender", "receiver", "amount", "timestamp"] if k not in found]
    return found, missing

def risk_level(score):
    if score >= 70:
        return "Высокий"
    if score >= 40:
        return "Средний"
    return "Низкий"

def time_aware_three_account_cycles(df):
    """
    Собственный признак: транзакция участвует в замкнутой цепочке
    A -> B -> C -> A, где три перевода произошли в пределах 24 часов.
    Это не доказывает мошенничество; это дополнительный сигнал для проверки.
    """
    edges = {}
    for idx, row in df.iterrows():
        if pd.isna(row["_time"]) or not row["_sender"] or not row["_receiver"]:
            continue
        edges.setdefault((row["_sender"], row["_receiver"]), []).append((row["_time"], idx))

    # For each transaction A->B, look for B->C and C->A in the following 24h.
    flagged = set()
    max_window = pd.Timedelta(hours=24)
    outgoing = {}
    for (u, v), items in edges.items():
        outgoing.setdefault(u, []).extend([(v, t, i) for t, i in items])

    for (a, b), ab_items in edges.items():
        b_out = outgoing.get(b, [])
        for t1, i1 in ab_items:
            end = t1 + max_window
            for c, t2, i2 in b_out:
                if c in (a, b) or t2 < t1 or t2 > end:
                    continue
                ca_items = edges.get((c, a), [])
                for t3, i3 in ca_items:
                    if t2 <= t3 <= end:
                        flagged.update([i1, i2, i3])
    return flagged


def detect_suspicious_funds_flows(df, window_minutes=60):
    """
    Detect two time-ordered money-flow patterns:
    1) 3+ consecutive transfers that pass 65%-105% of the prior amount
       within 60 minutes, with at least 2 young intermediary accounts.
    2) One incoming transfer followed by 3+ outgoing transfers to distinct
       recipients within 60 minutes, forwarding 80%-105% of the incoming sum.
    Returns transaction-index sets for each pattern.
    """
    valid = df.dropna(subset=["_time"]).sort_values("_time")
    outgoing = {}
    for idx, row in valid.iterrows():
        outgoing.setdefault(row["_sender"], []).append(idx)

    # Build time-ordered links between transactions: A->B followed by B->C.
    successors = {}
    for idx, row in valid.iterrows():
        candidates = outgoing.get(row["_receiver"], [])
        next_ids = []
        for next_idx in candidates:
            nxt = df.loc[next_idx]
            minutes = (nxt["_time"] - row["_time"]).total_seconds() / 60
            if minutes <= 0:
                continue
            if minutes > window_minutes:
                # outgoing lists are time-sorted
                break
            if row["_amount"] <= 0:
                continue
            ratio = nxt["_amount"] / row["_amount"]
            if 0.65 <= ratio <= 1.05 and nxt["_receiver"] not in (row["_sender"], row["_receiver"]):
                next_ids.append(next_idx)
        successors[idx] = next_ids

    chain_rows = set()

    def walk(path, account_path):
        if len(path) >= 3:
            # Age is attached to the row where an intermediary account sends onward.
            intermediary_ages = [
                df.at[tx_idx, "_account_age_days"]
                for tx_idx in path[1:]
            ]
            young_count = sum(pd.notna(age) and age <= 30 for age in intermediary_ages)
            if young_count >= 2:
                chain_rows.update(path)

        if len(path) >= 5:
            return

        for next_idx in successors.get(path[-1], []):
            next_receiver = df.at[next_idx, "_receiver"]
            if next_idx not in path and next_receiver not in account_path:
                walk(path + [next_idx], account_path + [next_receiver])

    for idx, row in valid.iterrows():
        walk([idx], [row["_sender"], row["_receiver"]])

    # Detect splitting: one incoming payment is dispersed to 3+ distinct accounts.
    split_rows = set()
    for idx, row in valid.iterrows():
        if row["_amount"] <= 0:
            continue
        candidates = []
        for out_idx in outgoing.get(row["_receiver"], []):
            out_row = df.loc[out_idx]
            minutes = (out_row["_time"] - row["_time"]).total_seconds() / 60
            if minutes <= 0:
                continue
            if minutes > window_minutes:
                break
            if out_row["_receiver"] != row["_sender"] and out_row["_amount"] > 0:
                candidates.append(out_idx)

        if len(candidates) < 3:
            continue

        recipients = {df.at[j, "_receiver"] for j in candidates}
        forwarded_total = sum(float(df.at[j, "_amount"]) for j in candidates)
        young_outflows = sum(
            pd.notna(df.at[j, "_account_age_days"]) and df.at[j, "_account_age_days"] <= 30
            for j in candidates
        )

        if (
            len(recipients) >= 3
            and young_outflows >= 2
            and 0.80 * row["_amount"] <= forwarded_total <= 1.05 * row["_amount"]
        ):
            split_rows.add(idx)
            split_rows.update(candidates)

    return chain_rows, split_rows

def analyze(raw, cols):
    df = raw.copy()
    df["_txid"] = df[cols["transaction_id"]].astype(str)
    df["_sender"] = df[cols["sender"]].astype(str).str.strip()
    df["_receiver"] = df[cols["receiver"]].astype(str).str.strip()
    df["_amount"] = pd.to_numeric(df[cols["amount"]], errors="coerce").fillna(0).clip(lower=0)
    df["_time"] = pd.to_datetime(df[cols["timestamp"]], errors="coerce", utc=True)
    df["_score"] = 0
    df["_reasons"] = [[] for _ in range(len(df))]

    def add_signal(mask, points, reason):
        indexes = df.index[mask.fillna(False)]
        df.loc[indexes, "_score"] += points
        for i in indexes:
            if len(df.at[i, "_reasons"]) < 3:
                df.at[i, "_reasons"].append(reason(i))

    # 1) Amount unusually high compared with the sender's typical transfer.
    sender_median = df.groupby("_sender")["_amount"].transform("median")
    sender_count = df.groupby("_sender")["_amount"].transform("count")
    amount_ratio = df["_amount"] / sender_median.replace(0, np.nan)
    add_signal((sender_count >= 3) & (amount_ratio >= 5), 22,
               lambda i: f"Сумма примерно в {amount_ratio.loc[i]:.1f} раза выше медианы отправителя")

    # 2) Night-time transaction (weak signal, never enough by itself).
    hour = df["_time"].dt.hour
    add_signal(hour.isin([0, 1, 2, 3, 4, 5]), 8,
               lambda i: f"Перевод совершён ночью ({df.loc[i, '_time'].strftime('%H:%M')} UTC)")

    # 3) Several outgoing transfers in a short time window.
    df["_rapid_count"] = 0
    valid_times = df.dropna(subset=["_time"]).sort_values("_time")
    for sender, group in valid_times.groupby("_sender"):
        times = group["_time"].tolist()
        ids = group.index.tolist()
        left = 0
        for right in range(len(times)):
            while times[right] - times[left] > pd.Timedelta(minutes=10):
                left += 1
            count = right - left + 1
            if count >= 3:
                df.loc[ids[left:right+1], "_rapid_count"] = count
    add_signal(df["_rapid_count"] >= 3, 12,
               lambda i: f"Не менее 3 исходящих переводов за 10 минут")

    # 4) New account: first observed activity is followed by a large outgoing transfer.
    first_seen = pd.concat([
        df[["_sender", "_time"]].rename(columns={"_sender": "_account"}),
        df[["_receiver", "_time"]].rename(columns={"_receiver": "_account"})
    ]).groupby("_account")["_time"].min()
    df["_first_seen"] = df["_sender"].map(first_seen)
    age_hours = (df["_time"] - df["_first_seen"]).dt.total_seconds() / 3600
    global_median = df["_amount"].median() if len(df) else 0
    add_signal((age_hours <= 24) & (df["_amount"] >= max(global_median * 3, 1)), 12,
               lambda i: "Новый счёт отправляет крупную сумму в первые 24 часа наблюдения")

    # 5) Transit behaviour: account receives money and forwards a similar amount soon after.
    incoming = {}
    for idx, row in df.dropna(subset=["_time"]).iterrows():
        incoming.setdefault(row["_receiver"], []).append((row["_time"], row["_amount"]))
    transit_mask = pd.Series(False, index=df.index)
    transit_reason = {}
    for idx, row in df.dropna(subset=["_time"]).iterrows():
        later = [amt for t, amt in incoming.get(row["_sender"], [])
                 if pd.Timedelta(0) <= row["_time"] - t <= pd.Timedelta(hours=1)]
        if later and any(amt > 0 and row["_amount"] >= 0.8 * amt for amt in later):
            transit_mask.loc[idx] = True
            transit_reason[idx] = "Счёт быстро пересылает дальше почти всю недавно полученную сумму"
    add_signal(transit_mask, 20, lambda i: transit_reason.get(i, "Быстрый транзит средств"))

    # 6) Own feature: a time-bounded 3-account circular route A->B->C->A.
    cycle_rows = time_aware_three_account_cycles(df)
    cycle_mask = pd.Series(df.index.isin(cycle_rows), index=df.index)
    add_signal(cycle_mask, 20, lambda i: "Операция входит в замкнутую цепочку переводов между 3 счетами за 24 часа")

    # 7) Young account + high-volume rapid activity.
    # Uses the organizer's sender_account_age_days field when available.
    age_col = next((c for c in raw.columns
                    if norm(c) in {"senderaccountagedays", "accountagedays", "возрастсчетадни",
                                   "возрастсчётадни"}), None)
    df["_young_burst"] = False
    if age_col is not None:
        account_age = pd.to_numeric(raw[age_col], errors="coerce")
        df["_account_age_days"] = account_age
        valid = df.dropna(subset=["_time"]).sort_values("_time")
        burst_indexes = set()
        for sender, group in valid.groupby("_sender"):
            group = group.sort_values("_time")
            times = group["_time"].tolist()
            ids = group.index.tolist()
            amounts = group["_amount"].tolist()
            left = 0
            for right in range(len(times)):
                while times[right] - times[left] > pd.Timedelta(hours=1):
                    left += 1
                window_amount = sum(amounts[left:right + 1])
                window_count = right - left + 1
                if (window_count >= 3 and window_amount >= max(global_median * 10, 1)):
                    burst_indexes.update(ids[left:right + 1])
        young_mask = account_age <= 30
        burst_mask = pd.Series(df.index.isin(burst_indexes), index=df.index)
        df["_young_burst"] = young_mask.fillna(False) & burst_mask
        add_signal(df["_young_burst"], 30,
                   lambda i: f"Молодой счёт (до 30 дней) отправил 3+ перевода за 1 час на общую сумму не менее 10× медианной суммы")
    else:
        df["_account_age_days"] = np.nan

    # 8) Time-ordered funds-flow patterns (multi-hop pass-through and splitting).
    chain_rows, split_rows = detect_suspicious_funds_flows(df)
    df["_flow_chain"] = df.index.isin(chain_rows)
    df["_flow_split"] = df.index.isin(split_rows)
    flow_rows = chain_rows | split_rows

    # A qualifying multi-transaction pattern is a high-priority review signal.
    # Keep the score floor explicit rather than relying on unrelated additive points.
    for i in flow_rows:
        flow_reason = (
            "Высокоприоритетная цепочка: 3+ последовательных переводов "
            "с близкими суммами и молодыми промежуточными счетами"
            if i in chain_rows else
            "Высокоприоритетное дробление: входящая сумма распределена "
            "на 3+ разных получателей за 60 минут"
        )
        df.at[i, "_score"] = max(int(df.at[i, "_score"]), 75)
        old_reasons = df.at[i, "_reasons"]
        df.at[i, "_reasons"] = [flow_reason] + [
            reason for reason in old_reasons if reason != flow_reason
        ][:2]

    df["_score"] = df["_score"].clip(0, 100).astype(int)
    df["_level"] = df["_score"].map(risk_level)
    df["_explanation"] = df["_reasons"].apply(lambda x: "; ".join(x[:3]) if x else "Сильные сигналы риска не обнаружены")

       # Account risk analysis
    account_scores = {}
    account_levels = {}
    account_reasons = {}

    all_accounts = set(df["_sender"]) | set(df["_receiver"])

    for account in all_accounts:

        related = df[
            (df["_sender"] == account) |
            (df["_receiver"] == account)
        ]

        if len(related) == 0:
            score = 0
            reasons = []
        else:
            scores = related["_score"]

            # Combine maximum and average transaction risk
            score = int(round(
                0.7 * scores.max() +
                0.3 * scores.mean()
            ))

            # Collect explanations from related transactions
            reasons = []

            for items in related["_reasons"]:
                for reason in items:
                    if reason not in reasons:
                        reasons.append(reason)

            reasons = reasons[:3]

        score = max(0, min(100, score))

        account_scores[account] = score
        account_levels[account] = risk_level(score)
        account_reasons[account] = reasons

    return (
        df,
        account_scores,
        cycle_rows,
        account_levels,
        account_reasons
    )

def make_graph(df, focus, hops=2):
    graph = nx.DiGraph()
    for _, row in df.iterrows():
        s, r = row["_sender"], row["_receiver"]
        if not s or not r:
            continue
        graph.add_edge(s, r, weight=float(row["_amount"]), risk=int(row["_score"]))
    if focus not in graph:
        return graph, set()
    undirected = graph.to_undirected()
    nodes = {focus}
    frontier = {focus}
    for _ in range(hops):
        nxt = set()
        for node in frontier:
            nxt.update(undirected.neighbors(node))
        nxt -= nodes
        nodes |= nxt
        frontier = nxt
    return graph.subgraph(nodes).copy(), nodes

def graph_figure(graph, account_scores, focus):
    if len(graph.nodes) == 0:
        return None
    pos = nx.spring_layout(graph, seed=7, k=0.8)
    edge_x, edge_y = [], []
    for u, v in graph.edges():
        x0, y0 = pos[u]; x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]
    edges = go.Scatter(x=edge_x, y=edge_y, mode="lines",
                       line=dict(width=1, color="#82909c"),
                       hoverinfo="none")
    node_x, node_y, colors, sizes, labels, hover = [], [], [], [], [], []
    for node in graph.nodes():
        x, y = pos[node]
        score = account_scores.get(node, 0)
        node_x.append(x); node_y.append(y)
        colors.append("#ef5350" if score >= 70 else "#f5b942" if score >= 40 else "#42b883")
        sizes.append(28 if node == focus else 18)
        labels.append(str(node))
        hover.append(f"Счёт: {node}<br>Риск: {score}/100<br>Уровень: {risk_level(score)}")
    nodes = go.Scatter(x=node_x, y=node_y, mode="markers+text",
                       text=labels, textposition="top center",
                       hovertext=hover, hoverinfo="text",
                       marker=dict(size=sizes, color=colors, line=dict(width=1, color="white")))
    fig = go.Figure(data=[edges, nodes])
    arrows = []   
    
    for u, v in graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]

        arrows.append(dict(
            x=x1,
            y=y1,
            ax=x0,
            ay=y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.3,
            arrowwidth=1.5,
            arrowcolor="#82909c"
        ))
    fig.update_layout(
          showlegend=False,
          margin=dict(l=5, r=5, t=15, b=5),
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(0,0,0,0)",
          xaxis=dict(visible=False),
          yaxis=dict(visible=False),
          height=570,
          annotations=arrows
    ) 
    return fig

# -------------------- Interface --------------------
st.title("🔎 TRACE Lite")
st.caption("Follow the money. Reveal the network. Protect the people. | Synapse")
st.info("TRACE Lite — помощник аналитика. Оценка риска показывает, что стоит проверить, но не доказывает мошенничество.")

uploaded = st.file_uploader("Загрузите CSV с транзакциями", type=["csv"])
if uploaded is None:
    st.markdown("### Как начать")
    st.write("Загрузите CSV организаторов. Приложение проверит колонки, рассчитает риск и построит граф связей.")
    st.stop()

try:
    raw = pd.read_csv(uploaded)
except Exception as exc:
    st.error(f"Не удалось прочитать CSV: {exc}")
    st.stop()

cols, missing = detect_columns(raw)
if missing:
    st.error("Не найдены обязательные колонки: " + ", ".join(missing))
    st.write("Колонки в вашем файле:", list(raw.columns))
    st.write("Нужны поля: ID транзакции, отправитель, получатель, сумма, дата/время.")
    st.stop()

if raw.empty:
    st.error("CSV пустой.")
    st.stop()

df, account_scores, cycle_rows, account_levels, account_reasons = analyze(raw, cols)
total_amount = df["_amount"].sum()
high_count = int((df["_score"] >= 70).sum())
accounts_count = len(set(df["_sender"]) | set(df["_receiver"]))

c1,c2,c3,c4 = st.columns(4)
c1.metric("Транзакции", f"{len(df):,}")
c2.metric("Счета", f"{accounts_count:,}")
c3.metric("Общая сумма", f"{total_amount:,.2f}")
c4.metric("Высокий риск", f"{high_count:,}")

tab_data, tab_risk, tab_graph = st.tabs(["📁 Данные", "⚠️ Риски", "🕸️ Граф"])

with tab_data:
    st.subheader("Загруженные транзакции")
    view = pd.DataFrame({
        "transaction_id": df["_txid"],
        "sender": df["_sender"],
        "receiver": df["_receiver"],
        "amount": df["_amount"],
        "timestamp": df["_time"].astype(str),
        "risk_score": df["_score"],
        "risk_level": df["_level"]
    })

    st.caption(f"Все {len(view):,} транзакции показаны; анализ выполняется по всему файлу.")
    st.dataframe(view, use_container_width=True, hide_index=True)
        "transaction_id": df["_txid"],
        "sender": df["_sender"],
        "receiver": df["_receiver"],
        "amount": df["_amount"],
        "timestamp": df["_time"].astype(str),
        "risk_score": df["_score"],
        "risk_level": df["_level"]
    })
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button("Скачать обработанные данные", view.to_csv(index=False).encode("utf-8-sig"),
                       "transactions_analysis.csv", "text/csv")

with tab_risk:
    st.subheader("Подозрительные операции")
    suspicious = df[df["_score"] >= 70].sort_values("_score", ascending=False)
    st.write(f"Операций с оценкой 70 и выше: **{len(suspicious)}**")
    if suspicious.empty:
        st.warning("По текущим правилам операций с оценкой 70+ не найдено.")
    else:
        risk_view = pd.DataFrame({
            "transaction_id": suspicious["_txid"],
            "sender": suspicious["_sender"],
            "receiver": suspicious["_receiver"],
            "amount": suspicious["_amount"],
            "risk_score": suspicious["_score"],
            "reasons": suspicious["_explanation"]
        })
        st.dataframe(risk_view, use_container_width=True, hide_index=True)
    st.subheader("Оценка счетов")

    accounts = pd.DataFrame([
        {
            "account": a,
            "risk_score": s,
            "risk_level": account_levels.get(a, risk_level(s)),
            "reasons": "; ".join(account_reasons.get(a, [])) or "Нет выраженных сигналов"
        }
        for a, s in account_scores.items()
    ]).sort_values("risk_score", ascending=False)

    st.dataframe(accounts.head(100), use_container_width=True, hide_index=True)

with tab_graph:
    st.subheader("Граф связей между счетами")
    choices = sorted(set(df["_sender"]) | set(df["_receiver"]))
    default = choices[0] if choices else None
    focus = st.selectbox("Выберите счёт для исследования", choices, index=0 if choices else None)
    if focus:
        subgraph, nodes = make_graph(df, focus, hops=2)
        st.caption(f"Показаны выбранный счёт и его соседи на расстоянии до 2 шагов. Узлов: {len(nodes)}.")
        fig = graph_figure(subgraph, account_scores, focus)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        st.caption("Красный — высокий риск; жёлтый — средний; зелёный — низкий. Стрелки показывают направление переводов.")
        # Find and show a simple intermediary path from focus to another account.
        paths = []
        for target in subgraph.nodes:
            if target != focus and nx.has_path(subgraph, focus, target):
                try:
                    p = nx.shortest_path(subgraph, focus, target)
                    if len(p) >= 3:
                        paths.append(p)
                except nx.NetworkXNoPath:
                    pass
        if paths:
            st.write("Пример цепочки посредников: " + " → ".join(paths[0]))
        else:
            st.write("В выбранном фрагменте графа цепочка из двух и более переводов не найдена.")

st.divider()
st.subheader("Экспорт результата для жюри")
results = pd.DataFrame({"transaction_id": df["_txid"], "risk_score": df["_score"]})
csv_bytes = results.to_csv(index=False).encode("utf-8")
if st.button("Сохранить results.csv в корень проекта"):
    Path("results.csv").write_bytes(csv_bytes)
    st.success(f"Сохранён results.csv: {len(results)} строк, ровно 2 колонки.")
st.download_button("Скачать results.csv", csv_bytes, "results.csv", "text/csv")
st.caption("Перед отправкой проверьте: в results.csv ровно 2 колонки — transaction_id,risk_score; строк столько же, сколько транзакций в демо-файле (ожидается 1000).")

with st.expander("Правила риска и собственный признак"):
    st.markdown("""
    **Текущие сигналы (предварительные веса):**
    - Сумма в 5+ раз выше медианы отправителя при наличии минимум 3 операций: +22.
    - Ночное время (00:00–05:59 UTC): +8.
    - 3+ исходящих перевода за 10 минут: +12.
    - Новый счёт отправляет крупную сумму в первые 24 часа наблюдения: +12.
    - Быстрая пересылка почти всей недавно полученной суммы: +20.
    - **Собственный признак:** операция входит в замкнутую цепочку A → B → C → A за 24 часа: +20.
    - **Новая проверка денежного потока:** 3+ последовательных переводов за 60 минут, каждый следующий составляет 65–105% предыдущего, минимум 2 промежуточных счёта имеют возраст до 30 дней: итоговый балл не ниже 75.
    - **Новая проверка дробления:** после входящего перевода за 60 минут деньги уходят на 3+ разных счёта; суммарно уходит 80–105% входящей суммы, минимум 2 исходящих операции связаны со счётом возрастом до 30 дней: итоговый балл не ниже 75.

    Эти два новых правила выявляют структуру движения денег, а не только отдельные операции. Они повышают приоритет проверки, но не доказывают мошенничество. Пороговые значения — эвристики для демонстрационного набора; на реальных данных их нужно калибровать и проверять ложные срабатывания.
    """)
