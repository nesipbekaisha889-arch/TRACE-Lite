from pathlib import Path
from io import BytesIO
from itertools import product
import hashlib
import re
import pandas as pd
import numpy as np
import streamlit as st
import networkx as nx
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest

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
            if len(df.at[i, "_reasons"]) < 5:
                df.at[i, "_reasons"].append(reason(i))

    # 1) Amount unusually high compared with the sender's typical transfer.
    sender_median = df.groupby("_sender")["_amount"].transform("median")
    sender_count = df.groupby("_sender")["_amount"].transform("count")
    amount_ratio = df["_amount"] / sender_median.replace(0, np.nan)
    amount_spike_mask = ((sender_count >= 3) & (amount_ratio >= 5)).fillna(False)
    add_signal(amount_spike_mask, 22,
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
    df["_transit_signal"] = transit_mask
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

    # 8) AI anomaly detection (Isolation Forest).
    # The model learns unusual combinations inside the uploaded batch; it does not
    # classify fraud and should be treated as an additional review signal only.
    df["_ai_anomaly"] = False
    df["_ai_score"] = 0
    ai_status = "AI-модель не запускалась"
    if len(df) >= 10:
        try:
            anomaly_mask = pd.Series(False, index=df.index)

            # Also learn account-level behavior. This lets the model recognize a
            # high-activity sender as unusual and carry that signal to its transfers.
            all_accounts = sorted(set(df["_sender"]) | set(df["_receiver"]))
            outgoing_profile = df.groupby("_sender").agg(
                outgoing_count=("_txid", "count"),
                outgoing_total=("_amount", "sum"),
                unique_receivers=("_receiver", "nunique")
            )
            incoming_profile = df.groupby("_receiver").size().rename("incoming_count")
            profiles = pd.DataFrame(index=all_accounts).join(outgoing_profile).join(incoming_profile).fillna(0)
            if "_account_age_days" in df.columns:
                ages = df.groupby("_sender")["_account_age_days"].min()
                profiles["account_age_days"] = ages
            else:
                profiles["account_age_days"] = np.nan
            profiles["account_age_days"] = profiles["account_age_days"].fillna(365)
            profile_features = pd.DataFrame({
                "outgoing_count": profiles["outgoing_count"],
                "log_outgoing_total": np.log1p(profiles["outgoing_total"]),
                "unique_receivers": profiles["unique_receivers"],
                "incoming_count": profiles["incoming_count"],
                "account_age_days": profiles["account_age_days"]
            }).replace([np.inf, -np.inf], np.nan).fillna(0)
            if len(profiles) < 10:
                raise ValueError("для анализа нужно минимум 10 уникальных счетов")
            account_model = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
            account_predictions = account_model.fit_predict(profile_features)
            unusual_accounts = set(profiles.index[(account_predictions == -1) & (profiles["outgoing_count"] >= 2)])
            anomaly_mask |= df["_sender"].isin(unusual_accounts)

            # A capped +20 AI contribution is applied to transfers from accounts
            # whose overall activity profile is unusual.
            if anomaly_mask.any():
                df.loc[anomaly_mask, "_ai_score"] = 20
                df.loc[anomaly_mask, "_ai_anomaly"] = True
                for i in df.index[anomaly_mask]:
                    if len(df.at[i, "_reasons"]) < 5:
                        df.at[i, "_reasons"].append(
                            "AI Isolation Forest: необычная активность транзакции/счёта (+20)"
                        )
                df["_score"] += df["_ai_score"]
            ai_status = (
                f"Isolation Forest: анализ {len(df)} транзакций и {len(profiles)} счетов; "
                f"отмечено аномальных транзакций: {int(anomaly_mask.sum())}"
            )
        except Exception as exc:
            ai_status = f"AI-модель не сработала: {exc}"
    else:
        ai_status = "Для Isolation Forest нужно минимум 10 транзакций в загруженном файле"

    # Combined-signal escalation: strong patterns should not remain Medium
    # merely because several independent indicators are each moderately weighted.
    compound_flow = amount_spike_mask & df["_transit_signal"] & cycle_mask
    compound_burst = (
        amount_spike_mask
        & (df["_rapid_count"] >= 3)
        & df["_ai_anomaly"]
    )
    compound_bonus = np.select(
        [compound_flow, compound_burst],
        [15, 10],
        default=0
    ).astype(int)
    df["_score"] += compound_bonus

    for i in df.index[compound_flow]:
        if len(df.at[i, "_reasons"]) < 5:
            df.at[i, "_reasons"].append(
                "Комбинация сильных сигналов: аномальная сумма + быстрый транзит + замкнутый маршрут (+15)"
            )
    for i in df.index[compound_burst & ~compound_flow]:
        if len(df.at[i, "_reasons"]) < 5:
            df.at[i, "_reasons"].append(
                "Комбинация сигналов: аномальная сумма + серия быстрых переводов + AI anomaly (+10)"
            )

    df["_score"] = df["_score"].clip(0, 100).astype(int)
    df["_level"] = df["_score"].map(risk_level)
    df["_explanation"] = df["_reasons"].apply(lambda x: "; ".join(x[:5]) if x else "Сильные сигналы риска не обнаружены")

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
        account_reasons,
        ai_status
    )

def detect_communities(df):
    """
    Выделяет сообщества связанных счетов алгоритмом Louvain.
    Для устойчивости вес ребра равен числу переводов между двумя счетами,
    а не сумме денег. Если Louvain недоступен, используется greedy modularity.
    """
    graph = nx.Graph()
    for _, row in df.iterrows():
        sender, receiver = str(row["_sender"]), str(row["_receiver"])
        if not sender or not receiver or sender == receiver:
            continue
        if graph.has_edge(sender, receiver):
            graph[sender][receiver]["weight"] += 1
        else:
            graph.add_edge(sender, receiver, weight=1)

    if graph.number_of_nodes() == 0:
        return {}

    try:
        if hasattr(nx.community, "louvain_communities"):
            groups = nx.community.louvain_communities(
                graph, weight="weight", resolution=1.0, seed=42
            )
        else:
            groups = nx.community.greedy_modularity_communities(
                graph, weight="weight"
            )
    except Exception:
        groups = list(nx.connected_components(graph))

    # Stable numbering: largest groups first, then alphabetical by first account.
    groups = sorted(
        [set(group) for group in groups],
        key=lambda group: (-len(group), min(map(str, group)))
    )
    return {
        account: community_id
        for community_id, group in enumerate(groups, start=1)
        for account in group
    }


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



def build_analyst_pdf(account, account_score, account_level, reasons, transactions):
    """Create a concise analyst PDF with explicit limitations and human-review guidance."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4, rightMargin=16*mm, leftMargin=16*mm,
        topMargin=15*mm, bottomMargin=15*mm
    )
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="SmallNote", parent=styles["BodyText"], fontSize=8,
        leading=11, textColor=colors.HexColor("#444444")
    ))
    story = [
        Paragraph("TRACE Lite — справка аналитика", styles["Title"]),
        Spacer(1, 5*mm),
        Paragraph(
            "<b>Важно:</b> это вспомогательная оценка для проверки. "
            "Она не доказывает мошенничество и не принимает решения о блокировке. "
            "Окончательное решение принимает человек.",
            styles["BodyText"]
        ),
        Spacer(1, 4*mm),
        Paragraph(f"<b>Счёт:</b> {escape(str(account))}", styles["BodyText"]),
        Paragraph(
            f"<b>Риск-скор:</b> {int(account_score)}/100 "
            f"({escape(str(account_level))})",
            styles["BodyText"]
        ),
        Spacer(1, 3*mm),
        Paragraph("Объяснение сигналов", styles["Heading2"])
    ]
    if reasons:
        for reason in reasons:
            story.append(Paragraph("• " + escape(str(reason)), styles["BodyText"]))
    else:
        story.append(Paragraph("Выраженные сигналы не обнаружены.", styles["BodyText"]))

    story += [Spacer(1, 4*mm), Paragraph("Связанные транзакции", styles["Heading2"])]
    table_data = [["ID операции", "Отправитель", "Получатель", "Сумма", "Риск"]]
    for _, row in transactions.head(30).iterrows():
        table_data.append([
            str(row["_txid"])[:24], str(row["_sender"])[:20],
            str(row["_receiver"])[:20], f"{float(row['_amount']):,.2f}",
            str(int(row["_score"]))
        ])
    table = Table(table_data, repeatRows=1, colWidths=[32*mm, 35*mm, 35*mm, 30*mm, 18*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263746")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B8C2CC")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F7")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story += [table, Spacer(1, 5*mm), Paragraph("Ограничения и возможные ошибки", styles["Heading2"])]
    limitations = [
        "Крупный перевод может быть законной покупкой, например автомобиля или недвижимости.",
        "Ночное время, частые переводы и молодость счёта сами по себе не доказывают нарушение.",
        "Isolation Forest ищет статистически необычные сочетания признаков и может давать ложные срабатывания или пропуски.",
        "Связи и сообщества в графе показывают структуру переводов, а не сговор.",
        "Результат зависит от полноты, качества и репрезентативности загруженного тестового CSV."
    ]
    for item in limitations:
        story.append(Paragraph("• " + escape(item), styles["BodyText"]))
    story += [
        Spacer(1, 3*mm),
        Paragraph(
            "<b>Принцип справедливости:</b> город и канал перевода не используются "
            "как самостоятельная причина высокого риска. Возраст счёта учитывается "
            "только в сочетании с другими признаками активности.",
            styles["SmallNote"]
        ),
        Spacer(1, 2*mm),
        Paragraph(
            "Демо предназначено только для вымышленных/синтетических данных. "
            "Не загружайте реальные имена, номера карт, ИИН или банковские выгрузки.",
            styles["SmallNote"]
        )
    ]
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# -------------------- Interface --------------------
st.title("🔎 TRACE Lite")
st.caption("Follow the money. Reveal the network. Protect the people. | Synapse")
st.info("TRACE Lite — помощник аналитика. Оценка риска показывает, что стоит проверить, но не доказывает мошенничество.")
st.warning(
    "Демо-режим: загружайте только вымышленные/синтетические данные. "
    "Не используйте реальные имена, номера карт, ИИН или банковские выгрузки. "
    "TRACE Lite не блокирует счета и не определяет виновность."
)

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

df, account_scores, cycle_rows, account_levels, account_reasons, ai_status = analyze(raw, cols)
community_map = detect_communities(df)
if "_ai_anomaly" in df.columns:
    ai_count = int(df["_ai_anomaly"].sum())
    st.caption(f"🤖 AI Anomaly Detection: Isolation Forest отметил {ai_count} необычных транзакций. Это сигнал для проверки, не доказательство мошенничества.")
total_amount = df["_amount"].sum()
high_count = int((df["_score"] >= 70).sum())
accounts_count = len(set(df["_sender"]) | set(df["_receiver"]))

c1,c2,c3,c4 = st.columns(4)
c1.metric("Транзакции", f"{len(df):,}")
c2.metric("Счета", f"{accounts_count:,}")
c3.metric("Общая сумма", f"{total_amount:,.2f}")
c4.metric("Высокий риск", f"{high_count:,}")

tab_data, tab_risk, tab_graph_all, tab_graph_focus, tab_communities, tab_assistant, tab_blockchain, tab_report, tab_quality = st.tabs([
    "📁 Данные", "⚠️ Риски", "🌐 Весь граф", "🔎 Граф расследования",
    "🧩 Сообщества", "🤖 AI-помощник", "⛓️ Blockchain", "📄 Отчёт аналитика", "📊 Метрики качества"
])

with tab_data:
    st.subheader("Все загруженные транзакции")
    st.caption(f"Показаны все {len(df):,} строк; анализ выполнен по всему файлу.")
    view = pd.DataFrame({
        "transaction_id": df["_txid"], "sender": df["_sender"],
        "receiver": df["_receiver"], "amount": df["_amount"],
        "timestamp": df["_time"].astype(str), "risk_score": df["_score"],
        "risk_level": df["_level"], "ai_anomaly": df["_ai_anomaly"],
        "ai_score": df["_ai_score"]
    })
    st.dataframe(view, use_container_width=True, hide_index=True, height=560)
    st.download_button("Скачать обработанные данные", view.to_csv(index=False).encode("utf-8-sig"),
                       "transactions_analysis.csv", "text/csv")

with tab_risk:
    st.subheader("Двухэтапный анализ")
    st.markdown("**Этап 1 — транзакция:** сумма, время, частота, цепочки и AI anomaly signal формируют transaction risk score.  **Этап 2 — счёт:** оценки всех входящих и исходящих операций объединяются в account risk score.")
    stage1, stage2 = st.columns(2)
    stage1.metric("Этап 1 · транзакции High", int((df["_score"] >= 70).sum()))
    stage2.metric("Этап 2 · счета High", sum(v >= 70 for v in account_scores.values()))
    st.divider()
    st.subheader("Подозрительные операции")
    suspicious = df[df["_score"] >= 70].sort_values("_score", ascending=False)
    st.write(f"Операций с оценкой 70 и выше: **{len(suspicious)}**")
    if suspicious.empty:
        st.info("Операции с высоким риском не найдены. Средние и низкие оценки также не гарантируют безопасность.")
    else:
        risk_view = pd.DataFrame({
            "transaction_id": suspicious["_txid"], "sender": suspicious["_sender"],
            "receiver": suspicious["_receiver"], "amount": suspicious["_amount"],
            "risk_score": suspicious["_score"], "reasons": suspicious["_explanation"]
        })
        st.dataframe(risk_view, use_container_width=True, hide_index=True)
        for _, item in suspicious.iterrows():
            with st.expander(f"Операция {item['_txid']} — {int(item['_score'])}/100"):
                for reason in item["_reasons"][:3]: st.write(f"- {reason}")
    st.subheader("Рейтинг счетов")
    accounts = pd.DataFrame([{"account": a, "risk_score": v,
        "risk_level": account_levels.get(a, risk_level(v)),
        "reasons": "; ".join(account_reasons.get(a, [])) or "Нет выраженных сигналов"}
        for a, v in account_scores.items()]).sort_values("risk_score", ascending=False)
    st.dataframe(accounts, use_container_width=True, hide_index=True)

with tab_graph_all:
    st.subheader("Граф всех транзакций")
    st.caption("Отображаются все счета и направления переводов из загруженного CSV.")
    full_graph = nx.DiGraph()
    for _, row in df.iterrows():
        a, b = row["_sender"], row["_receiver"]
        if a and b and a != b:
            if full_graph.has_edge(a, b):
                full_graph[a][b]["weight"] += float(row["_amount"])
                full_graph[a][b]["count"] += 1
                full_graph[a][b]["risk"] = max(full_graph[a][b]["risk"], int(row["_score"]))
            else:
                full_graph.add_edge(a, b, weight=float(row["_amount"]), count=1, risk=int(row["_score"]))
    full_fig = graph_figure(full_graph, account_scores, None)
    if full_fig: st.plotly_chart(full_fig, use_container_width=True)
    st.metric("Узлов / счетов в графе", full_graph.number_of_nodes())
    st.metric("Направленных связей", full_graph.number_of_edges())

with tab_graph_focus:
    st.subheader("Граф расследования выбранного счёта")
    choices = sorted(set(df["_sender"]) | set(df["_receiver"]))
    focus = st.selectbox("Выберите счёт", choices, key="focus_account")
    if focus:
        subgraph, nodes = make_graph(df, focus, hops=2)
        st.caption(f"Счёт и его соседи на расстоянии до 2 шагов. Узлов: {len(nodes)}.")
        fig = graph_figure(subgraph, account_scores, focus)
        if fig: st.plotly_chart(fig, use_container_width=True)
        st.caption("Красный — высокий риск; жёлтый — средний; зелёный — низкий. Стрелки — направление переводов.")
        cid = community_map.get(focus)
        if cid is not None:
            members = sorted(a for a, group_id in community_map.items() if group_id == cid)
            st.info(f"Счёт относится к сообществу №{cid}; участников: {len(members)}.")
        paths = []
        for target in subgraph.nodes:
            if target != focus and nx.has_path(subgraph, focus, target):
                path = nx.shortest_path(subgraph, focus, target)
                if len(path) >= 3: paths.append(path)
        st.write("Пример маршрута: " + " → ".join(paths[0]) if paths else "Маршрут из 2+ переводов не найден.")

with tab_communities:
    st.subheader("Поиск сообществ счетов")
    st.caption("Louvain группирует счета по структуре связей. Сообщество не доказывает сговор или мошенничество.")
    if not community_map:
        st.warning("Недостаточно связей для выделения сообществ.")
    else:
        community_rows = []
        for cid in sorted(set(community_map.values())):
            members = [a for a, group_id in community_map.items() if group_id == cid]
            scores = [account_scores.get(a, 0) for a in members]
            community_rows.append({"community": cid, "accounts": len(members),
                "high_risk_accounts": sum(x >= 70 for x in scores),
                "average_account_risk": round(sum(scores)/len(scores), 1) if scores else 0,
                "members": ", ".join(sorted(map(str, members))[:30])})
        community_table = pd.DataFrame(community_rows).sort_values(["accounts", "average_account_risk"], ascending=[False, False])
        st.metric("Найдено сообществ", len(community_table))
        st.dataframe(community_table, use_container_width=True, hide_index=True)
        st.download_button("Скачать сообщества CSV", community_table.to_csv(index=False).encode("utf-8-sig"), "trace_communities.csv", "text/csv")

with tab_assistant:
    st.subheader("AI Investigation Assistant")
    st.caption("Помощник формирует объяснение на основе сигналов TRACE Lite и Isolation Forest; он не является автономным ИИ-следователем.")
    tx_choices = df["_txid"].astype(str).tolist()
    selected_tx = st.selectbox("Выберите транзакцию для разбора", tx_choices, key="assistant_tx")
    item = df[df["_txid"].astype(str) == selected_tx].iloc[0]
    related = df[(df["_sender"] == item["_sender"]) | (df["_receiver"] == item["_sender"]) | (df["_sender"] == item["_receiver"]) | (df["_receiver"] == item["_receiver"])]
    st.markdown(f"**Операция:** `{selected_tx}` · **Риск:** {int(item['_score'])}/100 ({item['_level']})")
    st.write(f"Маршрут: `{item['_sender']}` → `{item['_receiver']}` · Сумма: {item['_amount']:,.2f}")
    st.write("**Обнаруженные основания:**")
    if item["_reasons"]:
        for reason in item["_reasons"]: st.write(f"- {reason}")
    else: st.write("Явных сигналов в этой операции не обнаружено.")
    st.write(f"**Контекст:** найдено {len(related)} операций, связанных с отправителем или получателем.")
    st.warning("Это объяснимый предварительный анализ синтетических данных. Требуется ручная проверка; оценка не устанавливает факт мошенничества.")

with tab_blockchain:
    st.subheader("Blockchain demo module")
    st.caption("Демонстрационная hash-chain проверка целостности CSV. Это НЕ реальный блокчейн и не подтверждение подлинности банковских операций.")
    ledger = df[["_txid", "_sender", "_receiver", "_amount", "_time"]].copy().sort_values("_txid")
    previous_hash = "0" * 64
    hashes = []
    for _, row in ledger.iterrows():
        payload = "|".join([str(row["_txid"]), str(row["_sender"]), str(row["_receiver"]), str(row["_amount"]), str(row["_time"]), previous_hash])
        current_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        hashes.append(current_hash)
        previous_hash = current_hash
    ledger["previous_hash"] = ["0"*64] + hashes[:-1] if hashes else []
    ledger["block_hash"] = hashes
    st.metric("Демо-блоков", len(ledger))
    st.code(f"Latest block hash: {hashes[-1] if hashes else 'N/A'}")
    st.dataframe(ledger.head(100), use_container_width=True, hide_index=True)
    st.download_button("Скачать demo ledger", ledger.to_csv(index=False).encode("utf-8-sig"), "trace_demo_blockchain.csv", "text/csv")

with tab_report:
    st.subheader("Отчёт для аналитика")
    st.write("Сводка по текущему набору данных и результаты проверки.")
    summary = pd.DataFrame([
        {"Показатель": "Транзакций", "Значение": len(df)},
        {"Показатель": "Счетов", "Значение": accounts_count},
        {"Показатель": "Общая сумма", "Значение": round(total_amount, 2)},
        {"Показатель": "Высокий риск", "Значение": high_count},
        {"Показатель": "Средний риск", "Значение": int((df["_level"] == "Средний").sum())},
        {"Показатель": "Низкий риск", "Значение": int((df["_level"] == "Низкий").sum())},
        {"Показатель": "Сообществ", "Значение": len(set(community_map.values()))}
    ])
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.download_button("Скачать сводный отчёт CSV", summary.to_csv(index=False).encode("utf-8-sig"), "TRACE_analyst_summary.csv", "text/csv")
    report_accounts = pd.DataFrame([{"account": a, "risk_score": v, "risk_level": account_levels.get(a, risk_level(v)), "reasons": "; ".join(account_reasons.get(a, []))} for a, v in account_scores.items()]).sort_values("risk_score", ascending=False)
    if len(report_accounts):
        report_account = st.selectbox("Счёт для PDF отчёта", report_accounts["account"].tolist(), key="report_pdf_account")
        rel = df[(df["_sender"] == report_account) | (df["_receiver"] == report_account)].sort_values("_score", ascending=False)
        pdf_bytes = build_analyst_pdf(report_account, account_scores.get(report_account, 0), account_levels.get(report_account, "Низкий"), account_reasons.get(report_account, []), rel)
        st.download_button("Скачать PDF-отчёт аналитика", pdf_bytes, f"TRACE_report_{report_account}.pdf", "application/pdf")

with tab_quality:
    st.subheader("Метрики качества и состояния данных")
    labeled = any(norm(c) in {"fraudlabel", "isfraud", "groundtruth", "истина", "метка"} for c in raw.columns)
    complete = df[["_txid", "_sender", "_receiver", "_amount", "_time"]].notna().all(axis=1).mean() * 100
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Заполненность ключевых полей", f"{complete:.1f}%")
    q2.metric("Дубликаты ID", int(df["_txid"].duplicated().sum()))
    q3.metric("AI anomalies", int(df["_ai_anomaly"].sum()))
    q4.metric("Риск High", f"{high_count / max(len(df),1) * 100:.1f}%")
    if labeled:
        st.info("В файле найдена колонка меток. Для Precision/Recall/F1 требуется проверить её значения и соответствие правилам разметки.")
    else:
        st.warning("В наборе нет подтверждённых меток мошенничества. Accuracy, Precision, Recall и F1 нельзя честно рассчитать. Здесь показаны только метрики качества данных и аномальности.")
    st.write("Распределение оценок риска")
    st.bar_chart(df["_level"].value_counts())
    st.write("Статус AI-модели:", ai_status)

with st.expander("Технологический стек"):
    st.markdown("""
    - **Python 3.10+** — язык приложения.
    - **pandas + NumPy** — загрузка, очистка и анализ CSV.
    - **scikit-learn (Isolation Forest)** — поиск необычных сочетаний признаков без готовой разметки.
    - **NetworkX** — граф переводов и поиск сообществ Louvain.
    - **Plotly** — интерактивная визуализация графа.
    - **hashlib (SHA-256)** — демонстрационная цепочка хешей для проверки изменений в тестовом ledger.
    - **Streamlit** — интерфейс и загрузка файлов без отдельного frontend/backend.
    - **GitHub + Streamlit Community Cloud** — хранение кода и публикация демо.

    Neo4j, PostgreSQL, FastAPI и Docker не требуются для текущего прототипа.
    """)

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
    - **AI Isolation Forest:** ищет необычные сочетания суммы, времени, частоты, числа получателей и возраста счёта; добавляет +10…+20 только отмеченным аномалиям.

    Isolation Forest обучается на текущем загруженном CSV без готовых меток мошенничества. Это unsupervised anomaly detection, а не доказательство мошенничества. На маленьких или однотипных файлах результат может быть нестабильным; проверяйте ложные срабатывания.

    **Этика и ограничения:** город и канал не используются как самостоятельная причина высокого риска. Возраст счёта влияет только в сочетании с другими признаками активности. Большой законный платёж (например, покупка автомобиля) может выглядеть необычно. Решение о дальнейших действиях всегда принимает человек.
    """)
