import hashlib
import io
from datetime import timedelta
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest

# =============================================================================
# 1. КОНФИГУРАЦИЯ И ЦЕНТРАЛИЗОВАННЫЕ ВЕСА / ПОРОГИ
# =============================================================================
st.set_page_config(
    page_title="TRACE Lite | Synapse",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

CONFIG = {
    # Пороги уровней риска
    "risk_levels": {
        "low_max": 39,
        "medium_max": 69,
    },
    # Веса сигналов (Сигналы 1-8 + Flow Patterns)
    "weights": {
        "unusually_large": 22,      # Сигнал 1
        "night_time": 8,            # Сигнал 2
        "rapid_transfers": 12,      # Сигнал 3
        "new_account_large": 12,    # Сигнал 4
        "rapid_transit": 20,        # Сигнал 5
        "cycle_3": 20,              # Сигнал 6
        "young_high_activity": 30,  # Сигнал 7
        "ai_anomaly_max": 20,       # Сигнал 8 (максимум)
        "multi_hop": 38,            # Алгоритм A
        "splitting": 35,            # Алгоритм B
        "extreme_amount": 22,       # Алгоритм C
        "fan_out_in": 45,           # Алгоритм D
    },
    # Параметры алгоритмов
    "params": {
        "large_min_tx": 3,
        "large_median_mult": 5.0,
        "night_hours_utc": (0, 5),  # 00:00 - 05:59 UTC включительно
        "rapid_window_min": 10,
        "rapid_min_count": 3,
        "new_acc_hours": 24,
        "new_acc_median_mult": 3.0,
        "transit_window_min": 60,
        "transit_min_ratio": 0.80,
        "cycle_window_hours": 24,
        "young_age_days": 30,
        "young_window_min": 60,
        "young_min_count": 3,
        "young_median_mult": 10.0,
        "multihop_window_min": 60,
        "multihop_ratio_min": 0.65,
        "multihop_ratio_max": 1.05,
        "multihop_min_young_interm": 2,
        "split_window_min": 60,
        "split_min_receivers": 3,
        "split_ratio_min": 0.80,
        "split_ratio_max": 1.05,
        "split_min_young_out": 2,
        "ai_random_state": 42,
        "ai_contamination": 0.05,
        "community_seed": 42,
    },
}

COLUMN_ALIASES = {
    "transaction_id": [
        "transaction_id", "tx_id", "id", "trans_id", "номер_операции",
        "id_транзакции", "айди", "транзакция", "id_операции",
    ],
    "sender_account": [
        "sender_account", "sender", "from_account", "from", "source",
        "отправитель", "счет_отправителя", "счёт_отправителя", "откуда",
    ],
    "receiver_account": [
        "receiver_account", "receiver", "to_account", "to", "target",
        "получатель", "счет_получателя", "счёт_получателя", "куда",
    ],
    "amount": [
        "amount", "sum", "value", "total", "сумма", "объем", "объём", "размер",
    ],
    "timestamp": [
        "timestamp", "time", "date", "datetime", "created_at", "tx_time",
        "время", "дата", "дата_и_время", "дата_время", "таймстамп",
    ],
    "channel": ["channel", "method", "type", "канал", "тип", "способ"],
    "city": ["city", "location", "region", "город", "локация", "регион"],
    "sender_account_age_days": [
        "sender_account_age_days", "account_age_days", "age_days", "account_age",
        "возраст_счета", "возраст_счёта", "возраст_счета_дни",
    ],
}

# =============================================================================
# 2. СТИЛИ (DARK MODE, ГРАФИТ, БИРЮЗА, СЕМАНТИЧЕСКИЕ ЦВЕТА)
# =============================================================================
CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0E1117;
        color: #E6EDF3;
    }
    section[data-testid="stSidebar"] {
        background-color: #161B22;
        border-right: 1px solid #30363D;
    }
    div[data-testid="metric-container"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
    }
    div[data-testid="metric-container"] label {
        color: #8B949E !important;
        font-size: 0.85rem !important;
    }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #58A6FF !important;
        font-weight: 700;
    }
    .risk-badge-high {
        background: rgba(248, 81, 73, 0.18);
        color: #FF7B72;
        padding: 3px 8px;
        border-radius: 6px;
        border: 1px solid #F85149;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .risk-badge-med {
        background: rgba(210, 153, 34, 0.18);
        color: #E3B341;
        padding: 3px 8px;
        border-radius: 6px;
        border: 1px solid #D29922;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .risk-badge-low {
        background: rgba(63, 185, 80, 0.18);
        color: #56D364;
        padding: 3px 8px;
        border-radius: 6px;
        border: 1px solid #3FB950;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .disclaimer-box {
        background-color: #161B22;
        border-left: 4px solid #2DD4BF;
        padding: 12px 16px;
        border-radius: 6px;
        margin-bottom: 16px;
        font-size: 0.9rem;
        color: #C9D1D9;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =============================================================================
# 3. УТИЛИТЫ: ВАЛИДАЦИЯ, ХЕШИРОВАНИЕ, ДЕМО-ДАННЫЕ
# =============================================================================
def compute_sha256(data_bytes: bytes) -> str:
    """Вычисляет SHA-256 хеш переданных байтов."""
    return hashlib.sha256(data_bytes).hexdigest()


def normalize_columns(df: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], List[str], Dict[str, str]]:
    """Нормализует имена столбцов через систему aliases (RU/EN)."""
    col_map = {}
    lower_cols = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = alias.lower().replace(" ", "_")
            if key in lower_cols:
                col_map[lower_cols[key]] = canonical
                break

    required = ["transaction_id", "sender_account", "receiver_account", "amount", "timestamp"]
    found_canonical = set(col_map.values())
    missing = [r for r in required if r not in found_canonical]
    if missing:
        return None, missing, col_map

    renamed = df.rename(columns=col_map).copy()
    return renamed, [], col_map


def preprocess_dataframe(raw_bytes: bytes) -> Tuple[Optional[pd.DataFrame], Optional[str], Dict]:
    """Безопасная загрузка и очистка CSV без изменения исходного файла."""
    try:
        if not raw_bytes or len(raw_bytes.strip()) == 0:
            return None, "Загруженный файл пуст.", {}
        try:
            df_raw = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception:
            df_raw = pd.read_csv(io.BytesIO(raw_bytes), sep=";")
    except Exception as exc:
        return None, f"Не удалось прочитать CSV-файл: {exc}", {}

    if df_raw.empty:
        return None, "CSV-файл не содержит строк данных.", {}

    df, missing, col_map = normalize_columns(df_raw)
    if missing:
        return (
            None,
            f"Отсутствуют обязательные колонки: {', '.join(missing)}. "
            "Поддерживаются английские и русские названия.",
            {},
        )

    stats = {"initial_rows": len(df), "dropped_invalid": 0, "duplicate_ids": 0, "col_map": col_map}

    # Сохраняем исходный порядок строк
    df["_orig_idx"] = np.arange(len(df))

    # Строковые идентификаторы
    df["transaction_id"] = df["transaction_id"].astype(str).str.strip()
    df["sender_account"] = df["sender_account"].astype(str).str.strip()
    df["receiver_account"] = df["receiver_account"].astype(str).str.strip()

    # Проверка дубликатов transaction_id (сохраняем, но отмечаем)
    stats["duplicate_ids"] = int(df["transaction_id"].duplicated().sum())

    # Числовое преобразование amount
    df["amount"] = pd.to_numeric(df["amount"].astype(str).str.replace(",", "."), errors="coerce")

    # Даты в UTC
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    # Возраст счёта (опционально)
    if "sender_account_age_days" in df.columns:
        df["sender_account_age_days"] = pd.to_numeric(df["sender_account_age_days"], errors="coerce")
    else:
        df["sender_account_age_days"] = np.nan

    # Проверка валидности обязательных полей и неотрицательности суммы
    valid_mask = (
        df["transaction_id"].ne("")
        & df["transaction_id"].ne("nan")
        & df["sender_account"].ne("")
        & df["sender_account"].ne("nan")
        & df["receiver_account"].ne("")
        & df["receiver_account"].ne("nan")
        & df["amount"].notna()
        & (df["amount"] >= 0)
        & df["timestamp"].notna()
    )

    stats["dropped_invalid"] = int((~valid_mask).sum())
    df_clean = df.loc[valid_mask].copy()
    if df_clean.empty:
        return None, "После проверки типов и фильтрации отрицательных сумм не осталось валидных транзакций.", stats

    # Заполнение опциональных категориальных полей
    if "channel" in df_clean.columns:
        df_clean["channel"] = df_clean["channel"].fillna("Unknown").astype(str)
    if "city" in df_clean.columns:
        df_clean["city"] = df_clean["city"].fillna("Unknown").astype(str)

    return df_clean, None, stats


# =============================================================================
# 4. ДВИЖОК АНАЛИЗА РИСКА, AI И ДЕНЕЖНЫХ ПОТОКОВ
# =============================================================================
def get_risk_level(score: float) -> str:
    if score <= CONFIG["risk_levels"]["low_max"]:
        return "Low Risk"
    if score <= CONFIG["risk_levels"]["medium_max"]:
        return "Medium Risk"
    return "High Risk"


def run_trace_analysis(df: pd.DataFrame) -> Dict:
    """Выполняет полный анализ транзакций, счетов, AI-модели, паттернов, графа и сообществ."""
    p = CONFIG["params"]
    w = CONFIG["weights"]

    work = df.copy().sort_values("timestamp").reset_index(drop=True)
    n = len(work)

    # Хранилища сигналов для защиты от двойного начисления
    # Для каждой строки i: dict {signal_key: (weight, explanation)}
    signals_per_tx: List[Dict[str, Tuple[float, str]]] = [{} for _ in range(n)]

    def add_signal(idx: int, key: str, weight: float, reason: str):
        if key not in signals_per_tx[idx]:
            signals_per_tx[idx][key] = (float(weight), reason)

    global_median = float(work["amount"].median()) if n > 0 else 0.0

    # Индекс возраста счёта (только известные значения)
    known_age: Dict[str, float] = {}
    age_data = work.dropna(subset=["sender_account_age_days"])
    for _, row in age_data.iterrows():
        account = row["sender_account"]
        age = float(row["sender_account_age_days"])
        if account not in known_age:
            known_age[account] = age
        else:
            known_age[account] = min(known_age[account], age)

    # --- Сигнал 1: Необычно большая сумма ---
    sender_counts = work.groupby("sender_account")["amount"].transform("count")
    sender_medians = work.groupby("sender_account")["amount"].transform("median")
    s1_mask = (sender_counts >= p["large_min_tx"]) & (work["amount"] >= sender_medians * p["large_median_mult"]) & (sender_medians > 0)
    for idx in work.index[s1_mask]:
        add_signal(
            idx, "unusually_large", w["unusually_large"],
            "Сумма значительно превышает обычный размер переводов отправителя.",
        )

    # --- Дополнительный сигнал: Экстремально крупная транзакция ---
    extreme_threshold = float(work["amount"].quantile(0.99))

    if extreme_threshold > 0:
        extreme_mask = work["amount"] >= extreme_threshold

        for idx in work.index[extreme_mask]:
            add_signal(
                idx,
                "extreme_amount",
                w["extreme_amount"],
                f"Сумма превышает или равна 99-му перцентилю "
                f"датасета ({extreme_threshold:,.2f}). "
                "Требуется ручная проверка."
            )


    # --- Сигнал 2: Ночное время (00:00 - 05:59 UTC) ---
    hours = work["timestamp"].dt.hour
    s2_mask = (hours >= p["night_hours_utc"][0]) & (hours <= p["night_hours_utc"][1])
    for idx in work.index[s2_mask]:
        add_signal(idx, "night_time", w["night_time"], "Перевод совершен в ночное время.")

    # --- Сигнал 3: Быстрые переводы (скользящее окно 10 мин, >= 3 исходящих) ---
    rapid_win = timedelta(minutes=p["rapid_window_min"])
    for _, grp in work.groupby("sender_account", sort=False):
        idxs = grp.index.to_list()
        if len(idxs) < p["rapid_min_count"]:
            continue
        left = 0
        for right in range(len(idxs)):
            while grp["timestamp"].iloc[right] - grp["timestamp"].iloc[left] > rapid_win:
                left += 1
            if (right - left + 1) >= p["rapid_min_count"]:
                for k in range(left, right + 1):
                    add_signal(
                        idxs[k], "rapid_transfers", w["rapid_transfers"],
                        "Обнаружено 3 или более исходящих переводов за 10 минут.",
                    )

    # --- Сигнал 4: Реально молодой счёт (возраст <= 30 дней) ---
    first_seen = pd.concat([
        work[["sender_account", "timestamp"]].rename(
            columns={"sender_account": "acc"}
        ),
        work[["receiver_account", "timestamp"]].rename(
            columns={"receiver_account": "acc"}
        ),
    ]).groupby("acc")["timestamp"].min()

    new_acc_win = timedelta(hours=p["new_acc_hours"])

    for idx, row in work.iterrows():
        account = row["sender_account"]
        age = known_age.get(account, np.nan)

        # Неизвестный возраст или старый счёт — не новый
        if pd.isna(age) or age > p["young_age_days"]:
            continue

        first_seen_time = first_seen.get(account)

        if first_seen_time is None:
            continue

        # Проверяем первые 24 часа наблюдения,
        # но только для действительно молодых счетов
        if (
            timedelta(0) <= row["timestamp"] - first_seen_time
            <= new_acc_win
            and global_median > 0
            and row["amount"] >= global_median * p["new_acc_median_mult"]
        ):
            add_signal(
                idx,
                "new_account_large",
                w["new_account_large"],
                f"Молодой счёт (возраст {age:.0f} дней) "
                "отправляет крупную сумму в первые 24 часа наблюдения."
            )


    # --- Сигнал 5: Быстрый транзит средств (FIFO без повторного использования) ---
    transit_win = timedelta(minutes=p["transit_window_min"])
    incoming_by_acc: Dict[str, List[Tuple[pd.Timestamp, float, int]]] = {}
    for idx, row in work.iterrows():
        incoming_by_acc.setdefault(row["receiver_account"], []).append(
            (row["timestamp"], float(row["amount"]), idx)
        )
    used_incoming_idx = set()
    for acc, out_grp in work.groupby("sender_account", sort=False):
        in_list = incoming_by_acc.get(acc, [])
        if not in_list:
            continue
        in_ptr = 0
        for out_idx, out_row in out_grp.iterrows():
            t_out = out_row["timestamp"]
            amt_out = float(out_row["amount"])
            while in_ptr < len(in_list) and (t_out - in_list[in_ptr][0]) > transit_win:
                in_ptr += 1
            for j in range(in_ptr, len(in_list)):
                t_in, amt_in, in_idx = in_list[j]
                if t_in > t_out:
                    break
                if in_idx in used_incoming_idx:
                    continue
                if amt_in > 0 and amt_out >= amt_in * p["transit_min_ratio"]:
                    used_incoming_idx.add(in_idx)
                    add_signal(
                        out_idx, "rapid_transit", w["rapid_transit"],
                        "Счёт быстро пересылает дальше почти всю недавно полученную сумму.",
                    )
                    break

    # --- Сигнал 6: Цикл A -> B -> C -> A за 24 часа ---
    cycle_win = timedelta(hours=p["cycle_window_hours"])
    edges_by_sender: Dict[str, List[Tuple[pd.Timestamp, str, int]]] = {}
    for idx, row in work.iterrows():
        edges_by_sender.setdefault(row["sender_account"], []).append(
            (row["timestamp"], row["receiver_account"], idx)
        )
    detected_cycles = []
    for a, e1_list in edges_by_sender.items():
        for t1, b, i1 in e1_list:
            if b == a:
                continue
            for t2, c, i2 in edges_by_sender.get(b, []):
                if t2 < t1 or (t2 - t1) > cycle_win or c in (a, b):
                    continue
                for t3, d, i3 in edges_by_sender.get(c, []):
                    if d == a and t3 >= t2 and (t3 - t1) <= cycle_win:
                        reason_cyc = "Операция входит в замкнутую цепочку переводов между тремя счетами за 24 часа."
                        add_signal(i1, "cycle_3", w["cycle_3"], reason_cyc)
                        add_signal(i2, "cycle_3", w["cycle_3"], reason_cyc)
                        add_signal(i3, "cycle_3", w["cycle_3"], reason_cyc)
                        detected_cycles.append((a, b, c, i1, i2, i3))
                        break

    # --- Сигнал 7: Молодой счёт (<=30 дней) и высокая активность за 1 час ---
    young_win = timedelta(minutes=p["young_window_min"])
    for acc, grp in work.groupby("sender_account", sort=False):
        age = known_age.get(acc, np.nan)
        if pd.isna(age) or age > p["young_age_days"]:
            continue
        idxs = grp.index.to_list()
        if len(idxs) < p["young_min_count"]:
            continue
        left = 0
        for right in range(len(idxs)):
            while grp["timestamp"].iloc[right] - grp["timestamp"].iloc[left] > young_win:
                left += 1
            win_slice = grp.iloc[left : right + 1]
            if len(win_slice) >= p["young_min_count"] and global_median > 0:
                if win_slice["amount"].sum() >= global_median * p["young_median_mult"]:
                    for k in range(left, right + 1):
                        add_signal(
                            idxs[k], "young_high_activity", w["young_high_activity"],
                            "Молодой счёт совершил 3 или более переводов за час на значительную общую сумму.",
                        )

    # --- Алгоритм A: Multi-hop Pass-through (A -> B -> C -> D) ---
    mh_win = timedelta(minutes=p["multihop_window_min"])
    multihop_chains = []
    for a, e1_list in edges_by_sender.items():
        for t1, b, i1 in e1_list:
            amt1 = float(work.at[i1, "amount"])
            if amt1 <= 0 or b == a:
                continue
            for t2, c, i2 in edges_by_sender.get(b, []):
                if t2 < t1 or (t2 - t1) > mh_win or c in (a, b):
                    continue
                amt2 = float(work.at[i2, "amount"])
                if not (p["multihop_ratio_min"] <= amt2 / amt1 <= p["multihop_ratio_max"]):
                    continue
                for t3, d, i3 in edges_by_sender.get(c, []):
                    if t3 < t2 or (t3 - t1) > mh_win or d in (a, b, c):
                        continue
                    amt3 = float(work.at[i3, "amount"])
                    if not (p["multihop_ratio_min"] <= amt3 / amt2 <= p["multihop_ratio_max"]):
                        continue
                    # Оба промежуточных счёта B и C должны быть известны системе и молодыми (<= 30 дней)
                    known_mid = [
                        acc_mid for acc_mid in (b, c)
                        if not pd.isna(known_age.get(acc_mid, np.nan))
                    ]
                    young_count = sum(
                        known_age[acc_mid] <= p["young_age_days"]
                        for acc_mid in known_mid
                    )
                    if len(known_mid) == 2 and young_count >= p["multihop_min_young_interm"]:
                        reason_mh = f"Multi-hop цепочка {a} → {b} → {c} → {d} в пределах 60 мин с сохранением 65–105% суммы."
                        for ix in (i1, i2, i3):
                            add_signal(ix, "multi_hop", w["multi_hop"], reason_mh)
                        multihop_chains.append({
                            "type": "Multi-hop Pass-through",
                            "path": f"{a} → {b} → {c} → {d}",
                            "tx_ids": [work.at[i1, "transaction_id"], work.at[i2, "transaction_id"], work.at[i3, "transaction_id"]],
                            "amount_start": amt1,
                        })
                        break

    # --- Алгоритм B: Suspicious Splitting (1 входящий -> >=3 уникальных получателей за 60 мин) ---
    sp_win = timedelta(minutes=p["split_window_min"])
    splitting_chains = []
    for hub, in_list in incoming_by_acc.items():
        out_list = edges_by_sender.get(hub, [])
        if len(out_list) < p["split_min_receivers"]:
            continue
        for t_in, amt_in, in_idx in in_list:
            if amt_in <= 0:
                continue
            cand = [
                (t_o, r_o, i_o, float(work.at[i_o, "amount"]))
                for (t_o, r_o, i_o) in out_list
                if t_in <= t_o <= (t_in + sp_win) and r_o != hub
            ]
            # Группируем по уникальным получателям, учитывая ВСЕ исходящие транзакции каждому получателю
            recv_tx_map: Dict[str, List[Tuple[pd.Timestamp, int, float]]] = {}
            for t_o, r_o, i_o, a_o in cand:
                recv_tx_map.setdefault(r_o, []).append((t_o, i_o, a_o))

            if len(recv_tx_map) < p["split_min_receivers"]:
                continue

            total_out = sum(
                a_o for tx_items in recv_tx_map.values() for (_, _, a_o) in tx_items
            )
            if not (p["split_ratio_min"] <= total_out / amt_in <= p["split_ratio_max"]):
                continue

            # Если информация о возрасте получателей доступна, проверяем минимум 2 молодых получателя
            known_recipients = [
                r_o for r_o in recv_tx_map.keys()
                if not pd.isna(known_age.get(r_o, np.nan))
            ]
            young_out = sum(
                1 for r_o in known_recipients
                if known_age[r_o] <= p["young_age_days"]
            )
            if known_recipients and young_out < p["split_min_young_out"]:
                continue

            reason_sp = f"Splitting: счёт {hub} распределил {total_out/amt_in*100:.0f}% входящей суммы между {len(recv_tx_map)} получателями за 60 мин."
            add_signal(in_idx, "splitting", w["splitting"], reason_sp)
            out_tx_ids = [work.at[in_idx, "transaction_id"]]
            for tx_items in recv_tx_map.values():
                for _, i_o, _ in tx_items:
                    add_signal(i_o, "splitting", w["splitting"], reason_sp)
                    out_tx_ids.append(work.at[i_o, "transaction_id"])
            splitting_chains.append({
                "type": "Suspicious Splitting",
                "path": f"{hub} → {len(recv_tx_map)} получателей",
                "tx_ids": out_tx_ids,
                "amount_start": amt_in,
            })
    
    # --- Алгоритм C: Fan-out -> Fan-in ---
    # Один источник распределяет средства между несколькими счетами,
    # после чего эти счета переводят средства на общий счёт.

    fan_in_chains = []
    fan_window = timedelta(minutes=p["split_window_min"])

    # Индекс входящих транзакций каждого счёта
    incoming_for_account = {}
    for idx, row in work.iterrows():
        incoming_for_account.setdefault(
            row["receiver_account"], []
        ).append((
            row["timestamp"],
            row["sender_account"],
            idx,
            float(row["amount"])
        ))

    # Ищем несколько отправителей, переводящих деньги одному получателю
    for target, grp in work.groupby("receiver_account", sort=False):

        grp = grp.sort_values("timestamp")
        rows = list(grp.iterrows())

        left = 0

        for right in range(len(rows)):
            t_right = rows[right][1]["timestamp"]

            while (
                left < right
                and t_right - rows[left][1]["timestamp"] > fan_window
            ):
                left += 1

            window_rows = rows[left:right + 1]

            senders = {
                row["sender_account"]
                for _, row in window_rows
            }

            if len(senders) < p["split_min_receivers"]:
                continue

            # Для каждого отправителя ищем предыдущий перевод
            # от общего первоначального источника.
            origin_matches = {}

            for sender in senders:
                candidates = incoming_for_account.get(sender, [])

                for t_in, origin, in_idx, in_amount in candidates:
                    sender_returns = [
                        row for _, row in window_rows
                        if row["sender_account"] == sender
                    ]

                    latest_return = min(
                        row["timestamp"] for row in sender_returns
                    )

                    if (
                        t_in <= latest_return
                        and latest_return - t_in <= fan_window
                        and origin != sender
                    ):
                        origin_matches.setdefault(
                            origin, {}
                        )[sender] = (
                            t_in, in_idx, in_amount
                        )

            # Нужен общий источник минимум для трёх отправителей
            valid_origins = [
                (origin, matches)
                for origin, matches in origin_matches.items()
                if len(matches) >= p["split_min_receivers"]
            ]

            if not valid_origins:
                continue

            origin, matches = max(
                valid_origins,
                key=lambda item: len(item[1])
            )

            matched_senders = set(matches.keys())

            return_rows = [
               (idx, row)
               for idx, row in window_rows
               if (
                   row["sender_account"] in matched_senders
                   and row["timestamp"] >= matches[
                       row["sender_account"]
                   ][0]
               )
          ]

            # Суммы первоначального распределения и обратного сбора
            upstream_total = sum(
                item[2] for item in matches.values()
            )

            return_total = sum(
                float(row["amount"])
                for _, row in return_rows
            )

            if upstream_total <= 0:
                continue

            ratio = return_total / upstream_total

            if not (
                p["split_ratio_min"]
                <= ratio
                <= p["split_ratio_max"]
            ):
                continue

            reason_fi = (
                f"Fan-out → Fan-in: средства от {origin} "
                f"прошли через {len(matched_senders)} "
                f"промежуточных счетов и собрались на {target}. "
                f"Возвращено {ratio * 100:.1f}% исходной суммы."
            )

            involved_ids = []

            # Отмечаем первоначальные переводы
            for _, in_idx, _ in matches.values():
                add_signal(
                    in_idx,
                    "fan_out_in",
                    w["fan_out_in"],
                    reason_fi
                )
                involved_ids.append(
                    work.at[in_idx, "transaction_id"]
                )

            # Отмечаем переводы на общий счёт
            for return_idx, _ in return_rows:
                add_signal(
                    return_idx,
                    "fan_out_in",
                    w["fan_out_in"],
                    reason_fi
                )
                involved_ids.append(
                    work.at[return_idx, "transaction_id"]
                )

            fan_in_chains.append({
                "type": "Fan-out → Fan-in",
                "origin": origin,
                "destination": target,
                "intermediary_accounts": len(matched_senders),
                "amount_start": round(upstream_total, 2),
                "amount_returned": round(return_total, 2),
                "return_ratio": round(ratio, 4),
                "tx_ids": involved_ids,
            })
   
    # --- Фильтр массовых выплат ---
    batch_payout_accounts = set()
    batch_window = timedelta(minutes=60)

    for acc, grp in work.groupby("sender_account", sort=False):
        grp = grp.sort_values("timestamp")

        left = 0

        for right in range(len(grp)):
            while (
                grp["timestamp"].iloc[right]
                - grp["timestamp"].iloc[left]
                > batch_window
            ):
                left += 1

            window_grp = grp.iloc[left:right + 1]

            if (
                window_grp["receiver_account"].nunique() >= 10
                and len(window_grp) >= 10
            ):
                mean_amount = window_grp["amount"].mean()

                if mean_amount > 0:
                    cv = (
                        window_grp["amount"].std(ddof=0)
                        / mean_amount
                    )

                    if cv <= 0.8:
                        batch_payout_accounts.add(acc)
                        break


    # --- Сигнал 8: AI Anomaly Detection (Isolation Forest по поведению счетов) ---
    all_accounts = sorted(set(work["sender_account"]).union(set(work["receiver_account"])))
    out_agg = work.groupby("sender_account").agg(
        out_count=("amount", "count"),
        out_sum=("amount", "sum"),
        unique_receivers=("receiver_account", "nunique"),
    )
    in_agg = work.groupby("receiver_account").agg(
        in_count=("amount", "count"),
        in_sum=("amount", "sum"),
    )
    acc_features = pd.DataFrame(index=all_accounts)
    acc_features = acc_features.join(out_agg).join(in_agg).fillna(0.0)
    has_age_col = work["sender_account_age_days"].notna().any()
    if has_age_col:
        acc_features["age_days"] = [known_age.get(a, np.nan) for a in all_accounts]
        acc_features["age_days"] = acc_features["age_days"].fillna(acc_features["age_days"].median())

    ai_status = "OK"
    ai_anomalous_accounts = set()
    ai_score_map: Dict[str, float] = {}
    try:
        if len(acc_features) >= 5:
            feat_cols = ["out_count", "out_sum", "unique_receivers", "in_count"]
            if has_age_col:
                feat_cols.append("age_days")
            iso = IsolationForest(
                random_state=p["ai_random_state"],
                contamination=p["ai_contamination"],
            )
            preds = iso.fit_predict(acc_features[feat_cols].values)
            raw_scores = -iso.decision_function(acc_features[feat_cols].values)
            s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
            for acc_name, pred, r_sc in zip(acc_features.index, preds, raw_scores):
                norm_sc = (r_sc - s_min) / (s_max - s_min) if s_max > s_min else 0.0
                if pred == -1:
                    ai_anomalous_accounts.add(acc_name)
                    ai_score_map[acc_name] = round(min(w["ai_anomaly_max"], max(5.0, norm_sc * w["ai_anomaly_max"])), 1)
                else:
                    ai_score_map[acc_name] = 0.0
            for idx, row in work.iterrows():
                s_acc = row["sender_account"]
                if (
                    s_acc in ai_anomalous_accounts
                    and s_acc not in batch_payout_accounts
                ):
                    add_signal(
                        idx, "ai_anomaly", ai_score_map[s_acc],
                        "AI-модель Isolation Forest отметила статистически необычную активность счёта отправителя.",
                    )
        else:
            ai_status = "Недостаточно счетов (нужно минимум 5) — анализ продолжен по правилам."
    except Exception as exc:
        ai_status = f"Ошибка модели ({exc}) — анализ продолжен по правилам."

    # --- Итоговый расчёт risk_score, risk_reasons, risk_components ---
    risk_scores = []
    risk_levels = []
    risk_reasons = []
    risk_components = []
    for i in range(n):
        sig_dict = signals_per_tx[i]
        total = min(100.0, sum(val[0] for val in sig_dict.values()))
        total_int = int(round(total))
        risk_scores.append(total_int)
        risk_levels.append(get_risk_level(total_int))
        risk_reasons.append(" | ".join(val[1] for val in sig_dict.values()) if sig_dict else "Подозрительных сигналов не выявлено.")
        risk_components.append({k: round(v[0], 1) for k, v in sig_dict.items()})

    work["risk_score"] = risk_scores
    work["risk_level"] = risk_levels
    work["risk_reasons"] = risk_reasons
    work["risk_components"] = risk_components

    # Возвращаем исходный порядок строк и сохраняем внутренний ключ строки _row_uid
    result_df = work.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)
    result_df["_row_uid"] = np.arange(len(result_df))

    # --- Построение графа и сообществ ---
    G = nx.DiGraph()
    for _, row in result_df.iterrows():
        s, r = row["sender_account"], row["receiver_account"]
        if not G.has_node(s):
            G.add_node(s)
        if not G.has_node(r):
            G.add_node(r)
        if G.has_edge(s, r):
            G[s][r]["weight"] += float(row["amount"])
            G[s][r]["count"] += 1
            G[s][r]["max_risk"] = max(G[s][r]["max_risk"], int(row["risk_score"]))
        else:
            G.add_edge(s, r, weight=float(row["amount"]), count=1, max_risk=int(row["risk_score"]))

    # Community Detection (Louvain -> fallback Greedy Modularity)
    undirected = G.to_undirected()
    community_map: Dict[str, int] = {}
    community_algo = "Louvain"
    if undirected.number_of_nodes() >= 2 and undirected.number_of_edges() >= 1:
        try:
            comms = nx.community.louvain_communities(undirected, seed=p["community_seed"])
        except Exception:
            community_algo = "Greedy Modularity"
            comms = nx.community.greedy_modularity_communities(undirected)
        for c_id, nodes in enumerate(comms, start=1):
            for node in nodes:
                community_map[node] = c_id
    else:
        community_algo = "Недостаточно связей"
        for node in undirected.nodes():
            community_map[node] = 0

    # --- Агрегация по счетам (70% max + 30% mean, без потери строк с одинаковым transaction_id) ---
    acc_records = []
    sent_grp = result_df.groupby("sender_account")
    recv_grp = result_df.groupby("receiver_account")
    for acc in all_accounts:
        s_df = sent_grp.get_group(acc) if acc in sent_grp.groups else result_df.iloc[0:0]
        r_df = recv_grp.get_group(acc) if acc in recv_grp.groups else result_df.iloc[0:0]
        rel = pd.concat([s_df, r_df]).drop_duplicates(subset=["_row_uid"])
        if len(rel) > 0:
            acc_risk = int(round(min(100.0, 0.7 * rel["risk_score"].max() + 0.3 * rel["risk_score"].mean())))
        else:
            acc_risk = 0
        counterparties = set(s_df["receiver_account"]).union(set(r_df["sender_account"]))
        all_sigs = set()
        for comp in rel["risk_components"]:
            all_sigs.update(comp.keys())
        acc_records.append({
            "account": acc,
            "account_risk_score": acc_risk,
            "risk_level": get_risk_level(acc_risk),
            "in_tx": len(r_df),
            "out_tx": len(s_df),
            "in_sum": round(float(r_df["amount"].sum()), 2),
            "out_sum": round(float(s_df["amount"].sum()), 2),
            "unique_counterparties": len(counterparties),
            "signals": ", ".join(sorted(all_sigs)) if all_sigs else "none",
            "community_id": community_map.get(acc, 0),
            "ai_anomalous": acc in ai_anomalous_accounts,
        })
    accounts_df = pd.DataFrame(acc_records).sort_values("account_risk_score", ascending=False).reset_index(drop=True)

    # Таблица сообществ
    comm_records = []
    for c_id, grp in accounts_df.groupby("community_id"):
        if c_id == 0:
            continue
        nodes_set = set(grp["account"])
        sub_tx = result_df[result_df["sender_account"].isin(nodes_set) & result_df["receiver_account"].isin(nodes_set)]
        comm_records.append({
            "community_id": int(c_id),
            "accounts_count": len(grp),
            "tx_count": len(sub_tx),
            "total_volume": round(float(sub_tx["amount"].sum()), 2),
            "avg_risk": round(float(grp["account_risk_score"].mean()), 1),
            "max_risk": int(grp["account_risk_score"].max()),
        })
    communities_df = pd.DataFrame(comm_records)
    if not communities_df.empty:
        communities_df = communities_df.sort_values(["max_risk", "total_volume"], ascending=False).reset_index(drop=True)

    return {
        "df": result_df,
        "accounts_df": accounts_df,
        "communities_df": communities_df,
        "community_algo": community_algo,
        "graph": G,
        "ai_status": ai_status,
        "ai_checked": len(acc_features),
        "ai_anomalies": len(ai_anomalous_accounts),
        "multihop_chains": multihop_chains,
        "splitting_chains": splitting_chains,
        "fan_in_chains": fan_in_chains,
        "cycles_count": len(detected_cycles),
        "has_age": has_age_col,
    }


# =============================================================================
# 5. САЙДБАР И ЗАГРУЗКА ДАННЫХ
# =============================================================================
with st.sidebar:
    st.markdown("## TRACE Lite")
    st.caption("**Команда Synapse** | QUATATHON 2027")
    st.markdown("*\"Follow the money. Reveal the network. Protect the people.\"*")
    st.divider()

    st.markdown("**Источник данных**")
    uploaded_file = st.file_uploader("Загрузите файл транзакций (.csv)", type=["csv"])
    raw_bytes = None
    file_name = ""

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        file_name = uploaded_file.name

    st.divider()
    page = st.radio(
        "Навигация",
        [
            "1. Dashboard",
            "2. Data",
            "3. Risk Analysis",
            "4. Account Analysis",
            "5. Network Graph",
            "6. Communities",
            "7. AI Analysis",
            "8. Data Integrity",
            "9. Export",
        ],
    )

if raw_bytes is None:
    st.title("TRACE Lite — Финансовый Antifraud-анализ")
    st.markdown(
        '<div class="disclaimer-box"><b>Важно:</b> TRACE Lite использует демонстрационные эвристики и '
        "Isolation Forest для выявления статистических аномалий. Высокий риск означает необходимость "
        "дополнительной проверки, а не доказательство мошенничества.</div>",
        unsafe_allow_html=True,
    )
    st.info("Загрузите CSV-файл в боковой панели для запуска анализа.")
    st.stop()

file_hash = compute_sha256(raw_bytes)
df_clean, err_msg, load_stats = preprocess_dataframe(raw_bytes)
if err_msg:
    st.error(f"Ошибка загрузки файла: {err_msg}")
    st.stop()

if "baseline_hash" not in st.session_state or st.session_state.get("baseline_file") != file_name:
    st.session_state["baseline_hash"] = file_hash
    st.session_state["baseline_file"] = file_name

with st.spinner("Выполняется анализ транзакций, AI-модели и графа связей..."):
    analysis = run_trace_analysis(df_clean)

res_df = analysis["df"]
acc_df = analysis["accounts_df"]
comm_df = analysis["communities_df"]

# Предупреждение о дубликатах/пропущенных строках
if load_stats.get("dropped_invalid", 0) > 0:
    st.sidebar.warning(f"Отброшено некорректных строк: {load_stats['dropped_invalid']}")
if load_stats.get("duplicate_ids", 0) > 0:
    st.sidebar.info(f"Обнаружены повторяющиеся transaction_id: {load_stats['duplicate_ids']}")

# =============================================================================
# 6. РАЗДЕЛЫ ПРИЛОЖЕНИЯ
# =============================================================================
if page == "1. Dashboard":
    st.title("Dashboard — Обзор финансовой активности")
    st.markdown(
        '<div class="disclaimer-box"><b>Дисклеймер:</b> Все оценки являются демонстрационными эвристиками. '
        "Высокий уровень риска означает необходимость ручной проверки аналитиком.</div>",
        unsafe_allow_html=True,
    )

    high_cnt = int((res_df["risk_level"] == "High Risk").sum())
    med_cnt = int((res_df["risk_level"] == "Medium Risk").sum())
    low_cnt = int((res_df["risk_level"] == "Low Risk").sum())
    patterns_cnt = len(analysis["multihop_chains"]) + len(analysis["splitting_chains"]) + analysis["cycles_count"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", f"{len(res_df):,}")
    c2.metric("Total Accounts", f"{len(acc_df):,}")
    c3.metric("Total Volume", f"{res_df['amount'].sum():,.2f}")
    c4.metric("AI Anomalies", analysis["ai_anomalies"])

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("High Risk", high_cnt)
    c6.metric("Medium Risk", med_cnt)
    c7.metric("Low Risk", low_cnt)
    c8.metric("Flow Patterns", patterns_cnt)

    g1, g2 = st.columns(2)
    with g1:
        lvl_counts = res_df["risk_level"].value_counts().reindex(["Low Risk", "Medium Risk", "High Risk"], fill_value=0).reset_index()
        lvl_counts.columns = ["risk_level", "count"]
        fig_lvl = px.pie(
            lvl_counts, names="risk_level", values="count",
            title="Распределение уровней риска",
            color="risk_level",
            color_discrete_map={"Low Risk": "#3FB950", "Medium Risk": "#D29922", "High Risk": "#F85149"},
            template="plotly_dark", hole=0.45,
        )
        st.plotly_chart(fig_lvl, use_container_width=True)
    with g2:
        fig_score = px.histogram(
            res_df, x="risk_score", nbins=20,
            title="Распределение баллов риска (0–100)",
            color_discrete_sequence=["#2DD4BF"],
            template="plotly_dark",
        )
        st.plotly_chart(fig_score, use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        ts_daily = res_df.set_index("timestamp").resample("D").size().reset_index(name="count")
        fig_time = px.line(
            ts_daily, x="timestamp", y="count",
            title="Количество транзакций по времени (UTC)",
            markers=True, color_discrete_sequence=["#58A6FF"],
            template="plotly_dark",
        )
        st.plotly_chart(fig_time, use_container_width=True)
    with g4:
        top_senders = res_df.groupby("sender_account")["amount"].sum().nlargest(10).reset_index()
        fig_top = px.bar(
            top_senders, x="amount", y="sender_account", orientation="h",
            title="Топ-10 отправителей по объёму",
            color_discrete_sequence=["#38BDF8"],
            template="plotly_dark",
        )
        fig_top.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_top, use_container_width=True)

    if "channel" in res_df.columns or "city" in res_df.columns:
        g5, g6 = st.columns(2)
        if "channel" in res_df.columns:
            with g5:
                ch_df = res_df["channel"].value_counts().reset_index()
                ch_df.columns = ["channel", "count"]
                st.plotly_chart(px.bar(ch_df, x="channel", y="count", title="Операции по каналам", template="plotly_dark", color_discrete_sequence=["#2DD4BF"]), use_container_width=True)
        if "city" in res_df.columns:
            with g6:
                ct_df = res_df["city"].value_counts().head(10).reset_index()
                ct_df.columns = ["city", "count"]
                st.plotly_chart(px.bar(ct_df, x="city", y="count", title="Операции по городам (топ-10)", template="plotly_dark", color_discrete_sequence=["#58A6FF"]), use_container_width=True)

elif page == "2. Data":
    st.title("Data — Полная таблица транзакций")
    st.caption(f"Всего проанализировано и доступно строк: **{len(res_df):,}** (ограничение в 500 строк отсутствует).")

    f1, f2 = st.columns([1, 2])
    with f1:
        lvl_filter = st.multiselect(
            "Фильтр по уровню риска",
            ["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk", "Medium Risk", "Low Risk"],
        )
    with f2:
        search_q = st.text_input("Поиск по transaction_id или счёту", "").strip().lower()

    view_df = res_df[res_df["risk_level"].isin(lvl_filter)].copy()
    if search_q:
        view_df = view_df[
            view_df["transaction_id"].str.lower().str.contains(search_q, na=False)
            | view_df["sender_account"].str.lower().str.contains(search_q, na=False)
            | view_df["receiver_account"].str.lower().str.contains(search_q, na=False)
        ]

    st.write(f"Показано строк: **{len(view_df):,}**")
    display_cols = ["transaction_id", "sender_account", "receiver_account", "amount", "timestamp", "risk_score", "risk_level", "risk_reasons"]
    st.dataframe(view_df[display_cols], use_container_width=True, height=560)

    export_cols = [c for c in view_df.columns if c not in ("risk_components", "_row_uid")]
    csv_full = view_df[export_cols].to_csv(index=False).encode("utf-8")
    st.download_button("Скачать отфильтрованный CSV", data=csv_full, file_name="trace_lite_full_data.csv", mime="text/csv")

elif page == "3. Risk Analysis":
    st.title("Risk Analysis — Разбор подозрительных операций и цепочек")
    st.subheader("Найденные структуры движения денег")
    c1, c2, c3 = st.columns(3)
    c1.metric("Циклы A → B → C → A", analysis["cycles_count"])
    c2.metric("Multi-hop Pass-through", len(analysis["multihop_chains"]))
    c3.metric("Suspicious Splitting", len(analysis["splitting_chains"]))

    if analysis["multihop_chains"]:
        with st.expander(f"Multi-hop цепочки ({len(analysis['multihop_chains'])})", expanded=True):
            st.dataframe(pd.DataFrame(analysis["multihop_chains"]), use_container_width=True)
    if analysis["splitting_chains"]:
        with st.expander(f"Suspicious Splitting ({len(analysis['splitting_chains'])})", expanded=True):
            st.dataframe(pd.DataFrame(analysis["splitting_chains"]), use_container_width=True)

    st.divider()
    st.subheader("Операции с повышенным риском (Medium / High)")
    susp = res_df[res_df["risk_score"] >= 40].sort_values("risk_score", ascending=False)
    if susp.empty:
        st.success("Операций с уровнем Medium или High Risk не обнаружено.")
    else:
        st.dataframe(
            susp[["transaction_id", "sender_account", "receiver_account", "amount", "risk_score", "risk_level", "risk_reasons"]],
            use_container_width=True,
        )
        sel_tx = st.selectbox("Детализация вклада сигналов для транзакции:", susp["transaction_id"].tolist())
        tx_row = susp[susp["transaction_id"] == sel_tx].iloc[0]
        comp_df = pd.DataFrame(list(tx_row["risk_components"].items()), columns=["Сигнал", "Баллы"])
        st.write(f"**Объяснение:** {tx_row['risk_reasons']}")
        st.bar_chart(comp_df.set_index("Сигнал"))

elif page == "4. Account Analysis":
    st.title("Account Analysis — Профили счетов")
    st.caption("Оценка счёта рассчитывается по формуле: `70% × max(risk) + 30% × mean(risk)` (ограничение 0–100).")
    q_acc = st.text_input("Поиск счёта", "").strip().lower()
    show_acc = acc_df[acc_df["account"].str.lower().str.contains(q_acc, na=False)] if q_acc else acc_df
    st.dataframe(show_acc, use_container_width=True, height=520)

elif page == "5. Network Graph":
    st.title("Network Graph — Интерактивный граф денежных связей")
    G = analysis["graph"]
    risk_map = dict(zip(acc_df["account"], acc_df["risk_level"]))
    score_map = dict(zip(acc_df["account"], acc_df["account_risk_score"]))

    mode = st.radio("Режим отображения", ["Весь граф", "Окрестность счёта (до 2 шагов)"], horizontal=True)
    sub_G = G
    if mode == "Окрестность счёта (до 2 шагов)":
        focus_acc = st.selectbox("Выберите счёт:", acc_df["account"].tolist())
        nodes_2 = set(nx.single_source_shortest_path_length(G.to_undirected(), focus_acc, cutoff=2).keys())
        sub_G = G.subgraph(nodes_2).copy()
    elif G.number_of_nodes() > 250:
        min_r = st.slider("Слишком много узлов (>250). Фильтр по мин. риску счёта:", 0, 100, 20)
        keep_nodes = [n for n in G.nodes() if score_map.get(n, 0) >= min_r]
        sub_G = G.subgraph(keep_nodes).copy()
        st.caption(f"Отображается {sub_G.number_of_nodes()} из {G.number_of_nodes()} счетов (фильтр для читаемости).")

    if sub_G.number_of_nodes() == 0:
        st.info("Нет узлов, удовлетворяющих фильтру.")
    else:
        pos = nx.spring_layout(sub_G, seed=42, k=0.45)
        edge_x, edge_y = [], []
        for u, v in sub_G.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]

        edge_trace = go.Scatter(
            x=edge_x, y=edge_y, line=dict(width=1.0, color="#4B5563"),
            hoverinfo="none", mode="lines",
        )
        node_x, node_y, node_color, node_text = [], [], [], []
        color_dict = {"High Risk": "#F85149", "Medium Risk": "#D29922", "Low Risk": "#3FB950"}
        for n in sub_G.nodes():
            x, y = pos[n]
            node_x.append(x)
            node_y.append(y)
            lvl = risk_map.get(n, "Low Risk")
            node_color.append(color_dict[lvl])
            node_text.append(f"{n}<br>Риск: {score_map.get(n, 0)} ({lvl})")

        node_trace = go.Scatter(
            x=node_x, y=node_y, mode="markers", hoverinfo="text", text=node_text,
            marker=dict(size=12, color=node_color, line=dict(width=1, color="#E6EDF3")),
        )
        fig_net = go.Figure(data=[edge_trace, node_trace])
        fig_net.update_layout(
            template="plotly_dark", showlegend=False, hovermode="closest",
            margin=dict(b=10, l=10, r=10, t=30),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=600,
        )
        st.plotly_chart(fig_net, use_container_width=True)

elif page == "6. Communities":
    st.title("Communities — Структурно связанные сообщества счетов")
    st.caption(f"Используемый алгоритм: **{analysis['community_algo']}**. Сообщество отражает только топологию переводов и не является признаком преступной группы.")
    if comm_df.empty:
        st.info("Подходящие сообщества не обнаружены.")
    else:
        st.dataframe(comm_df, use_container_width=True)

elif page == "7. AI Analysis":
    st.title("AI Analysis — Результаты Isolation Forest")
    c1, c2, c3 = st.columns(3)
    c1.metric("Проверено счетов", analysis["ai_checked"])
    c2.metric("Аномальных счетов", analysis["ai_anomalies"])
    c3.metric("Статус модели", "OK" if analysis["ai_status"] == "OK" else "Fallback")
    st.info(f"Статус: {analysis['ai_status']}. Isolation Forest ищет статистические аномалии поведения (максимальный вклад в риск ограничен +{CONFIG['weights']['ai_anomaly_max']}).")
    anom_df = acc_df[acc_df["ai_anomalous"]]
    if not anom_df.empty:
        st.dataframe(anom_df, use_container_width=True)
    else:
        st.success("Статистических аномалий на уровне счетов не выявлено.")

elif page == "8. Data Integrity":
    st.title("Data Integrity — Демонстрационная проверка целостности")
    st.caption("Используется криптографический хеш SHA-256. Это демонстрационный механизм проверки неизменности файла, а не распределённый blockchain.")
    st.code(f"Файл: {file_name}\nBaseline SHA-256: {st.session_state['baseline_hash']}\nТекущий SHA-256:  {file_hash}", language="text")
    if file_hash == st.session_state["baseline_hash"]:
        st.success("Статус: целостность подтверждена — содержимое файла совпадает с исходным.")
    else:
        st.error("Статус: обнаружено изменение содержимого файла!")

elif page == "9. Export":
    st.title("Export — Выгрузка результатов")
    results_csv = res_df[["transaction_id", "risk_score"]].to_csv(index=False).encode("utf-8")
    ext_cols = [c for c in res_df.columns if c not in ("risk_components", "_row_uid")]
    extended_csv = res_df[ext_cols].to_csv(index=False).encode("utf-8")

    st.subheader("1. Официальный файл results.csv")
    st.caption("Содержит ровно две колонки: `transaction_id,risk_score`. Порядок строк полностью соответствует исходному файлу.")
    st.download_button("Скачать results.csv", data=results_csv, file_name="results.csv", mime="text/csv")

    st.subheader("2. Расширенный отчёт с объяснениями")
    st.download_button("Скачать trace_lite_report.csv", data=extended_csv, file_name="trace_lite_report.csv", mime="text/csv")
