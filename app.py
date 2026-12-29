import hashlib
import io
import json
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
        "multi_hop": 35,            # Алгоритм A
        "splitting": 35,            # Алгоритм B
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
    .section-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 14px;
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


def risk_badge_html(level: str, score: Optional[int] = None) -> str:
    """Возвращает HTML-бейдж уровня риска в едином стиле."""
    label = f"{level} ({score})" if score is not None else level
    if level == "High Risk":
        return f'<span class="risk-badge-high">{label}</span>'
    if level == "Medium Risk":
        return f'<span class="risk-badge-med">{label}</span>'
    return f'<span class="risk-badge-low">{label}</span>'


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

    df["_orig_idx"] = np.arange(len(df))

    df["transaction_id"] = df["transaction_id"].astype(str).str.strip()
    df["sender_account"] = df["sender_account"].astype(str).str.strip()
    df["receiver_account"] = df["receiver_account"].astype(str).str.strip()

    stats["duplicate_ids"] = int(df["transaction_id"].duplicated().sum())

    df["amount"] = pd.to_numeric(df["amount"].astype(str).str.replace(",", "."), errors="coerce")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    if "sender_account_age_days" in df.columns:
        df["sender_account_age_days"] = pd.to_numeric(df["sender_account_age_days"], errors="coerce")
    else:
        df["sender_account_age_days"] = np.nan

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

    if "channel" in df_clean.columns:
        df_clean["channel"] = df_clean["channel"].fillna("Unknown").astype(str)
    else:
        df_clean["channel"] = "Unknown"

    if "city" in df_clean.columns:
        df_clean["city"] = df_clean["city"].fillna("Unknown").astype(str)
    else:
        df_clean["city"] = "Unknown"

    return df_clean, None, stats


def generate_demo_csv() -> bytes:
    """Генерирует воспроизводимый демонстрационный CSV на 1000 транзакций."""
    rng = np.random.default_rng(42)
    base_time = pd.Timestamp("2026-12-01 08:00:00", tz="UTC")
    accounts = [f"ACC_{i:04d}" for i in range(1, 121)]
    channels = ["Mobile App", "Web Banking", "ATM", "P2P Card"]
    cities = ["Almaty", "Astana", "Shymkent", "Kyzylorda", "Karaganda"]

    rows = []
    tx_counter = 1

    for _ in range(950):
        s, r = rng.choice(accounts, size=2, replace=False)
        amt = round(float(rng.lognormal(mean=8.2, sigma=0.7)), 2)
        ts = base_time + timedelta(minutes=int(rng.integers(0, 14 * 24 * 60)))
        age = int(rng.integers(45, 900))
        rows.append([
            f"TX{tx_counter:05d}", s, r, amt, ts.isoformat(),
            rng.choice(channels), rng.choice(cities), age,
        ])
        tx_counter += 1

    # Цикл A -> B -> C -> A (в пределах 24 ч)
    t_cyc = base_time + timedelta(days=2, hours=10)
    rows.append([f"TX{tx_counter:05d}", "ACC_CYC_A", "ACC_CYC_B", 85000.0, t_cyc.isoformat(), "Mobile App", "Almaty", 120]); tx_counter += 1
    rows.append([f"TX{tx_counter:05d}", "ACC_CYC_B", "ACC_CYC_C", 82000.0, (t_cyc + timedelta(minutes=35)).isoformat(), "Mobile App", "Almaty", 180]); tx_counter += 1
    rows.append([f"TX{tx_counter:05d}", "ACC_CYC_C", "ACC_CYC_A", 80000.0, (t_cyc + timedelta(minutes=80)).isoformat(), "Mobile App", "Astana", 90]); tx_counter += 1

    # Multi-hop pass-through: M1 -> M2 -> M3 -> M4 (в пределах 60 мин, молодые счета)
    t_mh = base_time + timedelta(days=3, hours=14)
    rows.append([f"TX{tx_counter:05d}", "ACC_MH_1", "ACC_MH_2", 150000.0, t_mh.isoformat(), "Web Banking", "Astana", 15]); tx_counter += 1
    rows.append([f"TX{tx_counter:05d}", "ACC_MH_2", "ACC_MH_3", 142000.0, (t_mh + timedelta(minutes=15)).isoformat(), "Web Banking", "Astana", 12]); tx_counter += 1
    rows.append([f"TX{tx_counter:05d}", "ACC_MH_3", "ACC_MH_4", 136000.0, (t_mh + timedelta(minutes=30)).isoformat(), "Web Banking", "Almaty", 10]); tx_counter += 1

    # Suspicious Splitting: SRC -> HUB -> {OUT1, OUT2, OUT3}
    t_sp = base_time + timedelta(days=4, hours=2)
    rows.append([f"TX{tx_counter:05d}", "ACC_SP_SRC", "ACC_SP_HUB", 210000.0, t_sp.isoformat(), "P2P Card", "Almaty", 200]); tx_counter += 1
    rows.append([f"TX{tx_counter:05d}", "ACC_SP_HUB", "ACC_SP_O1", 68000.0, (t_sp + timedelta(minutes=12)).isoformat(), "P2P Card", "Almaty", 8]); tx_counter += 1
    rows.append([f"TX{tx_counter:05d}", "ACC_SP_HUB", "ACC_SP_O2", 65000.0, (t_sp + timedelta(minutes=24)).isoformat(), "P2P Card", "Almaty", 14]); tx_counter += 1
    rows.append([f"TX{tx_counter:05d}", "ACC_SP_HUB", "ACC_SP_O3", 62000.0, (t_sp + timedelta(minutes=36)).isoformat(), "P2P Card", "Almaty", 19]); tx_counter += 1

    while len(rows) < 1000:
        s, r = rng.choice(accounts, size=2, replace=False)
        amt = round(float(rng.lognormal(mean=8.1, sigma=0.6)), 2)
        ts = base_time + timedelta(minutes=int(rng.integers(0, 14 * 24 * 60)))
        age = int(rng.integers(60, 800))
        rows.append([
            f"TX{tx_counter:05d}", s, r, amt, ts.isoformat(),
            rng.choice(channels), rng.choice(cities), age,
        ])
        tx_counter += 1

    demo_df = pd.DataFrame(
        rows,
        columns=[
            "transaction_id", "sender_account", "receiver_account", "amount",
            "timestamp", "channel", "city", "sender_account_age_days",
        ],
    )
    return demo_df.to_csv(index=False).encode("utf-8")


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

    signals_per_tx: List[Dict[str, Tuple[float, str]]] = [{} for _ in range(n)]

    def add_signal(idx: int, key: str, weight: float, reason: str):
        if key not in signals_per_tx[idx]:
            signals_per_tx[idx][key] = (float(weight), reason)

    global_median = float(work["amount"].median()) if n > 0 else 0.0

    known_age = (
        work.dropna(subset=["sender_account_age_days"])
        .groupby("sender_account")["sender_account_age_days"]
        .min()
        .to_dict()
    )

    # --- Сигнал 1: Необычно большая сумма ---
    sender_counts = work.groupby("sender_account")["amount"].transform("count")
    sender_medians = work.groupby("sender_account")["amount"].transform("median")
    s1_mask = (
        (sender_counts >= p["large_min_tx"])
        & (work["amount"] >= sender_medians * p["large_median_mult"])
        & (sender_medians > 0)
    )
    for idx in work.index[s1_mask]:
        add_signal(
            idx, "unusually_large", w["unusually_large"],
            "Сумма значительно превышает обычный размер переводов отправителя.",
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

    # --- Сигнал 4: Новый счёт (впервые в данных) и крупный перевод ---
    first_seen = pd.concat([
        work[["sender_account", "timestamp"]].rename(columns={"sender_account": "acc"}),
        work[["receiver_account", "timestamp"]].rename(columns={"receiver_account": "acc"}),
    ]).groupby("acc")["timestamp"].min()
    first_seen_map = first_seen.to_dict()
    new_acc_win = timedelta(hours=p["new_acc_hours"])
    for idx, row in work.iterrows():
        t0 = first_seen_map.get(row["sender_account"])
        if t0 is not None and (row["timestamp"] - t0) <= new_acc_win:
            if global_median > 0 and row["amount"] >= global_median * p["new_acc_median_mult"]:
                add_signal(
                    idx, "new_account_large", w["new_account_large"],
                    "Новый счёт отправляет крупную сумму в первые 24 часа наблюдения.",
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
    detected_patterns = []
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
                        detected_patterns.append({
                            "type": "Cycle (A → B → C → A)",
                            "path": f"{a} → {b} → {c} → {a}",
                            "tx_ids": [
                                work.at[i1, "transaction_id"],
                                work.at[i2, "transaction_id"],
                                work.at[i3, "transaction_id"],
                            ],
                            "amount_start": round(float(work.at[i1, "amount"]), 2),
                        })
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
                    if amt2 <= 0 or not (p["multihop_ratio_min"] <= amt3 / amt2 <= p["multihop_ratio_max"]):
                        continue
                    young_count = sum(
                        1 for acc_mid in (b, c)
                        if not pd.isna(known_age.get(acc_mid, np.nan)) and known_age[acc_mid] <= p["young_age_days"]
                    )
                    if young_count >= p["multihop_min_young_interm"]:
                        reason_mh = f"Multi-hop цепочка {a} → {b} → {c} → {d} в пределах 60 мин с сохранением 65–105% суммы."
                        for ix in (i1, i2, i3):
                            add_signal(ix, "multi_hop", w["multi_hop"], reason_mh)
                        detected_patterns.append({
                            "type": "Multi-hop Pass-through",
                            "path": f"{a} → {b} → {c} → {d}",
                            "tx_ids": [
                                work.at[i1, "transaction_id"],
                                work.at[i2, "transaction_id"],
                                work.at[i3, "transaction_id"],
                            ],
                            "amount_start": round(amt1, 2),
                        })
                        break

    # --- Алгоритм B: Suspicious Splitting (1 входящий -> >=3 уникальных получателей за 60 мин) ---
    sp_win = timedelta(minutes=p["split_window_min"])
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
            unique_recv: Dict[str, Tuple[pd.Timestamp, int, float]] = {}
            for t_o, r_o, i_o, a_o in cand:
                if r_o not in unique_recv:
                    unique_recv[r_o] = (t_o, i_o, a_o)
            if len(unique_recv) < p["split_min_receivers"]:
                continue
            total_out = sum(v[2] for v in unique_recv.values())
            if not (p["split_ratio_min"] <= total_out / amt_in <= p["split_ratio_max"]):
                continue
            young_out = sum(
                1 for r_o in unique_recv.keys()
                if not pd.isna(known_age.get(r_o, np.nan)) and known_age[r_o] <= p["young_age_days"]
            )
            has_age_info = any(not pd.isna(known_age.get(r_o, np.nan)) for r_o in unique_recv.keys())
            if has_age_info and young_out < p["split_min_young_out"]:
                continue
            reason_sp = (
                f"Splitting: счёт {hub} распределил {total_out/amt_in*100:.0f}% входящей суммы "
                f"между {len(unique_recv)} получателями за 60 мин."
            )
            add_signal(in_idx, "splitting", w["splitting"], reason_sp)
            out_tx_ids = [work.at[in_idx, "transaction_id"]]
            for _, i_o, _ in unique_recv.values():
                add_signal(i_o, "splitting", w["splitting"], reason_sp)
                out_tx_ids.append(work.at[i_o, "transaction_id"])
            detected_patterns.append({
                "type": "Suspicious Splitting",
                "path": f"{hub} → {len(unique_recv)} получателей",
                "tx_ids": out_tx_ids,
                "amount_start": round(amt_in, 2),
            })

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
    ai_score_map: Dict[str, float] = {a: 0.0 for a in all_accounts}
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
                if s_acc in ai_anomalous_accounts:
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
        risk_reasons.append(
            " | ".join(val[1] for val in sig_dict.values())
            if sig_dict
            else "Подозрительных сигналов не выявлено."
        )
        risk_components.append({k: round(v[0], 1) for k, v in sig_dict.items()})

    work["risk_score"] = risk_scores
    work["risk_level"] = risk_levels
    work["risk_reasons"] = risk_reasons
    work["risk_components"] = risk_components
    work["_row_uid"] = np.arange(n)

    result_df = work.sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)

    # --- Построение графа и сообществ ---
    G = nx.DiGraph()
    for _, row in result_df.iterrows():
        s, r = row["sender_account"], row["receiver_account"]
        if not G.has_node(s):
            G.add_node(s)
        if not G.has_node(r):
            G.add_node(r)
        if G.has_edge(s, r):
            G[s][r]["weight"] = round(float(G[s][r]["weight"]) + float(row["amount"]), 2)
            G[s][r]["count"] += 1
            G[s][r]["max_risk"] = max(G[s][r]["max_risk"], int(row["risk_score"]))
        else:
            G.add_edge(s, r, weight=round(float(row["amount"]), 2), count=1, max_risk=int(row["risk_score"]))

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
        next_cid = len(comms) + 1
        for node in undirected.nodes():
            if node not in community_map:
                community_map[node] = next_cid
                next_cid += 1
    else:
        community_algo = "Недостаточно связей"
        for idx_n, node in enumerate(undirected.nodes(), start=1):
            community_map[node] = idx_n

    # --- Агрегация по счетам (70% max + 30% mean) ---
    acc_records = []
    sent_grp = result_df.groupby("sender_account")
    recv_grp = result_df.groupby("receiver_account")
    empty_df = result_df.iloc[0:0]
    for acc in all_accounts:
        s_df = sent_grp.get_group(acc) if acc in sent_grp.groups else empty_df
        r_df = recv_grp.get_group(acc) if acc in recv_grp.groups else empty_df
        rel = pd.concat([s_df, r_df]).drop_duplicates(subset=["_row_uid"])
        if len(rel) > 0:
            acc_risk = int(round(min(100.0, 0.7 * float(rel["risk_score"].max()) + 0.3 * float(rel["risk_score"].mean()))))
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
            "in_tx": int(len(r_df)),
            "out_tx": int(len(s_df)),
            "in_sum": round(float(r_df["amount"].sum()), 2),
            "out_sum": round(float(s_df["amount"].sum()), 2),
            "unique_counterparties": int(len(counterparties)),
            "signals": ", ".join(sorted(all_sigs)) if all_sigs else "none",
            "community_id": int(community_map.get(acc, 0)),
            "ai_anomalous": acc in ai_anomalous_accounts,
            "ai_score": ai_score_map.get(acc, 0.0),
        })
    accounts_df = pd.DataFrame(acc_records).sort_values("account_risk_score", ascending=False).reset_index(drop=True)

    # --- Таблица сообществ ---
    comm_records = []
    for c_id, grp in accounts_df.groupby("community_id"):
        c_accs = set(grp["account"])
        c_tx = result_df[result_df["sender_account"].isin(c_accs) | result_df["receiver_account"].isin(c_accs)]
        comm_records.append({
            "community_id": int(c_id),
            "accounts_count": int(len(grp)),
            "high_risk_accounts": int((grp["risk_level"] == "High Risk").sum()),
            "medium_risk_accounts": int((grp["risk_level"] == "Medium Risk").sum()),
            "avg_risk_score": round(float(grp["account_risk_score"].mean()), 1),
            "max_risk_score": int(grp["account_risk_score"].max()),
            "tx_count": int(len(c_tx)),
            "total_volume": round(float(c_tx["amount"].sum()), 2),
        })
    communities_df = (
        pd.DataFrame(comm_records).sort_values("max_risk_score", ascending=False).reset_index(drop=True)
        if comm_records
        else pd.DataFrame(columns=[
            "community_id", "accounts_count", "high_risk_accounts", "medium_risk_accounts",
            "avg_risk_score", "max_risk_score", "tx_count", "total_volume",
        ])
    )

    patterns_df = (
        pd.DataFrame(detected_patterns)
        if detected_patterns
        else pd.DataFrame(columns=["type", "path", "tx_ids", "amount_start"])
    )

    clean_tx_df = result_df.drop(columns=["_row_uid"]).reset_index(drop=True)

    return {
        "transactions_df": clean_tx_df,
        "accounts_df": accounts_df,
        "communities_df": communities_df,
        "patterns_df": patterns_df,
        "graph": G,
        "community_map": community_map,
        "community_algo": community_algo,
        "ai_status": ai_status,
        "ai_anomalous_count": len(ai_anomalous_accounts),
    }


def build_graph_fig(
    G: nx.DiGraph,
    community_map: Dict[str, int],
    acc_risk_map: Dict[str, int],
    mode: str = "Весь граф",
    focus_acc: Optional[str] = None,
    max_nodes: int = 120,
) -> Tuple[go.Figure, str]:
    """Строит граф транзакций в едином тёмном стиле."""
    if G.number_of_nodes() == 0:
        return go.Figure(), "Граф пуст."

    note = ""
    if mode == "Окрестность счёта (до 2 шагов)" and focus_acc and focus_acc in G:
        hop1 = {focus_acc} | set(G.predecessors(focus_acc)) | set(G.successors(focus_acc))
        hop2 = set(hop1)
        for u in list(hop1):
            hop2.update(G.predecessors(u))
            hop2.update(G.successors(u))
        sub = G.subgraph(hop2).copy()
        note = f"Окрестность счёта {focus_acc} (до 2 шагов): {sub.number_of_nodes()} узлов, {sub.number_of_edges()} рёбер."
    else:
        if G.number_of_nodes() > max_nodes:
            top_nodes = sorted(
                G.nodes(),
                key=lambda x: (acc_risk_map.get(x, 0), G.in_degree(x) + G.out_degree(x)),
                reverse=True,
            )[:max_nodes]
            sub = G.subgraph(top_nodes).copy()
            note = f"Отображены топ-{max_nodes} счетов из {G.number_of_nodes()} по риску и связности."
        else:
            sub = G.copy()
            note = f"Полный граф: {sub.number_of_nodes()} счетов, {sub.number_of_edges()} связей."

    pos = nx.spring_layout(sub, seed=42, k=1.2 / max(1.0, np.sqrt(max(sub.number_of_nodes(), 1))))

    ex, ey, hx, hy, htext = [], [], [], [], []
    for u, v, d in sub.edges(data=True):
        x0, y0 = float(pos[u][0]), float(pos[u][1])
        x1, y1 = float(pos[v][0]), float(pos[v][1])
        ex.extend([x0, x1, None])
        ey.extend([y0, y1, None])
        hx.append(0.5 * (x0 + x1))
        hy.append(0.5 * (y0 + y1))
        htext.append(
            f"{u} → {v}<br>Операций: {d.get('count', 1)} | Сумма: {d.get('weight', 0):,.2f} | Макс. риск: {d.get('max_risk', 0)}"
        )

    edge_trace = go.Scatter(
        x=ex, y=ey, mode="lines", hoverinfo="none",
        line=dict(width=1.2, color="rgba(139, 148, 158, 0.45)"),
    )
    edge_hover = go.Scatter(
        x=hx, y=hy, mode="markers", hoverinfo="text", text=htext,
        marker=dict(size=7, color="rgba(88, 166, 255, 0.01)"),
    )

    nx_list, ny_list, n_text, n_color, n_size = [], [], [], [], []
    for node in sub.nodes():
        x, y = float(pos[node][0]), float(pos[node][1])
        nx_list.append(x)
        ny_list.append(y)
        r_val = acc_risk_map.get(node, 0)
        n_color.append(r_val)
        n_size.append(10.0 + min(16.0, r_val * 0.15))
        n_text.append(
            f"Счёт: {node}<br>Риск: {r_val} ({get_risk_level(r_val)})<br>Сообщество: #{community_map.get(node, 0)}"
        )

    node_trace = go.Scatter(
        x=nx_list, y=ny_list, mode="markers", hoverinfo="text", text=n_text,
        marker=dict(
            showscale=True,
            colorscale=[[0.0, "#3FB950"], [0.4, "#D29922"], [0.7, "#F85149"], [1.0, "#FF7B72"]],
            cmin=0, cmax=100, color=n_color, size=n_size,
            line=dict(width=1.5, color="#0E1117"),
            colorbar=dict(title="Риск"),
        ),
    )

    fig = go.Figure(data=[edge_trace, edge_hover, node_trace])
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#161B22",
        margin=dict(l=10, r=10, t=25, b=10),
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig, note


# =============================================================================
# 5. ИНТЕРФЕЙС STREAMLIT (ЕДИНЫЙ ТЁМНЫЙ ДИЗАЙН + БЕЙДЖИ + ЭКСПОРТ)
# =============================================================================
st.title("🔍 TRACE Lite | Synapse")
st.markdown(
    '<div class="disclaimer-box">'
    "<b>Аналитический прототип (QUATATHON 2027):</b> оценка риска транзакций и счетов по правилам "
    "поведения, денежным потокам (циклы, Multi-hop, Splitting, быстрый транзит), графовым сообществам "
    "и модели <code>IsolationForest</code>. Результаты носят аналитический характер для приоритезации проверки."
    "</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Источник данных")
    uploaded_file = st.file_uploader("Загрузить CSV", type=["csv"])
    use_demo = st.checkbox("Демо-набор (1 000 операций)", value=uploaded_file is None)

    st.divider()
    st.header("Фильтры и поиск")
    selected_levels = st.multiselect(
        "Уровень риска",
        options=["Low Risk", "Medium Risk", "High Risk"],
        default=["Low Risk", "Medium Risk", "High Risk"],
    )
    min_score = st.slider("Минимальный риск-балл", 0, 100, 0)
    search_q = st.text_input("Поиск (ID, счёт, город, причина)", "").strip()

raw_bytes: Optional[bytes] = None
source_title = ""
if uploaded_file is not None and not use_demo:
    raw_bytes = uploaded_file.getvalue()
    source_title = f"Файл: {uploaded_file.name}"
elif use_demo:
    raw_bytes = generate_demo_csv()
    source_title = "Демо-данные (seed=42, 1 000 строк)"

if raw_bytes is None:
    st.info("Загрузите CSV-файл или отметьте «Демо-набор (1 000 операций)» в боковой панели.")
    st.stop()

file_hash = compute_sha256(raw_bytes)
df_clean, err_msg, prep_stats = preprocess_dataframe(raw_bytes)
if err_msg or df_clean is None:
    st.error(err_msg or "Ошибка обработки файла.")
    st.stop()

res = run_trace_analysis(df_clean)
tx_df: pd.DataFrame = res["transactions_df"]
acc_df: pd.DataFrame = res["accounts_df"]
comm_df: pd.DataFrame = res["communities_df"]
pat_df: pd.DataFrame = res["patterns_df"]

filtered_tx = tx_df[
    tx_df["risk_level"].isin(selected_levels) & (tx_df["risk_score"] >= min_score)
].copy()
if search_q:
    ql = search_q.lower()
    cols_to_search = [
        c for c in ["transaction_id", "sender_account", "receiver_account", "city", "channel", "risk_reasons"]
        if c in filtered_tx.columns
    ]
    m = pd.Series(False, index=filtered_tx.index)
    for c in cols_to_search:
        m = m | filtered_tx[c].astype(str).str.lower().str.contains(ql, na=False)
    filtered_tx = filtered_tx[m]

st.caption(f"{source_title} · **SHA-256:** `{file_hash[:16]}...` · **AI:** {res['ai_status']}")

# KPI карточка
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Операций всего", f"{len(tx_df):,}")
k2.metric("High Risk", f"{int((tx_df['risk_level'] == 'High Risk').sum()):,}")
k3.metric("Medium Risk", f"{int((tx_df['risk_level'] == 'Medium Risk').sum()):,}")
k4.metric("Рисковых счетов", f"{int((acc_df['risk_level'] != 'Low Risk').sum()):,}")
k5.metric("Паттернов найдено", f"{len(pat_df):,}")

tabs = st.tabs([
    "Dashboard",
    "Transactions",
    "Accounts",
    "Patterns & Graph",
    "Communities & AI",
    "Integrity & Export",
])

# --- TAB 1: DASHBOARD ---
with tabs[0]:
    c_left, c_right = st.columns(2)
    with c_left:
        lvl_df = (
            tx_df["risk_level"]
            .value_counts()
            .reindex(["Low Risk", "Medium Risk", "High Risk"], fill_value=0)
            .reset_index()
        )
        lvl_df.columns = ["risk_level", "count"]
        fig_bar = px.bar(
            lvl_df, x="risk_level", y="count", color="risk_level",
            title="Распределение операций по уровню риска",
            color_discrete_map={"Low Risk": "#3FB950", "Medium Risk": "#D29922", "High Risk": "#F85149"},
            template="plotly_dark",
        )
        fig_bar.update_layout(paper_bgcolor="#0E1117", plot_bgcolor="#161B22", showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_right:
        daily = (
            tx_df.assign(day=tx_df["timestamp"].dt.floor("D"))
            .groupby("day", as_index=False)["amount"].sum()
        )
        fig_line = px.line(
            daily, x="day", y="amount", markers=True,
            title="Объём переводов по дням (UTC)",
            template="plotly_dark",
        )
        fig_line.update_traces(line=dict(color="#58A6FF", width=2.5))
        fig_line.update_layout(paper_bgcolor="#0E1117", plot_bgcolor="#161B22")
        st.plotly_chart(fig_line, use_container_width=True)

    st.markdown("**Топ-10 операций по риск-баллу**")
    for _, r_item in tx_df.sort_values("risk_score", ascending=False).head(10).iterrows():
        badge = risk_badge_html(str(r_item["risk_level"]), int(r_item["risk_score"]))
        st.markdown(
            f'<div class="section-card">'
            f"<b>{r_item['transaction_id']}</b> · {r_item['sender_account']} → {r_item['receiver_account']} · "
            f"<b>{r_item['amount']:,.2f}</b> · {badge}<br>"
            f"<span style='color:#8B949E;font-size:0.88rem;'>{r_item['risk_reasons']}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

# --- TAB 2: TRANSACTIONS ---
with tabs[1]:
    st.caption(f"Найдено операций: {len(filtered_tx):,} из {len(tx_df):,}")
    show_cols = [
        c for c in [
            "transaction_id", "timestamp", "sender_account", "receiver_account",
            "amount", "channel", "city", "risk_score", "risk_level", "risk_reasons",
        ]
        if c in filtered_tx.columns
    ]
    st.dataframe(filtered_tx[show_cols], use_container_width=True, hide_index=True)

# --- TAB 3: ACCOUNTS ---
with tabs[2]:
    acc_show = acc_df.copy()
    if search_q:
        ql = search_q.lower()
        acc_show = acc_show[
            acc_show["account"].str.lower().str.contains(ql, na=False)
            | acc_show["signals"].str.lower().str.contains(ql, na=False)
        ]
    st.dataframe(acc_show, use_container_width=True, hide_index=True)

# --- TAB 4: PATTERNS & GRAPH ---
with tabs[3]:
    st.markdown("**Выявленные потоковые структуры**")
    if pat_df.empty:
        st.info("Потоковые паттерны по текущим параметрам не обнаружены.")
    else:
        st.dataframe(pat_df, use_container_width=True, hide_index=True)

    st.markdown("**Граф денежных потоков**")
    acc_risk_map = dict(zip(acc_df["account"], acc_df["account_risk_score"]))
    gm1, gm2 = st.columns([1, 2])
    with gm1:
        g_mode = st.radio("Режим графа", ["Весь граф", "Окрестность счёта (до 2 шагов)"])
    with gm2:
        f_acc = st.selectbox(
            "Счёт для окрестности",
            options=acc_df["account"].tolist() if not acc_df.empty else [""],
            disabled=(g_mode != "Окрестность счёта (до 2 шагов)"),
        )
    fig_g, g_note = build_graph_fig(
        res["graph"], res["community_map"], acc_risk_map,
        mode=g_mode, focus_acc=f_acc if g_mode == "Окрестность счёта (до 2 шагов)" else None,
    )
    st.caption(g_note)
    if len(fig_g.data) > 0:
        st.plotly_chart(fig_g, use_container_width=True)

# --- TAB 5: COMMUNITIES & AI ---
with tabs[4]:
    st.markdown(f"**Сообщества ({res['community_algo']})**")
    st.dataframe(comm_df, use_container_width=True, hide_index=True)

    st.markdown("**AI-аномалии (IsolationForest)**")
    st.caption(res["ai_status"])
    ai_only = acc_df[acc_df["ai_anomalous"]]
    if ai_only.empty:
        st.info("Аномальные по IsolationForest счета не выявлены.")
    else:
        st.dataframe(ai_only, use_container_width=True, hide_index=True)

# --- TAB 6: INTEGRITY & EXPORT ---
with tabs[5]:
    st.markdown(f"**SHA-256 исходного файла:** `{file_hash}`")
    st.json({
        "initial_rows": prep_stats["initial_rows"],
        "valid_rows": len(tx_df),
        "dropped_invalid": prep_stats["dropped_invalid"],
        "duplicate_ids": prep_stats["duplicate_ids"],
        "column_map": prep_stats["col_map"],
    })

    exp_tx = tx_df.copy()
    exp_tx["risk_components"] = exp_tx["risk_components"].apply(lambda x: json.dumps(x, ensure_ascii=False))
    c_ex1, c_ex2 = st.columns(2)
    with c_ex1:
        st.download_button(
            "Скачать транзакции с оценкой риска (CSV)",
            data=exp_tx.to_csv(index=False).encode("utf-8-sig"),
            file_name="trace_lite_transactions.csv",
            mime="text/csv",
        )
    with c_ex2:
        st.download_button(
            "Скачать профиль счетов (CSV)",
            data=acc_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="trace_lite_accounts.csv",
            mime="text/csv",
        )
