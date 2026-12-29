import hashlib
import io
import json
from datetime import timedelta
from typing import Dict, List, Optional, Set, Tuple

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
    "risk_levels": {
        "low_max": 39,
        "medium_max": 69,
    },
    "weights": {
        "unusually_large": 22,       # Сигнал 1: Необычно крупная сумма относительно истории отправителя
        "night_time": 8,              # Сигнал 2: Ночное время (00:00 - 05:59 UTC)
        "rapid_transfers": 12,       # Сигнал 3: Быстрые переводы (>= 3 исходящих за 10 мин)
        "new_account_large": 12,     # Сигнал 4: Первое появление счёта в файле за 24ч + крупная сумма
        "rapid_transit": 20,         # Сигнал 5: Быстрый транзит средств (>= 80% за 60 мин)
        "cycle_3": 20,               # Сигнал 6a: Замкнутый цикл A -> B -> C -> A
        "cycle_long": 18,            # Сигнал 6b: Более длинный замкнутый цикл (4-5 узлов)
        "young_high_activity": 30,   # Сигнал 7: Известный возраст счёта <= 30 дней + высокая активность за 60 мин
        "ai_anomaly_max": 20,        # Сигнал 8: Нормализованный вклад IsolationForest (максимум)
        "multi_hop": 35,             # Алгоритм A: Multi-hop Pass-through (A -> B -> C -> D / E)
        "splitting": 35,             # Алгоритм B: Suspicious Splitting (SRC -> HUB -> >=3 получателей)
    },
    "context_caps": {
        "structure_bonus_max": 25.0,
        "overlap_bonus": 8.0,
        "account_context_max": 10.0,
    },
    "params": {
        "large_min_tx": 3,
        "large_median_mult": 5.0,
        "night_hours_utc": (0, 5),
        "rapid_window_min": 10,
        "rapid_min_count": 3,
        "new_acc_hours": 24,
        "new_acc_median_mult": 3.0,
        "transit_window_min": 60,
        "transit_min_ratio": 0.80,
        "cycle_window_hours": 24,
        "long_cycle_max_hops": 5,
        "long_cycle_max_branches": 6,
        "young_age_days": 30,
        "young_window_min": 60,
        "young_min_count": 3,
        "young_median_mult": 10.0,
        "multihop_window_min": 60,
        "multihop_ratio_min": 0.65,
        "multihop_ratio_max": 1.05,
        "multihop_min_young_interm": 2,
        "multihop_max_depth": 4,  # 3 прыжка = A -> B -> C -> D; 4 прыжка = A -> B -> C -> D -> E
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
        color: #2DD4BF !important;
        font-weight: 700;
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
    .info-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# =============================================================================
# 3. УТИЛИТЫ: ВАЛИДАЦИЯ, ХЕШИРОВАНИЕ, ДЕМО-ДАННЫЕ
# =============================================================================
def compute_sha256(data_bytes: bytes) -> str:
    """Вычисляет SHA-256 хеш исходных байтов файла."""
    return hashlib.sha256(data_bytes).hexdigest()


def normalize_columns(df: pd.DataFrame) -> Tuple[Optional[pd.DataFrame], List[str], Dict[str, str]]:
    """Нормализует имена столбцов через систему aliases (RU/EN)."""
    col_map: Dict[str, str] = {}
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


def _decode_csv_bytes(raw_bytes: bytes) -> Tuple[Optional[str], Optional[str]]:
    """Надёжно декодирует байты CSV (UTF-8 с BOM, UTF-8, CP1251, Latin-1)."""
    for enc in ("utf-8-sig", "utf-8", "cp1251", "latin-1"):
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return None, None


def preprocess_dataframe(raw_bytes: bytes) -> Tuple[Optional[pd.DataFrame], Optional[str], Dict]:
    """Безопасная загрузка и очистка CSV с сохранением исходного порядка и прозрачной статистикой."""
    stats: Dict = {
        "initial_rows": 0,
        "valid_rows": 0,
        "dropped_invalid": 0,
        "dropped_reasons": {
            "missing_or_empty_ids": 0,
            "invalid_amount_or_negative": 0,
            "invalid_timestamp": 0,
        },
        "duplicate_ids": 0,
        "missing_optional_cols": [],
        "unknown_age_rows": 0,
        "encoding": "unknown",
        "col_map": {},
    }

    if not raw_bytes or len(raw_bytes.strip()) == 0:
        return None, "Загруженный файл пуст.", stats

    decoded_text, enc = _decode_csv_bytes(raw_bytes)
    if decoded_text is None:
        return None, "Не удалось определить кодировку файла (поддерживаются UTF-8, CP1251, Latin-1).", stats
    stats["encoding"] = enc or "utf-8"

    read_err: Optional[str] = None
    df_raw: Optional[pd.DataFrame] = None
    for sep in (",", ";", "\t"):
        try:
            candidate = pd.read_csv(io.StringIO(decoded_text), sep=sep)
            if candidate.shape[1] >= 5 or sep == "\t":
                df_raw = candidate
                break
        except Exception as exc:
            read_err = str(exc)

    if df_raw is None:
        return None, f"Не удалось прочитать CSV-файл: {read_err or 'неизвестный формат'}.", stats

    if df_raw.empty:
        return None, "CSV-файл не содержит строк данных.", stats

    df, missing_req, col_map = normalize_columns(df_raw)
    stats["col_map"] = col_map
    if missing_req:
        return (
            None,
            f"Отсутствуют обязательные колонки: {', '.join(missing_req)}. "
            "Поддерживаются английские и русские названия.",
            stats,
        )

    optional_cols = ["channel", "city", "sender_account_age_days"]
    stats["missing_optional_cols"] = [c for c in optional_cols if c not in df.columns]

    stats["initial_rows"] = int(len(df))
    df = df.copy()
    df["_orig_idx"] = np.arange(len(df), dtype=int)

    df["transaction_id"] = df["transaction_id"].astype(str).str.strip()
    df["sender_account"] = df["sender_account"].astype(str).str.strip()
    df["receiver_account"] = df["receiver_account"].astype(str).str.strip()

    non_empty_tx_mask = df["transaction_id"].ne("") & df["transaction_id"].str.lower().ne("nan")
    stats["duplicate_ids"] = int(df.loc[non_empty_tx_mask, "transaction_id"].duplicated().sum())

    # Преобразование суммы: убираем пробелы и заменяем запятую на точку
    cleaned_amount_str = (
        df["amount"]
        .astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    df["amount"] = pd.to_numeric(cleaned_amount_str, errors="coerce")

    # Преобразование даты/времени в UTC
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)

    # Возраст счёта: сохраняем NaN если неизвестен; отрицательный возраст считаем некорректным значением
    if "sender_account_age_days" in df.columns:
        age_num = pd.to_numeric(
            df["sender_account_age_days"].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
        age_num = age_num.where(age_num >= 0, np.nan)
        df["sender_account_age_days"] = age_num
    else:
        df["sender_account_age_days"] = np.nan

    ids_ok = (
        df["transaction_id"].ne("")
        & df["transaction_id"].str.lower().ne("nan")
        & df["sender_account"].ne("")
        & df["sender_account"].str.lower().ne("nan")
        & df["receiver_account"].ne("")
        & df["receiver_account"].str.lower().ne("nan")
    )
    amt_ok = df["amount"].notna() & np.isfinite(df["amount"]) & (df["amount"] >= 0)
    ts_ok = df["timestamp"].notna()

    stats["dropped_reasons"]["missing_or_empty_ids"] = int((~ids_ok).sum())
    stats["dropped_reasons"]["invalid_amount_or_negative"] = int((~amt_ok).sum())
    stats["dropped_reasons"]["invalid_timestamp"] = int((~ts_ok).sum())

    valid_mask = ids_ok & amt_ok & ts_ok
    stats["dropped_invalid"] = int((~valid_mask).sum())

    df_clean = df.loc[valid_mask].copy()
    stats["valid_rows"] = int(len(df_clean))

    if df_clean.empty:
        return (
            None,
            "После проверки типов и фильтрации некорректных/отрицательных значений не осталось валидных транзакций.",
            stats,
        )

    stats["unknown_age_rows"] = int(df_clean["sender_account_age_days"].isna().sum())

    if "channel" in df_clean.columns:
        df_clean["channel"] = df_clean["channel"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    else:
        df_clean["channel"] = "Unknown"

    if "city" in df_clean.columns:
        df_clean["city"] = df_clean["city"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    else:
        df_clean["city"] = "Unknown"

    return df_clean, None, stats


def generate_demo_csv() -> bytes:
    """Генерирует воспроизводимый демонстрационный CSV на ровно 1000 транзакций."""
    rng = np.random.default_rng(42)
    base_time = pd.Timestamp("2026-12-01 08:00:00", tz="UTC")
    accounts = [f"ACC_{i:04d}" for i in range(1, 121)]
    channels = ["Mobile App", "Web Banking", "ATM", "P2P Card"]
    cities = ["Almaty", "Astana", "Shymkent", "Kyzylorda", "Karaganda"]

    rows = []
    tx_counter = 1

    # 950 фоновых транзакций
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

    # Multi-hop pass-through: M1 -> M2 -> M3 -> M4 (в пределах 60 мин, молодые промежуточные счета)
    t_mh = base_time + timedelta(days=3, hours=14)
    rows.append([f"TX{tx_counter:05d}", "ACC_MH_1", "ACC_MH_2", 150000.0, t_mh.isoformat(), "Web Banking", "Astana", 15]); tx_counter += 1
    rows.append([f"TX{tx_counter:05d}", "ACC_MH_2", "ACC_MH_3", 142000.0, (t_mh + timedelta(minutes=15)).isoformat(), "Web Banking", "Astana", 12]); tx_counter += 1
    rows.append([f"TX{tx_counter:05d}", "ACC_MH_3", "ACC_MH_4", 136000.0, (t_mh + timedelta(minutes=30)).isoformat(), "Web Banking", "Almaty", 10]); tx_counter += 1

    # Suspicious Splitting: SRC -> HUB -> {OUT1, OUT2, OUT3} (ночь UTC + молодые получатели)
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


def _find_long_cycles(
    edges_by_sender: Dict[str, List[Tuple[pd.Timestamp, str, int]]],
    max_hops: int,
    window: timedelta,
    max_branches: int,
) -> List[Tuple[List[str], List[int]]]:
    """Ищет замкнутые циклы длины 4..max_hops с ограничением ветвления для предсказуемого времени работы."""
    found: List[Tuple[List[str], List[int]]] = []
    seen_tx_sets: Set[Tuple[int, ...]] = set()

    for start_acc, first_edges in edges_by_sender.items():
        for t0, n1, i0 in first_edges[:max_branches]:
            if n1 == start_acc:
                continue

            def dfs(curr_acc: str, curr_t: pd.Timestamp, path_accs: List[str], path_idxs: List[int]) -> None:
                if len(found) >= 200:
                    return
                if len(path_idxs) >= max_hops:
                    return
                for t_next, nxt_acc, tx_i in edges_by_sender.get(curr_acc, [])[:max_branches]:
                    if t_next < curr_t or (t_next - t0) > window:
                        continue
                    new_idxs = path_idxs + [tx_i]
                    if nxt_acc == start_acc and len(new_idxs) >= 4:
                        key = tuple(sorted(new_idxs))
                        if key not in seen_tx_sets:
                            seen_tx_sets.add(key)
                            found.append((path_accs + [nxt_acc], new_idxs))
                    elif nxt_acc not in path_accs and len(new_idxs) < max_hops:
                        dfs(nxt_acc, t_next, path_accs + [nxt_acc], new_idxs)

            dfs(n1, t0, [start_acc, n1], [i0])

    return found


def run_trace_analysis(df: pd.DataFrame) -> Dict:
    """Выполняет детерминированный анализ транзакций, счетов, AI-модели, паттернов, графа и сообществ."""
    p = CONFIG["params"]
    w = CONFIG["weights"]
    caps = CONFIG["context_caps"]

    # Детерминированная сортировка для независимости от исходного порядка строк CSV
    work = (
        df.copy()
        .sort_values(["timestamp", "transaction_id", "_orig_idx"], kind="mergesort")
        .reset_index(drop=True)
    )
    n = len(work)

    # Индивидуальные сигналы на транзакцию: {signal_key: (weight, explanation)}
    signals_per_tx: List[Dict[str, Tuple[float, str]]] = [{} for _ in range(n)]
    # Структурный контекст на транзакцию: {pattern_key: (bonus_points, role_label, reason)}
    struct_per_tx: List[Dict[str, Tuple[float, str, str]]] = [{} for _ in range(n)]

    def add_signal(idx: int, key: str, weight: float, reason: str) -> None:
        if key not in signals_per_tx[idx]:
            signals_per_tx[idx][key] = (float(weight), reason)

    def add_struct_role(idx: int, pat_key: str, bonus: float, role: str, reason: str) -> None:
        prev = struct_per_tx[idx].get(pat_key)
        if prev is None or bonus > prev[0]:
            struct_per_tx[idx][pat_key] = (float(bonus), role, reason)

    global_median = float(work["amount"].median()) if n > 0 else 0.0

    # Известный возраст счёта (никогда не подменяем NaN нулём)
    known_age: Dict[str, float] = (
        work.dropna(subset=["sender_account_age_days"])
        .groupby("sender_account")["sender_account_age_days"]
        .min()
        .to_dict()
    )

    # --- Сигнал 1: Unusually Large Transaction ---
    sender_counts = work.groupby("sender_account")["amount"].transform("count")
    sender_medians = work.groupby("sender_account")["amount"].transform("median")
    s1_mask = (
        (sender_counts >= p["large_min_tx"])
        & (sender_medians > 0)
        & (work["amount"] >= sender_medians * p["large_median_mult"])
    )
    for idx in work.index[s1_mask]:
        add_signal(
            idx,
            "unusually_large",
            w["unusually_large"],
            f"Сумма ({work.at[idx, 'amount']:,.2f}) в >= {p['large_median_mult']}x выше медианы отправителя.",
        )

    # --- Сигнал 2: Night-time Transaction (00:00 - 05:59 UTC) ---
    hours = work["timestamp"].dt.hour
    s2_mask = (hours >= p["night_hours_utc"][0]) & (hours <= p["night_hours_utc"][1])
    for idx in work.index[s2_mask]:
        add_signal(idx, "night_time", w["night_time"], "Перевод совершён в ночное окно (00:00–05:59 UTC).")

    # --- Сигнал 3: Rapid Transfers (>= 3 исходящих за 10 минут) ---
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
                        idxs[k],
                        "rapid_transfers",
                        w["rapid_transfers"],
                        f"Серия из >= {p['rapid_min_count']} исходящих переводов отправителя за {p['rapid_window_min']} мин.",
                    )

    # --- Сигнал 4: New Account (в окне наблюдения файла) + Large Transaction ---
    first_seen = (
        pd.concat([
            work[["sender_account", "timestamp"]].rename(columns={"sender_account": "acc"}),
            work[["receiver_account", "timestamp"]].rename(columns={"receiver_account": "acc"}),
        ])
        .groupby("acc")["timestamp"]
        .min()
    )
    first_seen_map = first_seen.to_dict()
    new_acc_win = timedelta(hours=p["new_acc_hours"])
    for idx, row in work.iterrows():
        t0 = first_seen_map.get(row["sender_account"])
        if t0 is not None and (row["timestamp"] - t0) <= new_acc_win:
            if global_median > 0 and row["amount"] >= global_median * p["new_acc_median_mult"]:
                add_signal(
                    idx,
                    "new_account_large",
                    w["new_account_large"],
                    f"Счёт впервые появился в данных в пределах {p['new_acc_hours']}ч и отправил крупную сумму.",
                )

    # --- Сигнал 5: Rapid Transit (сопоставление входящего и исходящего потоков за 60 мин) ---
    transit_win = timedelta(minutes=p["transit_window_min"])
    incoming_by_acc: Dict[str, List[Tuple[pd.Timestamp, float, int]]] = {}
    for idx, row in work.iterrows():
        incoming_by_acc.setdefault(row["receiver_account"], []).append(
            (row["timestamp"], float(row["amount"]), idx)
        )

    used_incoming_idx: Set[int] = set()
    for acc, out_grp in work.groupby("sender_account", sort=False):
        in_list = incoming_by_acc.get(acc, [])
        if not in_list:
            continue
        for out_idx, out_row in out_grp.iterrows():
            t_out = out_row["timestamp"]
            amt_out = float(out_row["amount"])
            if amt_out <= 0:
                continue
            best_j: Optional[int] = None
            best_in_idx: Optional[int] = None
            best_diff = float("inf")
            for j, (t_in, amt_in, in_idx) in enumerate(in_list):
                if t_in > t_out:
                    break
                if (t_out - t_in) > transit_win:
                    continue
                if in_idx in used_incoming_idx or amt_in <= 0:
                    continue
                if amt_out >= amt_in * p["transit_min_ratio"]:
                    rel_diff = abs(amt_out - amt_in) / amt_in
                    if rel_diff < best_diff:
                        best_diff = rel_diff
                        best_j = j
                        best_in_idx = in_idx
            if best_j is not None and best_in_idx is not None:
                used_incoming_idx.add(best_in_idx)
                add_signal(
                    out_idx,
                    "rapid_transit",
                    w["rapid_transit"],
                    f"Быстрый транзит: переведено >= {int(p['transit_min_ratio']*100)}% недавно полученной суммы за {p['transit_window_min']} мин.",
                )

    # --- Сигнал 6: Cycle Detection (A -> B -> C -> A + длинные циклы) ---
    cycle_win = timedelta(hours=p["cycle_window_hours"])
    edges_by_sender: Dict[str, List[Tuple[pd.Timestamp, str, int]]] = {}
    for idx, row in work.iterrows():
        edges_by_sender.setdefault(row["sender_account"], []).append(
            (row["timestamp"], row["receiver_account"], idx)
        )

    detected_patterns: List[Dict] = []
    seen_cycle3_sets: Set[Tuple[int, int, int]] = set()

    for a, e1_list in edges_by_sender.items():
        for t1, b, i1 in e1_list:
            if b == a:
                continue
            for t2, c, i2 in edges_by_sender.get(b, []):
                if t2 < t1 or (t2 - t1) > cycle_win or c in (a, b):
                    continue
                for t3, d, i3 in edges_by_sender.get(c, []):
                    if d == a and t3 >= t2 and (t3 - t1) <= cycle_win:
                        tx_tuple = tuple(sorted((i1, i2, i3)))
                        reason_cyc = f"Цикл A→B→C→A ({a}→{b}→{c}→{a}) в пределах {p['cycle_window_hours']}ч."
                        add_signal(i1, "cycle_3", w["cycle_3"], reason_cyc)
                        add_signal(i2, "cycle_3", w["cycle_3"], reason_cyc)
                        add_signal(i3, "cycle_3", w["cycle_3"], reason_cyc)
                        add_struct_role(i1, "cycle_3", 6.0, "cycle_start", reason_cyc)
                        add_struct_role(i2, "cycle_3", 8.0, "cycle_mid", reason_cyc)
                        add_struct_role(i3, "cycle_3", 8.0, "cycle_close", reason_cyc)
                        if tx_tuple not in seen_cycle3_sets:
                            seen_cycle3_sets.add(tx_tuple)
                            detected_patterns.append({
                                "pattern_type": "Cycle (3-hop)",
                                "path": f"{a} → {b} → {c} → {a}",
                                "tx_ids": [
                                    work.at[i1, "transaction_id"],
                                    work.at[i2, "transaction_id"],
                                    work.at[i3, "transaction_id"],
                                ],
                                "tx_count": 3,
                                "initial_amount": round(float(work.at[i1, "amount"]), 2),
                            })
                        break

    long_cycles = _find_long_cycles(
        edges_by_sender=edges_by_sender,
        max_hops=p["long_cycle_max_hops"],
        window=cycle_win,
        max_branches=p["long_cycle_max_branches"],
    )
    for path_nodes, tx_idxs in long_cycles:
        reason_lc = f"Замкнутый цикл ({' → '.join(path_nodes)}) в пределах {p['cycle_window_hours']}ч."
        for pos, ix in enumerate(tx_idxs):
            add_signal(ix, "cycle_long", w["cycle_long"], reason_lc)
            role = "cycle_long_close" if pos == len(tx_idxs) - 1 else "cycle_long_hop"
            add_struct_role(ix, "cycle_long", 7.0, role, reason_lc)
        detected_patterns.append({
            "pattern_type": f"Cycle ({len(tx_idxs)}-hop)",
            "path": " → ".join(path_nodes),
            "tx_ids": [work.at[ix, "transaction_id"] for ix in tx_idxs],
            "tx_count": len(tx_idxs),
            "initial_amount": round(float(work.at[tx_idxs[0], "amount"]), 2),
        })

    # --- Сигнал 7: Young Account (известный возраст <= 30 дней) + High Activity ---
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
                            idxs[k],
                            "young_high_activity",
                            w["young_high_activity"],
                            f"Счёт с известным возрастом {int(age)} дн. (<= {p['young_age_days']}) совершил >= {p['young_min_count']} переводов за {p['young_window_min']} мин.",
                        )

    # --- Алгоритм A: Multi-hop Pass-through (A -> B -> C -> D / E) ---
    mh_win = timedelta(minutes=p["multihop_window_min"])
    seen_mh_sets: Set[Tuple[int, ...]] = set()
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

                    # Собираем цепочку 3 прыжков (A->B->C->D) и при наличии — 4-й прыжок (A->B->C->D->E)
                    chain_accs = [a, b, c, d]
                    chain_idxs = [i1, i2, i3]
                    if p["multihop_max_depth"] >= 4:
                        for t4, e_node, i4 in edges_by_sender.get(d, []):
                            if t4 < t3 or (t4 - t1) > mh_win or e_node in (a, b, c, d):
                                continue
                            amt4 = float(work.at[i4, "amount"])
                            if amt3 > 0 and (p["multihop_ratio_min"] <= amt4 / amt3 <= p["multihop_ratio_max"]):
                                chain_accs.append(e_node)
                                chain_idxs.append(i4)
                                break

                    mid_accs = chain_accs[1:-1]
                    known_mid_ages = [known_age[m] for m in mid_accs if m in known_age and not pd.isna(known_age[m])]
                    young_mid_count = sum(1 for ag in known_mid_ages if ag <= p["young_age_days"])

                    # Если возраст промежуточных счетов известен, проверяем порог молодых счетов;
                    # если возраст неизвестен (NaN), не блокируем обнаружение цепочки и отражаем это в описании.
                    if len(known_mid_ages) > 0 and young_mid_count < p["multihop_min_young_interm"]:
                        continue

                    tx_key = tuple(sorted(chain_idxs))
                    age_note = (
                        f"молодых промежуточных счетов: {young_mid_count}/{len(known_mid_ages)} известных"
                        if known_mid_ages
                        else "возраст промежуточных счетов неизвестен (NaN)"
                    )
                    reason_mh = (
                        f"Multi-hop цепочка {' → '.join(chain_accs)} за <= {p['multihop_window_min']} мин "
                        f"(сохранение сумм {int(p['multihop_ratio_min']*100)}–{int(p['multihop_ratio_max']*100)}%, {age_note})."
                    )
                    for step_pos, ix in enumerate(chain_idxs):
                        add_signal(ix, "multi_hop", w["multi_hop"], reason_mh)
                        if step_pos == 0:
                            role, bonus = "multihop_origin", 10.0
                        elif step_pos == len(chain_idxs) - 1:
                            role, bonus = "multihop_exit", 12.0
                        else:
                            role, bonus = "multihop_relay", 15.0
                        add_struct_role(ix, "multi_hop", bonus, role, reason_mh)

                    if tx_key not in seen_mh_sets:
                        seen_mh_sets.add(tx_key)
                        detected_patterns.append({
                            "pattern_type": "Multi-hop Pass-through",
                            "path": " → ".join(chain_accs),
                            "tx_ids": [work.at[ix, "transaction_id"] for ix in chain_idxs],
                            "tx_count": len(chain_idxs),
                            "initial_amount": round(amt1, 2),
                        })

    # --- Алгоритм B: Suspicious Splitting (SRC -> HUB -> >= 3 уникальных получателей) ---
    sp_win = timedelta(minutes=p["split_window_min"])
    seen_sp_sets: Set[Tuple[int, ...]] = set()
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
            # Для каждого уникального получателя берём перевод с наибольшим соответствием суммы (или первый по времени)
            unique_recv: Dict[str, Tuple[pd.Timestamp, int, float]] = {}
            for t_o, r_o, i_o, a_o in cand:
                if r_o not in unique_recv:
                    unique_recv[r_o] = (t_o, i_o, a_o)

            if len(unique_recv) < p["split_min_receivers"]:
                continue

            total_out = sum(v[2] for v in unique_recv.values())
            ratio = total_out / amt_in
            if not (p["split_ratio_min"] <= ratio <= p["split_ratio_max"]):
                continue

            known_out_ages = [known_age[r_o] for r_o in unique_recv.keys() if r_o in known_age and not pd.isna(known_age[r_o])]
            young_out_count = sum(1 for ag in known_out_ages if ag <= p["young_age_days"])
            if len(known_out_ages) > 0 and young_out_count < p["split_min_young_out"]:
                continue

            out_idxs = [v[1] for v in unique_recv.values()]
            all_sp_idxs = [in_idx] + out_idxs
            tx_key = tuple(sorted(all_sp_idxs))

            reason_sp = (
                f"Suspicious Splitting через {hub}: распределено {ratio*100:.0f}% входящей суммы "
                f"между {len(unique_recv)} получателями за {p['split_window_min']} мин."
            )
            add_signal(in_idx, "splitting", w["splitting"], reason_sp)
            add_struct_role(in_idx, "splitting", 12.0, "splitting_hub_in", reason_sp)
            for o_ix in out_idxs:
                add_signal(o_ix, "splitting", w["splitting"], reason_sp)
                add_struct_role(o_ix, "splitting", 15.0, "splitting_branch_out", reason_sp)

            if tx_key not in seen_sp_sets:
                seen_sp_sets.add(tx_key)
                detected_patterns.append({
                    "pattern_type": "Suspicious Splitting",
                    "path": f"IN → {hub} → {len(unique_recv)} получателей",
                    "tx_ids": [work.at[ix, "transaction_id"] for ix in all_sp_idxs],
                    "tx_count": len(all_sp_idxs),
                    "initial_amount": round(amt_in, 2),
                })

    # --- Сигнал 8: AI Anomaly Detection (Isolation Forest) ---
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
        age_median = float(work["sender_account_age_days"].median()) if work["sender_account_age_days"].notna().any() else 0.0
        acc_features["age_days"] = [
            float(known_age[a]) if (a in known_age and not pd.isna(known_age[a])) else age_median
            for a in all_accounts
        ]

    ai_status = "OK"
    ai_anomalous_accounts: Set[str] = set()
    ai_score_map: Dict[str, float] = {a: 0.0 for a in all_accounts}

    try:
        feat_cols = ["out_count", "out_sum", "unique_receivers", "in_count"]
        if has_age_col:
            feat_cols.append("age_days")

        feat_matrix = acc_features[feat_cols].astype(float)
        feat_std = float(feat_matrix.std().sum()) if len(feat_matrix) > 0 else 0.0

        if len(feat_matrix) < 5:
            ai_status = f"Недостаточно счетов для обучения IsolationForest ({len(feat_matrix)} < 5) — AI-сигнал не начисляется."
        elif feat_std == 0.0:
            ai_status = "Признаки счетов полностью идентичны (нулевая вариативность) — AI-аномалии не выделены."
        else:
            iso = IsolationForest(
                random_state=p["ai_random_state"],
                contamination=p["ai_contamination"],
            )
            preds = iso.fit_predict(feat_matrix.values)
            raw_scores = -iso.decision_function(feat_matrix.values)
            s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
            for acc_name, pred, r_sc in zip(feat_matrix.index, preds, raw_scores):
                norm_sc = (r_sc - s_min) / (s_max - s_min) if s_max > s_min else 0.0
                if pred == -1:
                    ai_anomalous_accounts.add(acc_name)
                    ai_score_map[acc_name] = round(
                        min(float(w["ai_anomaly_max"]), max(5.0, norm_sc * float(w["ai_anomaly_max"]))),
                        1,
                    )
            for idx, row in work.iterrows():
                s_acc = row["sender_account"]
                if s_acc in ai_anomalous_accounts:
                    add_signal(
                        idx,
                        "ai_anomaly",
                        ai_score_map[s_acc],
                        f"AI-сигнал (IsolationForest, +{ai_score_map[s_acc]}): статистически необычный профиль отправителя.",
                    )
            ai_status = f"Модель обучена на {len(feat_matrix)} счетах; выделено аномальных счетов: {len(ai_anomalous_accounts)}."
    except Exception as exc:
        ai_status = f"AI-модель пропущена из-за ошибки ({exc}) — расчёт продолжен по правилам и паттернам."

    # --- Итоговый расчёт оценки риска с учётом графового контекста и пересечений ---
    risk_scores: List[int] = []
    risk_levels: List[str] = []
    risk_reasons: List[str] = []
    risk_components: List[Dict[str, float]] = []
    base_scores: List[float] = []
    struct_bonuses: List[float] = []
    pattern_roles: List[str] = []

    for i in range(n):
        sig_dict = signals_per_tx[i]
        st_dict = struct_per_tx[i]

        b_score = float(sum(val[0] for val in sig_dict.values()))
        raw_struct = float(sum(val[0] for val in st_dict.values()))
        if len(st_dict) >= 2:
            raw_struct += float(caps["overlap_bonus"])
        s_bonus = min(float(caps["structure_bonus_max"]), raw_struct) if st_dict else 0.0

        # Контекст связей: небольшой бонус, если операция связана со структурным паттерном или аномальным счётом
        ctx_bonus = 0.0
        if (b_score > 0 or s_bonus > 0) and (
            s_bonus > 0
            or work.at[i, "sender_account"] in ai_anomalous_accounts
            or work.at[i, "receiver_account"] in ai_anomalous_accounts
        ):
            ctx_bonus = min(float(caps["account_context_max"]), 5.0 if s_bonus == 0 else 8.0)

        total_score = int(round(min(100.0, max(0.0, b_score + s_bonus + ctx_bonus))))

        comp_out: Dict[str, float] = {k: round(v[0], 1) for k, v in sig_dict.items()}
        if s_bonus > 0:
            comp_out["structure_context"] = round(s_bonus, 1)
        if ctx_bonus > 0:
            comp_out["flow_context"] = round(ctx_bonus, 1)

        reasons_list = [v[1] for v in sig_dict.values()]
        if len(st_dict) >= 2:
            reasons_list.append(
                f"Пересечение структурных паттернов ({', '.join(sorted(st_dict.keys()))}): учтён контекст пересечения."
            )
        if ctx_bonus > 0:
            reasons_list.append(f"Контекст связанных счетов/потоков: +{ctx_bonus:.0f} баллов.")

        base_scores.append(round(b_score, 1))
        struct_bonuses.append(round(s_bonus, 1))
        pattern_roles.append(", ".join(f"{k}:{v[1]}" for k, v in st_dict.items()) if st_dict else "none")
        risk_scores.append(total_score)
        risk_levels.append(get_risk_level(total_score))
        risk_reasons.append(" | ".join(reasons_list) if reasons_list else "Подозрительных сигналов не выявлено.")
        risk_components.append(comp_out)

    work["base_signal_score"] = base_scores
    work["structure_bonus"] = struct_bonuses
    work["pattern_roles"] = pattern_roles
    work["risk_score"] = risk_scores
    work["risk_level"] = risk_levels
    work["risk_reasons"] = risk_reasons
    work["risk_components"] = risk_components

    # Возвращаем исходный порядок строк из CSV
    result_df = work.sort_values("_orig_idx", kind="mergesort").drop(columns=["_orig_idx"]).reset_index(drop=True)

    # --- Построение ориентированного графа транзакций ---
    G = nx.DiGraph()
    for acc in all_accounts:
        G.add_node(acc)

    for _, row in result_df.iterrows():
        s = row["sender_account"]
        r = row["receiver_account"]
        amt = float(row["amount"])
        r_sc = int(row["risk_score"])
        if G.has_edge(s, r):
            G[s][r]["weight"] = round(float(G[s][r]["weight"]) + amt, 2)
            G[s][r]["count"] = int(G[s][r]["count"]) + 1
            G[s][r]["max_risk"] = max(int(G[s][r]["max_risk"]), r_sc)
        else:
            G.add_edge(s, r, weight=round(amt, 2), count=1, max_risk=r_sc)

    # --- Community Detection (Louvain -> Greedy Modularity fallback) ---
    undirected = G.to_undirected()
    community_map: Dict[str, int] = {}
    community_algo = "Louvain"

    if undirected.number_of_nodes() >= 2 and undirected.number_of_edges() >= 1:
        try:
            comms = list(nx.community.louvain_communities(undirected, seed=p["community_seed"]))
        except Exception:
            community_algo = "Greedy Modularity"
            comms = list(nx.community.greedy_modularity_communities(undirected))

        assigned: Set[str] = set()
        for c_id, nodes in enumerate(comms, start=1):
            for node in nodes:
                community_map[node] = c_id
                assigned.add(node)

        # Изолированные узлы получают отдельный кластер ID
        next_c_id = len(comms) + 1
        for node in sorted(undirected.nodes()):
            if node not in assigned:
                community_map[node] = next_c_id
                next_c_id += 1
    else:
        community_algo = "Single/Isolated Nodes"
        for idx_n, node in enumerate(sorted(undirected.nodes()), start=1):
            community_map[node] = idx_n

    # --- Агрегация по счетам (70% max + 30% mean) ---
    acc_records = []
    sent_grp = result_df.groupby("sender_account")
    recv_grp = result_df.groupby("receiver_account")

    pattern_tx_id_set: Set[str] = set()
    for pat in detected_patterns:
        pattern_tx_id_set.update(pat["tx_ids"])

    for acc in all_accounts:
        s_df = sent_grp.get_group(acc) if acc in sent_grp.groups else result_df.iloc[0:0]
        r_df = recv_grp.get_group(acc) if acc in recv_grp.groups else result_df.iloc[0:0]
        rel = pd.concat([s_df, r_df], ignore_index=True).drop_duplicates(subset=["_row_uid"] if "_row_uid" in result_df.columns else None)

        if len(rel) > 0:
            acc_risk = int(round(min(100.0, 0.7 * float(rel["risk_score"].max()) + 0.3 * float(rel["risk_score"].mean()))))
        else:
            acc_risk = 0

        counterparties = set(s_df["receiver_account"]).union(set(r_df["sender_account"]))
        all_sigs: Set[str] = set()
        for comp in rel["risk_components"]:
            all_sigs.update(comp.keys())

        in_patterns = bool(set(rel["transaction_id"]).intersection(pattern_tx_id_set))
        real_age = known_age.get(acc, np.nan)

        acc_records.append({
            "account": acc,
            "account_risk_score": acc_risk,
            "risk_level": get_risk_level(acc_risk),
            "account_age_days": None if pd.isna(real_age) else float(real_age),
            "first_seen_utc": str(first_seen_map[acc]) if acc in first_seen_map else "",
            "in_tx": int(len(r_df)),
            "out_tx": int(len(s_df)),
            "in_sum": round(float(r_df["amount"].sum()), 2),
            "out_sum": round(float(s_df["amount"].sum()), 2),
            "unique_counterparties": int(len(counterparties)),
            "in_flow_pattern": in_patterns,
            "ai_anomalous": acc in ai_anomalous_accounts,
            "ai_anomaly_score": ai_score_map.get(acc, 0.0),
            "signals": ", ".join(sorted(all_sigs)) if all_sigs else "none",
            "community_id": int(community_map.get(acc, 0)),
        })

    accounts_df = (
        pd.DataFrame(acc_records)
        .sort_values(["account_risk_score", "account"], ascending=[False, True])
        .reset_index(drop=True)
    )

    # --- Таблица сообществ ---
    comm_records = []
    for c_id, grp in accounts_df.groupby("community_id"):
        comm_acc_set = set(grp["account"])
        comm_tx = result_df[
            result_df["sender_account"].isin(comm_acc_set) | result_df["receiver_account"].isin(comm_acc_set)
        ]
        comm_records.append({
            "community_id": int(c_id),
            "accounts_count": int(len(grp)),
            "high_risk_accounts": int((grp["risk_level"] == "High Risk").sum()),
            "medium_risk_accounts": int((grp["risk_level"] == "Medium Risk").sum()),
            "avg_account_risk": round(float(grp["account_risk_score"].mean()), 1),
            "max_account_risk": int(grp["account_risk_score"].max()),
            "tx_count": int(len(comm_tx)),
            "total_volume": round(float(comm_tx["amount"].sum()), 2),
        })

    communities_df = (
        pd.DataFrame(comm_records)
        .sort_values(["max_account_risk", "total_volume"], ascending=[False, False])
        .reset_index(drop=True)
        if comm_records
        else pd.DataFrame(columns=[
            "community_id", "accounts_count", "high_risk_accounts", "medium_risk_accounts",
            "avg_account_risk", "max_account_risk", "tx_count", "total_volume",
        ])
    )

    patterns_df = (
        pd.DataFrame(detected_patterns)
        if detected_patterns
        else pd.DataFrame(columns=["pattern_type", "path", "tx_ids", "tx_count", "initial_amount"])
    )

    return {
        "transactions_df": result_df,
        "accounts_df": accounts_df,
        "communities_df": communities_df,
        "patterns_df": patterns_df,
        "graph": G,
        "community_map": community_map,
        "community_algo": community_algo,
        "ai_status": ai_status,
        "ai_anomalous_count": len(ai_anomalous_accounts),
        "known_age_map": known_age,
    }


# =============================================================================
# 5. ВИЗУАЛИЗАЦИЯ ГРАФА (ВЕСЬ ГРАФ / ОКРЕСТНОСТЬ ДО 2 ШАГОВ)
# =============================================================================
def _build_ego_2hop_subgraph(G: nx.DiGraph, center_node: str) -> nx.DiGraph:
    """Формирует направленный подграф окрестности счёта до 2 шагов (входящие и исходящие)."""
    if center_node not in G:
        return nx.DiGraph()

    hop1: Set[str] = {center_node}
    for u, v in G.edges():
        if u == center_node or v == center_node:
            hop1.add(u)
            hop1.add(v)

    hop2: Set[str] = set(hop1)
    for u, v in G.edges():
        if u in hop1 or v in hop1:
            hop2.add(u)
            hop2.add(v)

    return G.subgraph(hop2).copy()


def build_graph_figure(
    G: nx.DiGraph,
    community_map: Dict[str, int],
    acc_risk_map: Dict[str, int],
    mode: str = "Весь граф",
    focus_account: Optional[str] = None,
    max_nodes_full: int = 150,
) -> Tuple[go.Figure, str]:
    """Строит интерактивный сетевой граф в Plotly с сохранением направленности и предупреждениями."""
    if G.number_of_nodes() == 0:
        return go.Figure(), "Граф пуст."

    warning_msg = ""
    if mode == "Окрестность счёта (до 2 шагов)" and focus_account:
        sub_g = _build_ego_2hop_subgraph(G, focus_account)
        if sub_g.number_of_nodes() == 0:
            return go.Figure(), f"Счёт {focus_account} не найден в графе."
        warning_msg = f"Режим окрестности (до 2 шагов) вокруг счёта {focus_account}: {sub_g.number_of_nodes()} узлов, {sub_g.number_of_edges()} направленных связей."
    else:
        if G.number_of_nodes() > max_nodes_full:
            ranked_nodes = sorted(
                G.nodes(),
                key=lambda node: (acc_risk_map.get(node, 0), G.in_degree(node) + G.out_degree(node)),
                reverse=True,
            )[:max_nodes_full]
            sub_g = G.subgraph(ranked_nodes).copy()
            warning_msg = (
                f"Граф содержит {G.number_of_nodes()} узлов; для читаемости визуализации отображены топ-{max_nodes_full} "
                "узлов по риску и связности. Все аналитические расчёты выполнены по полному графу."
            )
        else:
            sub_g = G.copy()
            warning_msg = f"Отображён полный граф: {sub_g.number_of_nodes()} узлов, {sub_g.number_of_edges()} направленных связей."

    pos = nx.spring_layout(sub_g, seed=42, k=1.35 / max(1.0, np.sqrt(max(sub_g.number_of_nodes(), 1))))

    edge_x: List[Optional[float]] = []
    edge_y: List[Optional[float]] = []
    arrow_x: List[float] = []
    arrow_y: List[float] = []
    edge_hover_x: List[float] = []
    edge_hover_y: List[float] = []
    edge_hover_text: List[str] = []

    for u, v, data in sub_g.edges(data=True):
        x0, y0 = float(pos[u][0]), float(pos[u][1])
        x1, y1 = float(pos[v][0]), float(pos[v][1])
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

        # Точка направления ближе к получателю
        ax = x0 + 0.78 * (x1 - x0)
        ay = y0 + 0.78 * (y1 - y0)
        arrow_x.append(ax)
        arrow_y.append(ay)

        mx = 0.5 * (x0 + x1)
        my = 0.5 * (y0 + y1)
        edge_hover_x.append(mx)
        edge_hover_y.append(my)
        edge_hover_text.append(
            f"{u} → {v}<br>"
            f"Операций: {data.get('count', 1)}<br>"
            f"Объём: {data.get('weight', 0.0):,.2f}<br>"
            f"Макс. риск ребра: {data.get('max_risk', 0)}"
        )

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.2, color="rgba(139, 148, 158, 0.45)"),
        hoverinfo="none",
        mode="lines",
        name="Переводы",
    )

    arrow_trace = go.Scatter(
        x=arrow_x,
        y=arrow_y,
        mode="markers",
        hoverinfo="none",
        marker=dict(symbol="diamond", size=5, color="#2DD4BF", opacity=0.75),
        name="Направление",
    )

    edge_mid_trace = go.Scatter(
        x=edge_hover_x,
        y=edge_hover_y,
        mode="markers",
        hoverinfo="text",
        text=edge_hover_text,
        marker=dict(size=7, color="rgba(45, 212, 191, 0.01)"),
        name="Детали связи",
    )

    node_x: List[float] = []
    node_y: List[float] = []
    node_text: List[str] = []
    node_color: List[int] = []
    node_size: List[float] = []

    for node in sub_g.nodes():
        x, y = float(pos[node][0]), float(pos[node][1])
        node_x.append(x)
        node_y.append(y)
        comm = community_map.get(node, 0)
        r_val = acc_risk_map.get(node, 0)
        node_color.append(r_val)
        node_size.append(10.0 + min(18.0, r_val * 0.16))

        in_sum = sum(d.get("weight", 0.0) for _, _, d in sub_g.in_edges(node, data=True))
        out_sum = sum(d.get("weight", 0.0) for _, _, d in sub_g.out_edges(node, data=True))
        node_text.append(
            f"Счёт: {node}<br>"
            f"Риск счёта: {r_val} ({get_risk_level(r_val)})<br>"
            f"Сообщество: #{comm}<br>"
            f"Входящий объём (в подграфе): {in_sum:,.2f}<br>"
            f"Исходящий объём (в подграфе): {out_sum:,.2f}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hoverinfo="text",
        text=node_text,
        marker=dict(
            showscale=True,
            colorscale=[[0.0, "#3FB950"], [0.4, "#D29922"], [0.7, "#F85149"], [1.0, "#FF453A"]],
            cmin=0,
            cmax=100,
            color=node_color,
            size=node_size,
            line=dict(width=1.5, color="#0E1117"),
            colorbar=dict(title="Риск счёта"),
        ),
        name="Счета",
    )

    fig = go.Figure(data=[edge_trace, arrow_trace, edge_mid_trace, node_trace])
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#161B22",
        margin=dict(l=10, r=10, t=35, b=10),
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig, warning_msg


# =============================================================================
# 6. ИНТЕРФЕЙС STREAMLIT (9 РАЗДЕЛОВ, ФИЛЬТРЫ, ПОИСК, ЭКСПОРТ)
# =============================================================================
st.title("🔍 TRACE Lite | Synapse")
st.markdown(
    '<div class="disclaimer-box">'
    "<b>Аналитический прототип для QUATATHON 2027:</b> система сочетает правила оценки риска, "
    "поиск денежных структур (циклы, Multi-hop, Splitting, Rapid Transit), графовый анализ и модель "
    "<code>IsolationForest</code>. Оценки риска носят аналитический характер и предназначены для "
    "приоритизации ручной проверки специалистом."
    "</div>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("1. Источник данных")
    uploaded_file = st.file_uploader("Загрузите CSV с транзакциями", type=["csv"])
    use_demo = st.checkbox("Использовать демо-набор (1 000 операций)", value=uploaded_file is None)

    st.divider()
    st.header("2. Глобальные фильтры и поиск")
    risk_filter = st.multiselect(
        "Уровень риска",
        options=["Low Risk", "Medium Risk", "High Risk"],
        default=["Low Risk", "Medium Risk", "High Risk"],
    )
    min_risk_score = st.slider("Минимальный риск-балл", min_value=0, max_value=100, value=0, step=1)
    search_query = st.text_input("Поиск по ID, счёту, городу или причине", value="").strip()

raw_bytes: Optional[bytes] = None
source_label = ""
if uploaded_file is not None and not use_demo:
    raw_bytes = uploaded_file.getvalue()
    source_label = f"Файл: {uploaded_file.name}"
elif use_demo:
    raw_bytes = generate_demo_csv()
    source_label = "Демо-данные Synapse (seed=42, 1 000 строк)"

if raw_bytes is None:
    st.info("Загрузите CSV-файл на боковой панели или включите демо-набор (1 000 операций) для запуска анализа.")
    st.stop()

file_sha256 = compute_sha256(raw_bytes)
df_clean, err_msg, prep_stats = preprocess_dataframe(raw_bytes)

if err_msg or df_clean is None:
    st.error(err_msg or "Ошибка при предобработке данных.")
    with st.expander("Статистика проверки файла"):
        st.json(prep_stats)
    st.stop()

analysis = run_trace_analysis(df_clean)
tx_df: pd.DataFrame = analysis["transactions_df"]
acc_df: pd.DataFrame = analysis["accounts_df"]
comm_df: pd.DataFrame = analysis["communities_df"]
pat_df: pd.DataFrame = analysis["patterns_df"]

# Применение фильтров и поиска к транзакциям
filtered_tx = tx_df.copy()
if risk_filter:
    filtered_tx = filtered_tx[filtered_tx["risk_level"].isin(risk_filter)]
else:
    filtered_tx = filtered_tx.iloc[0:0]

filtered_tx = filtered_tx[filtered_tx["risk_score"] >= min_risk_score]

if search_query:
    q = search_query.lower()
    search_cols = [
        c for c in [
            "transaction_id", "sender_account", "receiver_account",
            "city", "channel", "risk_level", "risk_reasons",
        ]
        if c in filtered_tx.columns
    ]
    mask = pd.Series(False, index=filtered_tx.index)
    for col in search_cols:
        mask = mask | filtered_tx[col].astype(str).str.lower().str.contains(q, na=False)
    filtered_tx = filtered_tx[mask]

st.caption(
    f"{source_label} · **SHA-256 исходного файла:** `{file_sha256[:20]}...` · "
    f"**Сообщества:** `{analysis['community_algo']}`"
)

tabs = st.tabs([
    "1. Dashboard",
    "2. Data",
    "3. Risk Analysis",
    "4. Account Analysis",
    "5. Network Graph",
    "6. Communities",
    "7. AI Analysis",
    "8. Data Integrity",
    "9. Export",
])

# --- 1. DASHBOARD ---
with tabs[0]:
    st.subheader("Сводный дашборд анализа транзакций")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Проанализировано операций", f"{len(tx_df):,}")
    m2.metric("High Risk операций", f"{int((tx_df['risk_level'] == 'High Risk').sum()):,}")
    m3.metric("Medium Risk операций", f"{int((tx_df['risk_level'] == 'Medium Risk').sum()):,}")
    m4.metric("Счетов с высоким риском", f"{int((acc_df['risk_level'] == 'High Risk').sum()):,}")
    m5.metric("Выявлено структур", f"{len(pat_df):,}")

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.markdown("**Распределение транзакций по уровням риска**")
        lvl_counts = (
            tx_df["risk_level"]
            .value_counts()
            .reindex(["Low Risk", "Medium Risk", "High Risk"], fill_value=0)
            .reset_index()
        )
        lvl_counts.columns = ["risk_level", "count"]
        fig_lvl = px.bar(
            lvl_counts,
            x="risk_level",
            y="count",
            color="risk_level",
            color_discrete_map={
                "Low Risk": "#3FB950",
                "Medium Risk": "#D29922",
                "High Risk": "#F85149",
            },
            template="plotly_dark",
        )
        fig_lvl.update_layout(paper_bgcolor="#0E1117", plot_bgcolor="#161B22", showlegend=False)
        st.plotly_chart(fig_lvl, use_container_width=True)

    with col_g2:
        st.markdown("**Динамика сумм и рисков во времени (UTC)**")
        ts_daily = (
            tx_df.assign(day=tx_df["timestamp"].dt.floor("D"))
            .groupby("day", as_index=False)
            .agg(total_amount=("amount", "sum"), avg_risk=("risk_score", "mean"), tx_count=("transaction_id", "count"))
        )
        fig_ts = px.line(
            ts_daily,
            x="day",
            y="total_amount",
            markers=True,
            template="plotly_dark",
            labels={"day": "Дата (UTC)", "total_amount": "Объём переводов"},
        )
        fig_ts.update_traces(line=dict(color="#2DD4BF", width=2.5))
        fig_ts.update_layout(paper_bgcolor="#0E1117", plot_bgcolor="#161B22")
        st.plotly_chart(fig_ts, use_container_width=True)

    st.markdown("**Топ-10 операций с наивысшим риск-баллом**")
    top_tx_cols = [
        c for c in [
            "transaction_id", "timestamp", "sender_account", "receiver_account",
            "amount", "risk_score", "risk_level", "risk_reasons",
        ]
        if c in tx_df.columns
    ]
    st.dataframe(
        tx_df.sort_values("risk_score", ascending=False)[top_tx_cols].head(10),
        use_container_width=True,
        hide_index=True,
    )

# --- 2. DATA (ПОЛНАЯ ТАБЛИЦА ТРАНЗАКЦИЙ) ---
with tabs[1]:
    st.subheader("Полная таблица транзакций")
    st.caption(
        f"Показано строк после фильтров: **{len(filtered_tx):,}** из **{len(tx_df):,}** проанализированных "
        f"(исходный порядок строк CSV сохранён)."
    )
    data_cols = [
        c for c in [
            "transaction_id", "timestamp", "sender_account", "receiver_account",
            "amount", "channel", "city", "sender_account_age_days",
            "risk_score", "risk_level", "risk_reasons",
        ]
        if c in filtered_tx.columns
    ]
    st.dataframe(filtered_tx[data_cols], use_container_width=True, hide_index=True)

# --- 3. RISK ANALYSIS ---
with tabs[2]:
    st.subheader("Детальный Risk Analysis и выявленные потоковые структуры")
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.markdown("**Гистограмма риск-баллов (0–100)**")
        fig_hist = px.histogram(
            tx_df,
            x="risk_score",
            color="risk_level",
            nbins=20,
            color_discrete_map={
                "Low Risk": "#3FB950",
                "Medium Risk": "#D29922",
                "High Risk": "#F85149",
            },
            template="plotly_dark",
        )
        fig_hist.update_layout(paper_bgcolor="#0E1117", plot_bgcolor="#161B22")
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_r2:
        st.markdown("**Частота срабатывания сигналов и контекстов**")
        sig_counter: Dict[str, int] = {}
        for comp in tx_df["risk_components"]:
            for k in comp.keys():
                sig_counter[k] = sig_counter.get(k, 0) + 1
        if sig_counter:
            sig_df = pd.DataFrame(
                [{"signal": k, "tx_count": v} for k, v in sig_counter.items()]
            ).sort_values("tx_count", ascending=True)
            fig_sig = px.bar(
                sig_df,
                x="tx_count",
                y="signal",
                orientation="h",
                template="plotly_dark",
                labels={"tx_count": "Число транзакций", "signal": "Индикатор / контекст"},
            )
            fig_sig.update_traces(marker_color="#2DD4BF")
            fig_sig.update_layout(paper_bgcolor="#0E1117", plot_bgcolor="#161B22")
            st.plotly_chart(fig_sig, use_container_width=True)
        else:
            st.info("Сигналы риска не сработали ни на одной транзакции.")

    st.markdown("**Обнаруженные денежные структуры (Циклы, Multi-hop Pass-through, Suspicious Splitting)**")
    if pat_df.empty:
        st.info("Потоковые паттерны по текущим параметрам не обнаружены.")
    else:
        st.dataframe(pat_df, use_container_width=True, hide_index=True)

    st.markdown("**Разбор конкретной транзакции (вклад сигналов, структур и контекста)**")
    tx_ids_list = tx_df["transaction_id"].tolist()
    if tx_ids_list:
        selected_tx_id = st.selectbox("Выберите transaction_id для детального разбора", options=tx_ids_list)
        row_match = tx_df[tx_df["transaction_id"] == selected_tx_id].iloc[0]
        c_a, c_b, c_c, c_d = st.columns(4)
        c_a.metric("Итоговый риск", f"{int(row_match['risk_score'])} / 100")
        c_b.metric("Уровень", str(row_match["risk_level"]))
        c_c.metric("База сигналов", f"{row_match['base_signal_score']}")
        c_d.metric("Структурный бонус", f"+{row_match['structure_bonus']}")
        st.markdown(f"**Объяснение:** {row_match['risk_reasons']}")
        st.markdown(f"**Роль в структурах:** `{row_match['pattern_roles']}`")
        st.json(row_match["risk_components"])

# --- 4. ACCOUNT ANALYSIS ---
with tabs[3]:
    st.subheader("Account Analysis — агрегированный профиль счетов")
    acc_view = acc_df.copy()
    if search_query:
        q = search_query.lower()
        acc_view = acc_view[
            acc_view["account"].astype(str).str.lower().str.contains(q, na=False)
            | acc_view["signals"].astype(str).str.lower().str.contains(q, na=False)
            | acc_view["risk_level"].astype(str).str.lower().str.contains(q, na=False)
        ]
    st.caption(
        "Формула риска счёта: `70% × max(risk_score) + 30% × mean(risk_score)` по связанным операциям. "
        "Поле `account_age_days` показывает только известный возраст счёта из данных (`None`/пусто — если неизвестен)."
    )
    st.dataframe(acc_view, use_container_width=True, hide_index=True)

# --- 5. NETWORK GRAPH ---
with tabs[4]:
    st.subheader("Network Graph — направленный граф денежных переводов")
    acc_risk_lookup = dict(zip(acc_df["account"], acc_df["account_risk_score"]))
    g_col1, g_col2 = st.columns([1, 2])
    with g_col1:
        graph_mode = st.radio(
            "Режим отображения графа",
            options=["Весь граф", "Окрестность счёта (до 2 шагов)"],
            index=0,
        )
    with g_col2:
        all_acc_opts = acc_df["account"].tolist()
        focus_acc = st.selectbox(
            "Целевой счёт для окрестности (до 2 шагов)",
            options=all_acc_opts if all_acc_opts else [""],
            disabled=(graph_mode != "Окрестность счёта (до 2 шагов)"),
        )

    fig_graph, graph_note = build_graph_figure(
        G=analysis["graph"],
        community_map=analysis["community_map"],
        acc_risk_map=acc_risk_lookup,
        mode=graph_mode,
        focus_account=focus_acc if graph_mode == "Окрестность счёта (до 2 шагов)" else None,
    )
    if graph_note:
        st.info(graph_note)
    if len(fig_graph.data) > 0:
        st.plotly_chart(fig_graph, use_container_width=True)

# --- 6. COMMUNITIES ---
with tabs[5]:
    st.subheader("Communities — кластеры счетов и сетевая активность")
    st.caption(f"Алгоритм кластеризации: **{analysis['community_algo']}** (seed={CONFIG['params']['community_seed']}).")
    if comm_df.empty:
        st.info("Недостаточно данных для построения сообществ.")
    else:
        st.dataframe(comm_df, use_container_width=True, hide_index=True)
        selected_comm = st.selectbox("Просмотреть счета сообщества ID", options=comm_df["community_id"].tolist())
        st.dataframe(
            acc_df[acc_df["community_id"] == selected_comm],
            use_container_width=True,
            hide_index=True,
        )

# --- 7. AI ANALYSIS ---
with tabs[6]:
    st.subheader("AI Analysis — статистическое выявление аномалий (IsolationForest)")
    st.markdown(
        '<div class="info-card">'
        f"<b>Статус модели:</b> {analysis['ai_status']}<br>"
        "<b>Важно:</b> статистическая аномальность профиля счёта является отдельным индикатором "
        "(вклад до 20 баллов) и не считается самостоятельным доказательством мошенничества."
        "</div>",
        unsafe_allow_html=True,
    )
    ai_acc_df = acc_df[acc_df["ai_anomalous"]].copy()
    if ai_acc_df.empty:
        st.info("Счета, помеченные моделью IsolationForest как аномальные, отсутствуют или данных недостаточно.")
    else:
        st.dataframe(
            ai_acc_df[[
                "account", "ai_anomaly_score", "account_risk_score", "risk_level",
                "out_tx", "out_sum", "in_tx", "in_sum", "unique_counterparties", "community_id",
            ]],
            use_container_width=True,
            hide_index=True,
        )

# --- 8. DATA INTEGRITY ---
with tabs[7]:
    st.subheader("Data Integrity — проверка целостности исходного CSV и результатов")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Строк в исходном CSV", f"{prep_stats['initial_rows']:,}")
    d2.metric("Валидных строк проанализировано", f"{len(tx_df):,}")
    d3.metric("Отброшено некорректных строк", f"{prep_stats['dropped_invalid']:,}")
    d4.metric("Дублей transaction_id", f"{prep_stats['duplicate_ids']:,}")

    st.markdown("**SHA-256 исходного загруженного файла (до обработки):**")
    st.code(file_sha256, language="text")

    st.markdown("**Детализация проверки данных:**")
    st.json({
        "source_label": source_label,
        "sha256_of_original_raw_file": file_sha256,
        "detected_encoding": prep_stats["encoding"],
        "column_mapping_to_canonical": prep_stats["col_map"],
        "missing_optional_columns": prep_stats["missing_optional_cols"],
        "dropped_reasons": prep_stats["dropped_reasons"],
        "rows_with_unknown_account_age_nan": prep_stats["unknown_age_rows"],
        "known_account_ages_count": len(analysis["known_age_map"]),
    })

# --- 9. EXPORT ---
with tabs[8]:
    st.subheader("Export — выгрузка результатов анализа (UTF-8)")
    export_tx_df = tx_df.copy()
    export_tx_df["timestamp"] = export_tx_df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    export_tx_df["risk_components_json"] = export_tx_df["risk_components"].apply(
        lambda d: json.dumps(d, ensure_ascii=False)
    )
    drop_from_tx_export = [c for c in ["risk_components"] if c in export_tx_df.columns]
    export_tx_csv = export_tx_df.drop(columns=drop_from_tx_export).to_csv(index=False).encode("utf-8-sig")

    export_acc_csv = acc_df.to_csv(index=False).encode("utf-8-sig")

    export_pat_df = pat_df.copy()
    if not export_pat_df.empty and "tx_ids" in export_pat_df.columns:
        export_pat_df["tx_ids"] = export_pat_df["tx_ids"].apply(
            lambda lst: ", ".join(lst) if isinstance(lst, list) else str(lst)
        )
    export_pat_csv = export_pat_df.to_csv(index=False).encode("utf-8-sig")

    export_comm_csv = comm_df.to_csv(index=False).encode("utf-8-sig")

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        st.download_button(
            label="Скачать транзакции (CSV)",
            data=export_tx_csv,
            file_name="trace_lite_transactions_risk.csv",
            mime="text/csv",
        )
    with e2:
        st.download_button(
            label="Скачать счета (CSV)",
            data=export_acc_csv,
            file_name="trace_lite_accounts_risk.csv",
            mime="text/csv",
        )
    with e3:
        st.download_button(
            label="Скачать паттерны (CSV)",
            data=export_pat_csv,
            file_name="trace_lite_patterns.csv",
            mime="text/csv",
        )
    with e4:
        st.download_button(
            label="Скачать сообщества (CSV)",
            data=export_comm_csv,
            file_name="trace_lite_communities.csv",
            mime="text/csv",
        )

    summary_report = {
        "project": "TRACE Lite | Synapse (QUATATHON 2027)",
        "original_file_sha256": file_sha256,
        "total_analyzed_transactions": int(len(tx_df)),
        "high_risk_transactions": int((tx_df["risk_level"] == "High Risk").sum()),
        "medium_risk_transactions": int((tx_df["risk_level"] == "Medium Risk").sum()),
        "low_risk_transactions": int((tx_df["risk_level"] == "Low Risk").sum()),
        "total_accounts": int(len(acc_df)),
        "detected_patterns_count": int(len(pat_df)),
        "community_algorithm": analysis["community_algo"],
        "ai_status": analysis["ai_status"],
    }
    st.download_button(
        label="Скачать сводный отчёт (JSON)",
        data=json.dumps(summary_report, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="trace_lite_summary_report.json",
        mime="application/json",
    )
