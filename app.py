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
        .str.replace("
