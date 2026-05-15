"""МКР з Python for Data Science — наскрізний кейс «Метеослужба»."""

# ====================================================================
# Прізвище, ім'я, по батькові: Пахомова Валерія Олегівна
# Група:                       ЗК-31
# Дата виконання:              15.05.2026
# ====================================================================

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError, ProgrammingError

DB_USER = "student"
DB_PASSWORD = "student"
DB_HOST = "127.0.0.1"
DB_PORT = 3306
DB_NAME = "meteo"

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_observations(retries: int = 12, delay: float = 2.5) -> pd.DataFrame:
    url = f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(url)
    for attempt in range(1, retries + 1):
        try:
            df = pd.read_sql("SELECT * FROM observations", engine)
            print(f"Підключено до MySQL з {attempt}-ї спроби. Рядків: {len(df)}")
            return df
        except (OperationalError, ProgrammingError):
            if attempt == retries:
                raise
            print(f"  MySQL ще не готова (спроба {attempt}/{retries})...")
            time.sleep(delay)
    raise RuntimeError("Unreachable")


# ====================================================================
# БЛОК 1. NumPy
# ====================================================================
def block_1_numpy(df_raw: pd.DataFrame) -> None:
    section("БЛОК 1. NumPy")

    t_arr = df_raw['temperature_c'].values.astype(float)
    h_arr = df_raw['humidity_pct'].values.astype(float)
    ws_arr = df_raw['wind_speed_ms'].values.astype(float)

    # 1) Apparent temperature
    apparent = t_arr - (100 - h_arr) / 5
    valid_app = apparent[~np.isnan(apparent)]
    print(f"1) T_app: len={len(apparent)}, min={np.min(valid_app):.2f}, max={np.max(valid_app):.2f}")

    # 2) Заміна викидів на NaN
    t_outliers_mask = (t_arr > 60) | (t_arr < -60)
    ws_outliers_mask = ws_arr > 100

    temperature_clean = np.where(t_outliers_mask, np.nan, t_arr)
    wind_clean = np.where(ws_outliers_mask, np.nan, ws_arr)

    print(f"2) Викидів температури замінено: {np.sum(t_outliers_mask)}")
    print(f"   Викидів вітру замінено:       {np.sum(ws_outliers_mask)}")

    # 3) Ручна статистика
    valid_t = ~np.isnan(temperature_clean)
    count_t = np.sum(valid_t)

    mean_t = np.nansum(temperature_clean) / count_t
    median_t = np.nanmedian(temperature_clean)
    std_t = np.sqrt(np.nansum((temperature_clean[valid_t] - mean_t) ** 2) / count_t)

    print(f"3) mean={mean_t:.3f}  median={median_t:.3f}  std={std_t:.3f}")

    # 4) Морозні та жаркі
    n_frost = np.sum(temperature_clean[valid_t] < 0)
    n_hot = np.sum(temperature_clean[valid_t] > 30)
    print(f"4) морозних: {n_frost}    жарких: {n_hot}")

    # 5) argmax / argmin
    idx_max = np.nanargmax(temperature_clean)
    idx_min = np.nanargmin(temperature_clean)

    max_obs_id, max_dt = df_raw.iloc[idx_max]['obs_id'], df_raw.iloc[idx_max]['datetime']
    min_obs_id, min_dt = df_raw.iloc[idx_min]['obs_id'], df_raw.iloc[idx_min]['datetime']

    print(f"5) Max: obs_id={max_obs_id}, date={max_dt}")
    print(f"   Min: obs_id={min_obs_id}, date={min_dt}")


# ====================================================================
# БЛОК 2. Pandas — очищення
# ====================================================================
def block_2_cleaning(df_raw: pd.DataFrame) -> pd.DataFrame:
    section("БЛОК 2. Pandas — очищення")

    rows_before = len(df_raw)
    df = df_raw.copy()

    # 1) Інфо
    print("1) Інфо та статистика:")
    print(df.info())

    # 2) Datetime
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.set_index('datetime', inplace=True)

    # 3) Видалення дублів
    len_before_dups = len(df)
    df.drop_duplicates(inplace=True)
    n_dups = len_before_dups - len(df)
    print(f"2) drop_duplicates: видалено {n_dups}")

    # 4) Заповнення NaN
    nan_h_before = df['humidity_pct'].isna().sum()
    df['month'] = df.index.month
    df['humidity_pct'] = df.groupby(['city', 'month'])['humidity_pct'].transform(lambda s: s.fillna(s.median()))
    n_filled = nan_h_before - df['humidity_pct'].isna().sum()
    print(f"3) Заповнено NaN humidity_pct: {n_filled}")

    # 5) Фізичні викиди
    len_before_outliers = len(df)
    df = df[(df['temperature_c'] >= -60) & (df['temperature_c'] <= 60)]
    df = df[df['wind_speed_ms'].isna() | ((df['wind_speed_ms'] >= 0) & (df['wind_speed_ms'] <= 60))]
    n_outliers = len_before_outliers - len(df)
    print(f"4) Видалено фізичних викидів: {n_outliers}")

    print(f"\n   Звіт: {rows_before} → {len(df)} рядків")
    return df


# ====================================================================
# БЛОК 3. Pandas — аналітика
# ====================================================================
def block_3_analytics(df: pd.DataFrame) -> dict:
    section("БЛОК 3. Pandas — аналітика")

    # 1) Середня температура по містах
    by_city_temp = df.groupby('city')['temperature_c'].mean().sort_values()
    print("1) Середня T по містах:")
    print(by_city_temp.round(2).to_string())

    # 2) Сумарні опади
    by_city_precip = df.groupby('city')['precipitation_mm'].sum().sort_values(ascending=False)
    print("\n2) Сумарні опади по містах:")
    print(by_city_precip.round(1).to_string())

    # 3) Місячна середня температура
    monthly_mean = df['temperature_c'].resample('ME').mean()
    print(f"\n3) Місячна середня T ({len(monthly_mean)} точок):")
    print(monthly_mean.round(2).to_string())

    # 4) Pivot
    pivot = df.pivot_table(index='month', columns='city', values='temperature_c', aggfunc='mean')
    print("\n4) Pivot місто × місяць:")
    print(pivot.round(1).to_string())

    # 5) Дні з опадами > 5 мм
    daily_precip = df.groupby(['city', df.index.date])['precipitation_mm'].sum()
    rainy_days = daily_precip[daily_precip > 5].groupby('city').size().sort_values(ascending=False)
    print("\n5) Дні з опадами > 5 мм:")
    print(rainy_days.to_string())

    # 6) Аномальний місяць
    monthly_norm = df.groupby(df.index.month)['temperature_c'].mean()
    actual_monthly = df.groupby([df.index.year, df.index.month])['temperature_c'].mean()

    deviations = actual_monthly - monthly_norm.loc[actual_monthly.index.get_level_values(1)].values
    anomaly_idx = deviations.abs().idxmax()
    anomaly_month = f"{anomaly_idx[0]}-{anomaly_idx[1]:02d}"
    anomaly_dev = deviations.loc[anomaly_idx]

    print(f"\n6) Аномальний місяць: {anomaly_month}  відхилення = {anomaly_dev:+.2f}°C")

    return {
        "by_city_temp": by_city_temp,
        "by_city_precip": by_city_precip,
        "monthly_mean": monthly_mean,
        "pivot": pivot,
    }


# ====================================================================
# БЛОК 4. Matplotlib
# ====================================================================
def block_4_plots(df: pd.DataFrame, analytics: dict) -> None:
    section("БЛОК 4. Matplotlib")

    cities = df['city'].unique()

    # Графік 1: Line
    fig, ax = plt.subplots(figsize=(11, 5))
    for city in cities[:3]:
        city_data = df[df['city'] == city]['temperature_c'].resample('ME').mean()
        ax.plot(city_data.index, city_data.values, marker='o', label=city)
    ax.set_title("Місячна динаміка температури")
    ax.set_xlabel("Дата")
    ax.set_ylabel("Температура (°C)")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    fig.savefig(PLOTS_DIR / "01_monthly_temperature_lines.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 2: Bar
    fig, ax = plt.subplots(figsize=(8, 5))
    analytics['by_city_precip'].plot(kind='bar', ax=ax, color='skyblue', edgecolor='black')
    ax.set_title("Сумарні опади по містах")
    ax.set_xlabel("Місто")
    ax.set_ylabel("Опади (мм)")
    ax.tick_params(axis='x', rotation=45)
    ax.grid(axis='y', linestyle='--', alpha=0.6)
    fig.savefig(PLOTS_DIR / "02_precipitation_by_city.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 3: Hist
    fig, ax = plt.subplots(figsize=(9, 5))
    t_data = df['temperature_c'].dropna()
    ax.hist(t_data, bins=40, color='lightgreen', edgecolor='black', alpha=0.7)
    ax.axvline(t_data.mean(), color='red', linestyle='dashed', linewidth=2, label=f"Mean: {t_data.mean():.1f}°C")
    ax.axvline(t_data.median(), color='blue', linestyle='dashed', linewidth=2, label=f"Median: {t_data.median():.1f}°C")
    ax.set_title("Розподіл температур")
    ax.set_xlabel("Температура (°C)")
    ax.set_ylabel("Частота")
    ax.legend()
    fig.savefig(PLOTS_DIR / "03_temperature_histogram.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 4: Heatmap
    fig, ax = plt.subplots(figsize=(11, 5))
    pivot = analytics['pivot']
    cax = ax.imshow(pivot.values, cmap='coolwarm', aspect='auto')
    fig.colorbar(cax, label='Середня температура (°C)')
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title("Теплова карта температур (Місто × Місяць)")
    ax.set_xlabel("Місто")
    ax.set_ylabel("Місяць")
    fig.savefig(PLOTS_DIR / "04_city_month_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"4 графіки збережені в {PLOTS_DIR}/")


# ====================================================================
def main() -> None:
    df_raw = load_observations()
    block_1_numpy(df_raw)
    df_clean = block_2_cleaning(df_raw)
    analytics = block_3_analytics(df_clean)
    block_4_plots(df_clean, analytics)


if __name__ == "__main__":
    main()

"""
ВИСНОВКИ (5–8 речень).

Аналіз наданого масиву даних демонструє нетиповий кліматичний розподіл: всупереч класичній географії, найтеплішим містом виявився Львів (середня температура 11.90°C), тоді як найнижчі показники зафіксовані у Дніпрі (7.50°C) та Одесі (8.40°C). 
Сезонність має класичний характер із максимумами у червні-липні (до 24.3°C у Львові) та яскраво вираженими мінімумами у грудні-січні (до -4.3°C у Дніпрі). 
Чіткою кліматичною аномалією стала холодна хвиля у вересні 2024 року, коли фактична середня температура впала на 3.71°C нижче багаторічної норми цього місяця. 
Щодо опадів, Київ є абсолютним лідером як за загальним об'ємом (649.4 мм), так і за кількістю днів із сильними дощами (41 день). 

"""