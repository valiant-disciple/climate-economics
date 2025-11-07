# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import os
from pathlib import Path
import numpy as np
import pandas as pd

import statsmodels.api as sm
from statsmodels.stats.diagnostic import breaks_cusumolsresid
from statsmodels.tsa.stattools import adfuller

ROOT = Path("/Users/kolosus/Documents/climeco")
OUT_MD = ROOT / "quarterly_results.md"

GDP_PATH = ROOT / "quarterly-gdp.csv"
TEMP_PATH = ROOT / "temperatures.csv"
RAIN_PATH = ROOT / "rainfall_area-wt_India_1901-2015.csv"
OIL_PATH = ROOT / "crude-oil-price.csv"

def df_to_markdown(df):
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)

def load_climate_anomalies():
    month_cols = ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"]
    mon_map = {"JAN":1,"FEB":2,"MAR":3,"APR":4,"MAY":5,"JUN":6,"JUL":7,"AUG":8,"SEP":9,"OCT":10,"NOV":11,"DEC":12}

    # Temperature anomalies: 1981–2010 monthly baseline, quarterly mean
    temp = pd.read_csv(TEMP_PATH)
    tlong = temp.melt(id_vars=["YEAR"], value_vars=month_cols, var_name="MON", value_name="temp_c")
    tlong["month"] = tlong["MON"].map(mon_map)
    tlong["date"] = pd.to_datetime(dict(year=tlong["YEAR"], month=tlong["month"], day=1))
    tlong["year"] = tlong["date"].dt.year
    tlong["q"] = tlong["date"].dt.quarter
    base_temp = tlong[(tlong["year"]>=1981)&(tlong["year"]<=2010)].groupby("month", as_index=False)["temp_c"].mean()
    base_temp = base_temp.rename(columns={"temp_c":"temp_base"})
    tlong = tlong.merge(base_temp, on="month", how="left")
    tlong["temp_anom"] = tlong["temp_c"] - tlong["temp_base"]
    temp_q = tlong.groupby(["year","q"], as_index=False)["temp_anom"].mean().rename(columns={"temp_anom":"temp_anom_q"})

    # Rainfall anomalies: INDIA only; 1981–2010 monthly baseline; quarterly sum
    rain = pd.read_csv(RAIN_PATH)
    rain = rain[rain["REGION"] == "INDIA"].copy()
    rlong = rain.melt(id_vars=["REGION","YEAR"], value_vars=month_cols, var_name="MON", value_name="rain_mm")
    rlong["month"] = rlong["MON"].map(mon_map)
    rlong["date"] = pd.to_datetime(dict(year=rlong["YEAR"], month=rlong["month"], day=1))
    rlong["year"] = rlong["date"].dt.year
    rlong["q"] = rlong["date"].dt.quarter
    base_rain = rlong[(rlong["year"]>=1981)&(rlong["year"]<=2010)].groupby("month", as_index=False)["rain_mm"].mean()
    base_rain = base_rain.rename(columns={"rain_mm":"rain_base"})
    rlong = rlong.merge(base_rain, on="month", how="left")
    rlong["rain_anom"] = rlong["rain_mm"] - rlong["rain_base"]
    rain_q = rlong.groupby(["year","q"], as_index=False)["rain_anom"].sum().rename(columns={"rain_anom":"rain_anom_q"})

    # Positive/negative magnitudes
    temp_q["temp_pos"] = temp_q["temp_anom_q"].clip(lower=0.0)
    temp_q["temp_neg"] = (-temp_q["temp_anom_q"]).clip(lower=0.0)
    rain_q["rain_pos"] = rain_q["rain_anom_q"].clip(lower=0.0)
    rain_q["rain_neg"] = (-rain_q["rain_anom_q"]).clip(lower=0.0)

    return temp_q, rain_q

def load_oil_quarterly():
    oil = pd.read_csv(OIL_PATH)
    oil["date"] = pd.to_datetime(oil["date"], errors="coerce", utc=True)
    oil = oil.dropna(subset=["date"])
    oil["year"] = oil["date"].dt.year
    oil["q"] = oil["date"].dt.quarter
    oil_q = oil.groupby(["year","q"], as_index=False)["price"].mean().rename(columns={"price":"oil_q"})
    return oil_q

def load_gdp_quarterly():
    gdp = pd.read_csv(GDP_PATH)
    gdp["observation_date"] = pd.to_datetime(gdp["observation_date"])
    gdp["year"] = gdp["observation_date"].dt.year
    gdp["q"] = gdp["observation_date"].dt.quarter
    gdp = gdp.sort_values(["year","q"]).reset_index(drop=True)
    gdp["gdp"] = gdp["NGDPRNSAXDCINQ"].astype(float)
    # Quarterly log growth (%)
    gdp["gdp_qoq"] = 100.0 * (np.log(gdp["gdp"]) - np.log(gdp["gdp"].shift(1)))
    return gdp[["year","q","gdp","gdp_qoq"]]

def prepare_dataset():
    temp_q, rain_q = load_climate_anomalies()
    oil_q = load_oil_quarterly()
    gdp_q = load_gdp_quarterly()

    df = (gdp_q.merge(temp_q, on=["year","q"], how="left")
               .merge(rain_q, on=["year","q"], how="left")
               .merge(oil_q, on=["year","q"], how="left"))

    # Restrict to availability window; end at 2015Q4
    df = df[(df["year"]>=1980) & (df["year"]<=2015)].copy()
    df = df.dropna(subset=["gdp_qoq","temp_pos","temp_neg","rain_pos","rain_neg","oil_q"])
    df = df.sort_values(["year","q"]).reset_index(drop=True)

    # Quarter dummies (Q1 baseline)
    df["Q2"] = (df["q"]==2).astype(int)
    df["Q3"] = (df["q"]==3).astype(int)
    df["Q4"] = (df["q"]==4).astype(int)
    return df

def fit_grid_aic(df):
    # Grid over lags of dy (p in 1..3) and regressor common lags (q in 0..2)
    best = None
    best_aic = np.inf

    for p in [1,2,3]:
        for qlag in [0,1,2]:
            d = df.copy()
            # Dep var
            d["dy"] = d["gdp_qoq"]
            # Lags of dy
            for k in range(1, p+1):
                d[f"dy_l{k}"] = d["dy"].shift(k)

            # Regressors with 0..qlag lags
            base = ["temp_pos","temp_neg","rain_pos","rain_neg","oil_q"]
            for v in base:
                d[f"{v}_l0"] = d[v]
                for k in range(1, qlag+1):
                    d[f"{v}_l{k}"] = d[v].shift(k)

            Xcols = [f"dy_l{k}" for k in range(1, p+1)] \
                    + [f"{v}_l{k}" for v in base for k in range(0, qlag+1)] \
                    + ["Q2","Q3","Q4"]

            use = d.dropna(subset=["dy"] + Xcols).copy()
            if len(use) < 30:
                continue

            X = sm.add_constant(use[Xcols])
            y = use["dy"].to_numpy()
            mod = sm.OLS(y, X)

            # Fit OLS for AIC; then refit with HAC for inference
            res_ols = mod.fit()
            aic = res_ols.aic
            if aic < best_aic:
                res_hac = mod.fit(cov_type="HAC", cov_kwds={"maxlags":4})
                best = {"p": p, "qlag": qlag, "Xcols": Xcols, "use": use, "res": res_hac}
                best_aic = aic

    return best

def wald_equal(res, name_a, name_b):
    try:
        wt = res.wald_test(f"{name_a} = {name_b}", scalar=True)
        return float(wt.statistic), float(wt.pvalue)
    except Exception:
        return np.nan, np.nan

def adf_table(df):
    rows = []
    for col in ["gdp_qoq","temp_pos","temp_neg","rain_pos","rain_neg","oil_q"]:
        x = df[col].dropna().values
        if len(x) > 12:
            try:
                stat, p, *_ = adfuller(x, autolag="AIC")
                rows.append({"variable": col, "level_stat": stat, "level_p": p})
            except Exception:
                rows.append({"variable": col, "level_stat": np.nan, "level_p": np.nan})
    return pd.DataFrame(rows)

def cum_tests_rain(res):
    # Build joint rain tests over all included lags
    terms = list(res.params.index)
    V = res.cov_params()

    pos_names = [n for n in terms if n.startswith("rain_pos_l")]
    neg_names = [n for n in terms if n.startswith("rain_neg_l")]

    def sum_coef(names):
        return float(res.params[names].sum()) if names else np.nan

    def sum_se(names):
        if not names:
            return np.nan
        L = np.zeros((len(terms), 1))
        for n in names:
            idx = terms.index(n)
            L[idx, 0] = 1.0
        var = (L.T @ V.values @ L).ravel()[0]
        return float(np.sqrt(var)) if var >= 0 else np.nan

    sum_pos = sum_coef(pos_names)
    sum_neg = sum_coef(neg_names)
    sum_pos_se = sum_se(pos_names)
    sum_neg_se = sum_se(neg_names)

    w_pos = res.wald_test(" + ".join(pos_names) + " = 0", scalar=True) if pos_names else None
    w_neg = res.wald_test(" + ".join(neg_names) + " = 0", scalar=True) if neg_names else None
    w_diff = None
    if pos_names and neg_names:
        wexpr = " + ".join(pos_names) + " = " + " + ".join(neg_names)
        w_diff = res.wald_test(wexpr, scalar=True)

    out_tbl = pd.DataFrame([
        {
            "Metric": "Sum rain_pos (0..q)",
            "Coef": sum_pos,
            "SE": sum_pos_se,
            "Wald_chi2 (sum_pos=0)": (float(w_pos.statistic) if w_pos else np.nan),
            "p_value": (float(w_pos.pvalue) if w_pos else np.nan),
        },
        {
            "Metric": "Sum rain_neg (0..q)",
            "Coef": sum_neg,
            "SE": sum_neg_se,
            "Wald_chi2 (sum_neg=0)": (float(w_neg.statistic) if w_neg else np.nan),
            "p_value": (float(w_neg.pvalue) if w_neg else np.nan),
        },
        {
            "Metric": "Difference (sum_pos = sum_neg)",
            "Coef": (sum_pos - sum_neg) if (np.isfinite(sum_pos) and np.isfinite(sum_neg)) else np.nan,
            "SE": np.nan,
            "Wald_chi2": (float(w_diff.statistic) if w_diff else np.nan),
            "p_value": (float(w_diff.pvalue) if w_diff else np.nan),
        },
    ])
    return out_tbl

def main():
    df = prepare_dataset()
    sample_start = f"{int(df['year'].iloc[0])}Q{int(df['q'].iloc[0])}"
    sample_end   = f"{int(df['year'].iloc[-1])}Q{int(df['q'].iloc[-1])}"
    n_obs        = int(len(df))

    # Descriptives
    desc = pd.DataFrame({
        "Variable": ["GDP QoQ (%)","Temp anomaly (°C, qtr mean)","Rain anomaly (mm, qtr sum)","Oil ($/bbl)"],
        "Mean": [df["gdp_qoq"].mean(), df["temp_pos"].sub(df["temp_neg"]).mean(), df["rain_pos"].sub(df["rain_neg"]).mean(), df["oil_q"].mean()],
        "Std":  [df["gdp_qoq"].std(),  df["temp_pos"].sub(df["temp_neg"]).std(),  df["rain_pos"].sub(df["rain_neg"]).std(),  df["oil_q"].std()],
        "Min":  [df["gdp_qoq"].min(),  df["temp_pos"].sub(df["temp_neg"]).min(),  df["rain_pos"].sub(df["rain_neg"]).min(),  df["oil_q"].min()],
        "Max":  [df["gdp_qoq"].max(),  df["temp_pos"].sub(df["temp_neg"]).max(),  df["rain_pos"].sub(df["rain_neg"]).max(),  df["oil_q"].max()],
    })

    adf_df = adf_table(df)

    best = fit_grid_aic(df)
    if best is None:
        raise RuntimeError("No valid specification found (too few observations after lags).")

    use = best["use"]
    res = best["res"]
    Xcols = best["Xcols"]

    # Wald asymmetry on first-available lag for temp/rain
    def first_term(prefix):
        for k in range(0, best["qlag"]+1):
            n = f"{prefix}_l{k}"
            if n in Xcols and n in res.params.index:
                return n
        return None

    tpos = first_term("temp_pos")
    tneg = first_term("temp_neg")
    rpos = first_term("rain_pos")
    rneg = first_term("rain_neg")

    wtemp_stat, wtemp_p = (np.nan, np.nan) if (tpos is None or tneg is None) else wald_equal(res, tpos, tneg)
    wrain_stat, wrain_p = (np.nan, np.nan) if (rpos is None or rneg is None) else wald_equal(res, rpos, rneg)

    # CUSUM with exog to avoid NaN (fallback to ddof)
    try:
        X_exog = res.model.exog
        cusum_stat, cusum_p = breaks_cusumolsresid(res.resid, exog=X_exog)
    except Exception:
        try:
            ddof = int(np.linalg.matrix_rank(res.model.exog))
            cusum_stat, cusum_p = breaks_cusumolsresid(res.resid, ddof=ddof)
        except Exception:
            cusum_stat, cusum_p = np.nan, np.nan

    # Coefficient table (robust)
    terms = ["const"] + [c for c in Xcols if c in res.params.index]
    coefs = pd.DataFrame({
        "term": terms,
        "coef": [float(res.params[t]) for t in terms],
        "std_err": [float(res.bse[t]) for t in terms],
        "p_value": [float(res.pvalues[t]) for t in terms],
    })

    # Cumulative (rain) and joint asymmetry tests
    cum_tbl = cum_tests_rain(res)

    # Write MD
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# Quarterly Asymmetric Climate Effects (QoQ model with anomalies)\n\n")
        f.write(f"- Sample: {sample_start} to {sample_end}\n")
        f.write(f"- Observations: {n_obs}\n")
        f.write(f"- Selected lags: p (dy) = {best['p']}, q (regressors) = {best['qlag']}\n\n")

        f.write("## Descriptive Statistics\n\n")
        f.write(df_to_markdown(desc))
        f.write("\n\n")

        f.write("## ADF (levels, informative only)\n\n")
        if len(adf_df):
            f.write(df_to_markdown(adf_df))
        else:
            f.write("_Insufficient data for ADF._")
        f.write("\n\n")

        f.write("## OLS (HAC) Summary\n\n")
        f.write("```text\n")
        f.write(str(res.summary()))
        f.write("\n```\n\n")

        f.write("## Coefficients (key regressors)\n\n")
        f.write(df_to_markdown(coefs))
        f.write("\n\n")

        f.write("## Wald Tests for Asymmetry\n\n")
        f.write(df_to_markdown(pd.DataFrame([
            {"Hypothesis":"TEMP_pos = TEMP_neg", "Wald_chi2": wtemp_stat, "p_value": wtemp_p},
            {"Hypothesis":"RAIN_pos = RAIN_neg", "Wald_chi2": wrain_stat, "p_value": wrain_p},
        ])))
        f.write("\n\n")

        f.write("## Cumulative Rain Effects and Joint Asymmetry Tests\n\n")
        f.write(df_to_markdown(cum_tbl))
        f.write("\n\n")

        f.write("## Stability (CUSUM)\n\n")
        f.write(df_to_markdown(pd.DataFrame([{"CUSUM_stat": cusum_stat, "CUSUM_p": cusum_p}])))
        f.write("\n")

    print(f"Wrote {OUT_MD}")

if __name__ == "__main__":
    main()
