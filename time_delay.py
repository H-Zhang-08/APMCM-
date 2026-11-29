import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "重构结果new" / "重构结果"
OUT_CSV = "time_delay_result.csv"

TAIL_CUT_S = 100.0
LAG_MAX_S = 100.0
LAG_STEP_S = 0.1
START_FRAC = 0.3
BLOW_END_FRAC = 0.3
CRITERION = "normalized"

HEAT_RE = re.compile(r"(\dB\d{5}|\dC\d{5})")


def heat_order(path):
    stem = path.stem
    m = re.match(r"附件\s*(\d+)", stem) or re.match(r"Attachment\s*(\d+)", stem)
    return int(m.group(1)) if m else 99


def load_heat(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    t = df["时间s"].to_numpy(float)
    q = df["氧枪流量"].to_numpy(float)
    co2 = df["CO2流量"].to_numpy(float)
    co = df["CO流量"].to_numpy(float)
    return t, q, 0.5 * co + co2


def start_time(t, q):
    idx = np.where(q >= START_FRAC * float(np.median(q)))[0]
    return float(t[idx[0]]) if idx.size else float(t[0])


def blow_end_time(t, y):
    below = (y < BLOW_END_FRAC * float(np.median(y))) & (np.arange(y.size) > 0.5 * y.size)
    idx = np.where(below)[0]
    return float(t[idx[0]]) if idx.size else float(t[-1])


def product_sum_curve(q, y, lag_max=LAG_MAX_S, step=LAG_STEP_S):
    width = q.size
    tmpl = q - q.mean()
    e_q = float(tmpl @ tmpl)

    lags, sums, corrs = [], [], []
    for lag in np.arange(0.0, lag_max + 1e-9, step):
        shift = int(round(lag / step))
        seg = y[shift:shift + width]
        if seg.size != width:
            break
        seg = seg - seg.mean()
        e_y = float(seg @ seg)
        s = float(tmpl @ seg)
        lags.append(lag)
        sums.append(s)
        corrs.append(s / np.sqrt(e_q * e_y) if e_q > 0 and e_y > 0 else np.nan)
    return np.array(lags), np.array(sums), np.array(corrs)


def peak_delay(q, y, criterion=CRITERION):
    lags, sums, corrs = product_sum_curve(q, y)
    curve = sums if criterion == "raw" else corrs
    k = int(np.nanargmax(curve))
    return float(lags[k]), float(corrs[k])


def main(data_dir):
    files = sorted(Path(data_dir).glob("*.csv"), key=heat_order)
    if not files:
        sys.exit("no csv found in %s" % data_dir)

    rows = []
    for path in files:
        t, q, y = load_heat(path)
        t_beg = start_time(t, q)
        t_end = blow_end_time(t, y)
        mask = (t >= t_beg) & (t <= t_end)
        t_rec, q_rec, y_rec = t[mask], q[mask], y[mask]
        q_tmpl = q_rec[t_rec <= t_end - TAIL_CUT_S]

        delay, corr = peak_delay(q_tmpl, y_rec, criterion=CRITERION)
        m = HEAT_RE.search(path.stem)
        rows.append({
            "Heat No.": m.group(1) if m else path.stem,
            "Time delay (s)": round(delay, 1),
            "Peak correlation": round(corr, 4),
        })

    table = pd.DataFrame(rows)
    table.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    return table


if __name__ == "__main__":
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA_DIR
    result = main(data_dir)
    with pd.option_context("display.width", 120):
        print(result.to_string(index=False))
    print("written to %s" % OUT_CSV)
