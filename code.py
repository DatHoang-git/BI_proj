import numpy as np
import pandas as pd

DATA = r"C:\Users\datdo\OneDrive\Desktop\BI_proj\data"
H, W = 3, 60

df = pd.read_csv(rf"{DATA}\shipping_rates.csv", parse_dates=["date"]).sort_values("date").drop_duplicates("date")
df = df.set_index("date")

y = df["container_rate_usd_40ft"]
air = df["air_cargo_rate_usd_kg"]

ctx = pd.DataFrame(index=df.index)
ctx["container_rate"] = y
ctx["air_cargo_rate"] = air
ctx["air_yoy"] = air.pct_change(12)
ctx["price_pct_60m"] = y.rolling(W).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
ctx["roll60_p33"] = y.rolling(W).quantile(1 / 3)
ctx["roll60_p67"] = y.rolling(W).quantile(2 / 3)
ctx["fwd3_pct"] = y.shift(-H) / y - 1

# Phân nhóm có cột order để Power BI sort đúng thứ tự
pb_labels = ["Thấp (<33%)", "Giữa (33-67%)", "Cao (>67%)"]
ctx["price_bucket"] = pd.cut(ctx["price_pct_60m"], [0, 1/3, 2/3, 1], labels=pb_labels, include_lowest=True)
ctx["price_bucket_order"] = ctx["price_bucket"].map({l: i + 1 for i, l in enumerate(pb_labels)})

ctx["air_regime"] = pd.Series(
    np.where(ctx["air_yoy"] > 0, "Air YoY > 0%", "Air YoY <= 0%"),
    index=ctx.index,
).where(ctx["air_yoy"].notna())
ctx["air_regime_order"] = ctx["air_regime"].map({"Air YoY <= 0%": 1, "Air YoY > 0%": 2})

cur_date = ctx.index[-1]
cur_price = float(ctx["container_rate"].iloc[-1])
cur_pb = str(ctx["price_bucket"].iloc[-1])
cur_air = str(ctx["air_regime"].iloc[-1])

ctx["is_latest"] = (ctx.index == cur_date).astype(int)
ctx["is_current_regime"] = ((ctx["price_bucket"].astype(str) == cur_pb) & (ctx["air_regime"] == cur_air)).astype(int)

# 1) Xuất P4_RollingContext.csv (dùng cho Visual 1 & 4 KPI Cards)
ctx.reset_index().to_csv(rf"{DATA}\P4_RollingContext.csv", index=False)

# 2) Xuất P4_DecisionMatrix.csv (dùng cho Visual 3 - Ma trận 3x2)
actions = {
    ("Thấp (<33%)", "Air YoY <= 0%"): "Khóa 60–75%",
    ("Thấp (<33%)", "Air YoY > 0%"):  "Khóa 80–100%",
    ("Giữa (33-67%)", "Air YoY <= 0%"): "Cân bằng 40–50%",
    ("Giữa (33-67%)", "Air YoY > 0%"):  "Nâng khóa 60–75%",
    ("Cao (>67%)", "Air YoY <= 0%"):  "Ưu tiên Spot 70–80%",
    ("Cao (>67%)", "Air YoY > 0%"):   "Giữ 50/50",
}

valid = ctx.dropna(subset=["price_bucket", "air_regime", "fwd3_pct"])
rows = []
for (pb, ar), g in valid.groupby(["price_bucket", "air_regime"], observed=True):
    p10, p50, p90 = g["fwd3_pct"].quantile([0.1, 0.5, 0.9])
    act = actions[(str(pb), str(ar))]
    is_cur = int(str(pb) == cur_pb and str(ar) == cur_air)
    rows.append({
        "price_bucket": str(pb),
        "price_bucket_order": pb_labels.index(str(pb)) + 1,
        "air_regime": str(ar),
        "air_regime_order": 1 if ar == "Air YoY <= 0%" else 2,
        "n_months": len(g),
        "mean_fwd3": round(g["fwd3_pct"].mean(), 4),
        "p10_fwd3": round(p10, 4),
        "p50_fwd3": round(p50, 4),
        "p90_fwd3": round(p90, 4),
        "usd_p10": round(cur_price * (1 + p10), 0),
        "usd_p50": round(cur_price * (1 + p50), 0),
        "usd_p90": round(cur_price * (1 + p90), 0),
        "reserve_usd_p90": round(cur_price * p90, 0),
        "contract_action": act,
        "is_current_cell": is_cur,
        "cell_display": f"{p50:+.1%} (n={len(g)})\nP10..P90: {p10:+.0%}..{p90:+.0%}\n→ {act}"
    })

mat = pd.DataFrame(rows).sort_values(["price_bucket_order", "air_regime_order"])
mat.to_csv(rf"{DATA}\P4_DecisionMatrix.csv", index=False)

# 3) Xuất P4_CondHistogram.csv (dùng cho Visual 2 - Phân phối rủi ro D2)
cur_sub = valid[valid["is_current_regime"] == 1]["fwd3_pct"]
lo = min(-0.30, np.floor(cur_sub.min() * 20) / 20)
hi = max(0.30, np.ceil(cur_sub.max() * 20) / 20)
edges = np.round(np.arange(lo, hi + 0.051, 0.05), 4)

cur_p10, cur_p50, cur_p90 = cur_sub.quantile([0.1, 0.5, 0.9])
h_rows = []
for i in range(len(edges) - 1):
    a, b = edges[i], edges[i + 1]
    mid = round((a + b) / 2, 4)
    c_cur = int(((cur_sub >= a) & (cur_sub < b)).sum()) if i < len(edges) - 2 else int(((cur_sub >= a) & (cur_sub <= b)).sum())
    c_all = int(((valid["fwd3_pct"] >= a) & (valid["fwd3_pct"] < b)).sum())
    zone = "Giảm mạnh (<P10)" if mid < cur_p10 else ("Đuôi tăng (>P90)" if mid > cur_p90 else "Vùng chính (P10–P90)")
    h_rows.append({
        "bin_order": i + 1,
        "bin_start": a,
        "bin_mid": mid,
        "bin_label": f"{int(a*100):+}%..{int(b*100):+}%",
        "count_current": c_cur,
        "pct_current": round(c_cur / len(cur_sub), 4),
        "pct_all_history": round(c_all / len(valid), 4),
        "usd_equiv_mid": round(cur_price * (1 + mid), 0),
        "tail_zone": zone
    })

pd.DataFrame(h_rows).to_csv(rf"{DATA}\P4_CondHistogram.csv", index=False)

print(f"Đã xuất 3 file CSV thành công. Trạng thái hiện tại ({cur_date.date()}): ${cur_price:,.0f} | {cur_pb} | {cur_air}")
print(mat[["price_bucket", "air_regime", "n_months", "p10_fwd3", "p50_fwd3", "p90_fwd3", "contract_action"]].to_string(index=False))