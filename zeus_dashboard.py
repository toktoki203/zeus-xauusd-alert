"""ZEUS private research terminal."""
import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import zeus_quant_engine as z

st.set_page_config(page_title="ZEUS • Radar M15", layout="wide")


def fmt(x):
    return f"{x:,.4f}".rstrip("0").rstrip(".") if isinstance(x,(float,int)) else "—"


def recent(value, minutes):
    try:
        return 0 <= (z.now()-pd.Timestamp(value)).total_seconds() <= minutes*60
    except (TypeError, ValueError, OverflowError):
        return False


def surface(sym, live):
    if not live:
        return None
    try:
        r = z.read_json(z.DATA/"options_surface.json", {})[sym]
        if (r["instrument"] != "BTC-USDT-SWAP" or r["units"] != "USDT"
                or not recent(r["as_of"],1440) or not str(r["source"] or "").strip()):
            return None
        vals = [r[k] for k in ("sabr_alpha","sabr_rho","sabr_nu","dupire_local_vol_pct")]
        if all(type(x) in (int,float) and math.isfinite(x) for x in vals):
            if vals[0]>0 and abs(vals[1])<1 and vals[2]>=0 and vals[3]>0:
                return r
    except (KeyError,TypeError,ValueError,OverflowError):
        return None


with st.sidebar:
    st.title("ZEUS / 4.3+")
    sym = st.selectbox("Thị trường",z.SYMBOLS)
    csv = st.file_uploader(f"Replay M15 · {sym}",type="csv")
    if st.button("Quét 60k MC + 30k stress",type="primary"):
        try:
            with st.spinner("Đang kiểm tra nến và chạy mô phỏng…"):
                z.run_cycle(uploads={sym:csv.getvalue()} if csv else None)
        except Exception:
            st.error("Quét thất bại. Kiểm tra quyền ghi và tiến trình đang chạy.")
            st.stop()
    st.caption("Quét cả ba mã. CSV ưu tiên hơn API. Chỉ nghiên cứu, không gửi lệnh.")
    st.button("Đọc lại snapshot")

@st.fragment(run_every=30)
def terminal():
    st.title(f"{sym}  /  Radar M15")
    state = z.read_state()
    d = state.get("assets",{}).get(sym,{}) if isinstance(state,dict) else {}
    if not d.get("context"):
        st.warning("WAIT · "+d.get("reason","Chưa có snapshot mới. Bấm Quét ở thanh bên."))
        st.stop()
    
    c = d["context"]
    fresh = recent(d.get("closed_at"),20) and not d.get("stale",True)
    live = sym=="BTCUSD" and d.get("data_mode")=="LIVE_API" and fresh
    gamma = (live and d.get("gamma_units")=="USDT" and d.get("gamma_instrument")=="BTC-USDT-SWAP" and d.get("gamma_source")
             and recent(d.get("gamma_as_of"),1440) and d.get("gamma_flip") is not None)
    iv = surface(sym,live)
    pre = live and d.get("action_gate")=="PRE_EXPANSION"
    (st.warning if pre else st.info)(("PRE_EXPANSION · " if pre else "WAIT · ")+
        fmt(d["price"])+"  /  "+(d["reason"] if fresh else "Nến cũ hoặc sai giờ. Chỉ xem lịch sử."))
    st.caption(f'{d["source"]}  ·  {d["data_mode"]}  /  Đóng {d["timestamp_vn"]} VN  /  Quét {state["updated_at"]}')
    st.caption("GEX "+("ON" if gamma else "OFFLINE")+"  /  IV "+("ON" if iv else "OFFLINE")+"  /  Thanh khoản ước lượng từ OHLC")
    left,right = st.columns(2,border=True)
    with left:
        st.metric("01   /   Bias · −100 đến +100",f'{c["bias"]}  {c["score"]:+.1f}')
        st.progress((100+c["score"])/200)
        st.caption("   ·   ".join(f"{k} {x:+.1f}" for k,x in c["factors"].items()))
    with right:
        st.metric("Nhịp giá · 96 nến trước",c["rhythm"])
        st.progress(c["speed_pct"]/100)
        st.caption(f'Nhanh hơn {c["speed_pct"]}% mẫu · v {fmt(d["v_t"])} / nến · a {fmt(d["a_t"])} / nến²')
    st.caption("Bias là trung bình ba điểm chuẩn hóa. Từ +20 thiên tăng, từ −20 thiên giảm. Điểm giữa là 0. Các thanh không biểu thị xác suất thắng.")
    st.subheader("02   /   Kế hoạch AMD")
    st.write(d["bar_phase"]," · ",d["regime"]," · ",d["v43_guard"])
    pos = c["pos"]
    zone = "Premium" if pos>55 else "Discount" if pos<45 else "EQ chop"
    st.progress(min(1.,max(0.,pos/100)),text=f'{zone}  ·  {pos:.1f}%  /  {fmt(c["low"])} — {fmt(c["high"])}  ·  {c["days"]:.2f} ngày dữ liệu')
    lo,hi = d.get("asia_low"),d.get("asia_high")
    if lo is not None and hi is not None:
        st.write(f"Á · Low {fmt(lo)}  /  EQ {fmt((lo+hi)/2)}  /  High {fmt(hi)}  ·  Pivot {fmt(d.get('reversal_level'))}")
        if not d["asia_complete"]:
            st.caption("Đợi phiên Á hoàn tất trước khi xét sweep.")
        else:
            st.write("BSL và SSL đều bị quét, chờ xác nhận hướng." if d["swept_bsl"] and d["swept_ssl"] else
                     "Đã quét đỉnh Á, theo dõi đóng lại trên pivot." if d["swept_bsl"] else
                     "Đã quét đáy Á, theo dõi đóng lại dưới pivot." if d["swept_ssl"] else
                     "Chờ giá vượt biên Á rồi đóng trở lại trong vùng.")
    else:
        st.caption("Chưa đủ nến phiên Á.")
    if d["market_lock"]:
        st.warning("|Z20| ≥ 1,5 · Khóa Market, chỉ quan sát pullback.")
    st.dataframe([{"72 giờ":label,**{q: d[prefix+q] for q in ("q10","q50","q90")}}
                  for label,prefix in [("MC 60.000","mc_"),("Stress 30.000","mc_stress_")]],hide_index=True)
    
    st.subheader("03   /   Thanh khoản và biến động")
    left,right = st.columns([1.3,1])
    with left:
        fig = go.Figure(go.Bar(x=c["density"],y=c["bins"],orientation="h",
            marker=dict(color=c["density"],colorscale="Teal")))
        for name,y in [("Giá",d["price"]),("TPO",c["tpo"])]+(
                [(k,d[k]) for k in ("gamma_flip","call_wall","put_wall")] if gamma else []):
            fig.add_hline(y=y,line_dash="dot",annotation_text=name+" "+fmt(y))
        fig.update_layout(height=365,margin=dict(t=20,b=15,l=5,r=5))
        st.plotly_chart(fig)
        st.caption("24 vùng · Số nến chạm vùng chia cho mức cao nhất. TPO là tâm vùng được chạm nhiều nhất. Không có volume hoặc sổ lệnh.")
    with right:
        st.write(f'R_K {fmt(d["r_k"])} · W₂ z {fmt(d["w2_z"])} · VR {fmt(d["vr_t"])}')
        st.caption("Xung sớm khi W₂ z ≥ 2 và VR < 0,95. Chỉ mở PRE trên OKX đủ mới.")
        if gamma:
            st.write(d["gamma_source"],d["gamma_as_of"],d["gex_regime"])
        else:
            st.caption("Gamma / Vanna / Charm · OFFLINE")
        if iv:
            st.write("Thông số nhập từ nguồn ngoài, chưa hiệu chỉnh độc lập",iv)
        else:
            st.caption("Dupire–SABR · OFFLINE")
        st.write("Biến động thực tế · không thường niên hóa")
        st.write("  /  ".join(f"{k}h {fmt(x)}%" if x is not None else f"{k}h —" for k,x in c["rv"].items()))
    
    st.subheader("04   /   Quỹ đạo 24 nến M15")
    bars = pd.DataFrame(c["bars"])
    left,right = st.columns([1.5,1])
    with left:
        chart = go.Figure(go.Scatter3d(x=bars.x,y=bars.y,z=bars.z,mode="lines+markers",
            text=bars.time,customdata=bars.close,hovertemplate="%{text} · %{customdata}<br>X %{x:.1f}% · Y %{y:.2f} · Z %{z:.2f}<extra></extra>",
            marker=dict(color=bars.y.fillna(0),colorscale="RdYlGn",cmin=-1,cmax=1,size=[4]*23+[10]),
            line=dict(color="#599cc9",width=3)))
        chart.update_layout(scene=dict(xaxis_title="Range 96 (%)",yaxis_title="Thân ±",zaxis_title="Range / ATR14"),
                            height=395,margin=dict(l=0,r=0,b=0,t=0))
        st.plotly_chart(chart)
    with right:
        b = c["bars"][-1]
        st.metric("Nến vừa đóng", "Không có biên độ" if b["y"] is None else
                  "Doji" if abs(b["y"])<.1 else "Tăng" if b["y"]>0 else "Giảm")
        for label,key in [("Thân","body"),("Râu trên","upper"),("Râu dưới","lower")]:
            if b[key] is not None:
                st.progress(min(1.,b[key]/100),text=f"{label} {b[key]:.1f}%")
        st.caption("Năng lượng "+fmt(b["z"])+" × ATR14 · không nhân volume.")
    
    st.subheader("05   /   Điều kiện thực thi")
    checks = z.gate_checks(dict(d,stale=not fresh,gamma_wall_guard=d["gamma_wall_guard"] if gamma else "UNVERIFIED"))
    rules = {"source":("data_mode","Venue xác minh"),"fresh":("timestamp_vn","≤ 20 phút"),
             "rk":("r_k","≥ 1,25"),"wkb":("wkb_reject_pct","≥ 90%"),"rr":("rr_net","≥ 3"),
             "ev":("ev_eff","≥ 0,25R"),"stress":("stress_lcb","> 0R và kiểm định ngoài mẫu"),
             "guard":("v43_guard","CLEAR"),"gamma":("gamma_wall_guard","CLEAR, nguồn còn hạn"),
             "side":("side","Cùng hướng SCATTERING")}
    st.progress(sum(checks.values())/len(checks),text=f"{sum(checks.values())}/{len(checks)} điều kiện đạt · Chưa có mô hình tạo lệnh đã kiểm định")
    st.dataframe([{"Luật":k,"Giá trị":str(d.get(field)) if d.get(field) is not None else "—",
                   "Yêu cầu":limit,"Kết quả":"Đạt" if checks[k] else "Chờ"}
                  for k,(field,limit) in rules.items()],hide_index=True)
terminal()
