"""MovieLens recommendation comparison. Run from the RecGCL repository root."""

import csv
import json
import os
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
API = os.environ.get("RECGCL_API_URL", "http://127.0.0.1:8000").rstrip("/")


@st.cache_data
def movie_catalog(path):
    with path.open(encoding="utf-8") as stream:
        return {r["item_id:token"]: (r["movie_title:token_seq"], r["release_year:token"],
                                     r["genre:token_seq"])
                for r in csv.DictReader(stream, delimiter="\t")}


def recommend(user, weight):
    params = urlencode({"user_id": user, "k": 10, "mmr_lambda": weight})
    with urlopen(f"{API}/recommend?{params}", timeout=8) as response:
        return json.load(response)


def show_list(hits, baseline=None):
    rows = []
    for rank, hit in enumerate(hits, 1):
        item = hit["item_id"]
        title, year, genre = catalog.get(item, (item, "", ""))
        row = {"排名": rank, "電影": title, "年份": year, "類型": genre}
        if baseline is not None:
            prior = baseline.get(item)
            row["原始排名"] = f"#{prior}" if prior else "新入榜"
        rows.append(row)
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info("這位使用者已看過所有可推薦的電影。")


st.set_page_config(page_title="RecGCL 電影推薦實驗室", layout="wide")
st.image(str(ROOT / "recgcl-logo.png"), width=180)
st.title("電影推薦實驗室")
st.caption("MovieLens 1M · 比較 RecGCL 個人化排序與 MMR 多樣性重排")
catalog = movie_catalog(ROOT / "dataset/ml-1m/ml-1m.item")
with st.form("query"):
    left, right = st.columns(2)
    user = left.text_input("使用者 ID", value="1")
    weight = right.slider("MMR 相關性權重 λ", 0.0, 1.0, 0.25, 0.05,
                          help="越小越重視電影之間的差異，1 會保留原始排序。")
    st.form_submit_button("比較片單", type="primary")
if not user.strip():
    st.info("請輸入使用者 ID。")
    st.stop()
try:
    original = recommend(user, 1)
    hits = original["recommendations"]
    if original["strategy"] == "popularity":
        st.subheader("熱門電影")
        st.caption("這位使用者沒有訓練互動紀錄，依互動過的使用者人數排序。")
        show_list(hits)
    else:
        varied = hits if weight == 1 else recommend(user, weight)["recommendations"]
        ranks = {hit["item_id"]: pos for pos, hit in enumerate(hits, 1)}
        retained = sum(hit["item_id"] in ranks for hit in varied)
        st.caption(f"使用者 {user} · 兩份片單共有 {retained} 部電影")
        left, right = st.columns(2)
        with left:
            st.subheader("原始推薦")
            show_list(hits)
        with right:
            st.subheader("MMR 重排")
            show_list(varied, ranks)
except (URLError, TimeoutError, ConnectionError, ValueError) as exc:
    st.error(f"無法取得推薦。請確認 FastAPI 已啟動且 RECGCL_API_URL 正確。({type(exc).__name__})")
