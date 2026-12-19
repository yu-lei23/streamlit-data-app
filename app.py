# -*- coding: utf-8 -*-
"""
数据与文本处理工作台
====================
基于 Streamlit 的在线数据处理应用：
  · 表格数据：概览 / 清洗 / 筛选聚合 / 可视化
  · 文本数据：分词词频 / 词云 / 情感分析

作者：喻磊（20258121048）
运行：streamlit run app.py
"""
import html
import io
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="数据与文本处理工作台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# ---------------------------------------------------------------- 样式
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1250px;}
    h1, h2, h3 {color: #8E141E;}
    .hero {
        background: linear-gradient(120deg, #7A0C13 0%, #A61B29 60%, #C0343F 100%);
        border-radius: 16px; padding: 26px 32px; color: #fff; margin-bottom: 6px;
    }
    .hero h1 {color:#fff; margin:0 0 6px 0; font-size: 30px; letter-spacing: 1px;}
    .hero p {margin:0; color:#F3DCC8; font-size: 14px;}
    .stat-card {
        background:#fff; border:1px solid #EFE6D8; border-radius:12px;
        padding:14px 18px; height:100%;
    }
    .stat-card .k {color:#8A8A8A; font-size:12px;}
    .stat-card .v {color:#A61B29; font-size:24px; font-weight:700;}
    .tip {background:#FBF6EE; border-left:4px solid #C19755; padding:10px 14px;
          border-radius:6px; color:#5A5A5A; font-size:13px;}
    div[data-testid="stMetricValue"] {color:#A61B29;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- 工具函数
ENC_LIST = ["utf-8-sig", "utf-8", "gbk", "gb18030"]


@st.cache_data(show_spinner=False)
def load_sample_table() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, "orders.csv"), encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def load_sample_text() -> str:
    with open(os.path.join(DATA_DIR, "comments.txt"), encoding="utf-8") as f:
        return f.read()


def read_any_table(file) -> pd.DataFrame:
    """读取上传的 CSV / Excel，自动尝试多种编码"""
    name = file.name.lower()
    raw = file.getvalue()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    last_err = None
    for enc in ENC_LIST:
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise ValueError(f"无法解析该文件：{last_err}")


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    out = pd.DataFrame({
        "字段": miss.index,
        "缺失数": miss.values,
        "缺失率(%)": (miss.values / max(len(df), 1) * 100).round(1),
        "数据类型": [str(t) for t in df.dtypes.values],
    })
    return out.sort_values("缺失数", ascending=False)


def detect_outliers(series: pd.Series) -> pd.Series:
    """IQR 法返回布尔掩码"""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return (series < low) | (series > high)


# ---------------------------------------------------------------- 分词与情感
STOPWORDS = set(
    """的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 她们 它们 自己
    这 那 这个 那个 这些 那些 很 非常 还 也 又 在 有 我 你 他 她 它 不 人 上 中 下
    为 以 于 之 其 被 把 让 给 对 从 到 但 却 并 且 如果 因为 所以 可以 已经 进行
    什么 怎么 这样 那样 一些 一样 时候 现在 还是 只是 不过 而且 然后 就是 这种
    啊 吧 呢 哦 嗯 呀 哈 的话 觉得 真的 比较 感觉 有点 一直 知道 因为 所以""".split()
)


def tokenize(text: str, extra_stop: str = "") -> list:
    try:
        import jieba
    except Exception:  # pragma: no cover
        return re.findall(r"[\u4e00-\u9fa5]{2,}", text)
    stop = STOPWORDS | {w.strip() for w in re.split(r"[,，\s]+", extra_stop) if w.strip()}
    words = []
    for w in jieba.lcut(text):
        w = w.strip()
        if len(w) < 2:
            continue
        if not re.search(r"[\u4e00-\u9fa5A-Za-z]", w):
            continue
        if w in stop:
            continue
        words.append(w)
    return words


POS_WORDS = set(
    """好 很好 不错 喜欢 满意 推荐 优秀 惊喜 划算 便宜 快 清晰 流畅 舒服 漂亮 精致
    强大 稳定 值得 给力 良心 方便 实用 耐用 完美 超出预期 点赞 支持 回购 满意感
    贴心 专业 高效 省心 实惠 划算 质感 好用 棒 赞 优秀 好评""".split()
)
NEG_WORDS = set(
    """差 很差 糟糕 失望 垃圾 难用 卡顿 慢 贵 后悔 退货 翻车 一般 不行 问题 故障
    噪音 发热 掉漆 假货 骗人 差评 投诉 次品 不推荐 浪费 质量差 服务差 敷衍 拖延
    漏水 断裂 模糊 粗糙 失败 难吃 难受 生气 无语 恶心 坑 缺陷 瑕疵""".split()
)


def lexicon_sentiment(text: str) -> float:
    """简易词典法情感值（0~1），作为 snownlp 不可用时的兜底"""
    pos = sum(1 for w in POS_WORDS if w in text)
    neg = sum(1 for w in NEG_WORDS if w in text)
    if pos + neg == 0:
        return 0.5
    return round((pos + 0.5) / (pos + neg + 1), 4)


def score_sentiment(text: str):
    """返回 (分值, 方法名)"""
    try:
        from snownlp import SnowNLP
        return float(SnowNLP(text).sentiments), "snownlp"
    except Exception:
        return lexicon_sentiment(text), "词典法"


def sentiment_label(score: float) -> str:
    if score >= 0.6:
        return "正面"
    if score <= 0.4:
        return "负面"
    return "中性"


def html_wordcloud(freq: Counter, palette) -> str:
    if not freq:
        return "<p>暂无词频数据</p>"
    items = freq.most_common(60)
    mx, mn = items[0][1], items[-1][1]
    span = max(mx - mn, 1)
    parts = []
    for i, (w, c) in enumerate(items):
        size = 15 + (c - mn) / span * 44
        color = palette[i % len(palette)]
        parts.append(
            f'<span style="font-size:{size:.0f}px;color:{color};margin:7px 11px;'
            f'display:inline-block;line-height:1.1;">{html.escape(w)}</span>'
        )
    return (
        '<div style="text-align:center;padding:22px 10px;background:#fff;'
        'border:1px solid #EFE6D8;border-radius:14px;">' + "".join(parts) + "</div>"
    )


# ---------------------------------------------------------------- 顶部
st.markdown(
    """
    <div class="hero">
      <h1>📊 数据与文本处理工作台</h1>
      <p>表格数据清洗 · 筛选聚合 · 可视化 ｜ 中文分词 · 词频统计 · 词云 · 情感分析</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### ⚙️ 数据源")
    source = st.radio("选择数据来源", ["内置示例数据", "上传本地文件"], index=0)
    uploaded = None
    if source == "上传本地文件":
        uploaded = st.file_uploader("上传 CSV / Excel", type=["csv", "xlsx", "xls"])
    st.divider()
    st.markdown("### 📌 使用提示")
    st.caption("1. 先加载表格数据，再进行清洗、筛选与绘图；")
    st.caption("2. 文本分析支持上传 txt 或直接粘贴；")
    st.caption("3. 所有处理均在浏览器会话内完成，不上传服务器保存。")
    st.divider()
    st.caption("作者：喻磊 · 20258121048")

# 载入表格数据
df = None
if source == "内置示例数据":
    df = load_sample_table()
elif uploaded is not None:
    try:
        df = read_any_table(uploaded)
        st.sidebar.success(f"已读取 {uploaded.name}：{df.shape[0]} 行 × {df.shape[1]} 列")
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f"读取失败：{e}")

if df is not None:
    st.session_state["df"] = df
else:
    df = st.session_state.get("df")

tabs = st.tabs(["📋 数据概览", "🧹 数据清洗", "🔎 筛选与聚合", "📈 可视化", "🔤 文本分析", "💬 情感分析"])

# ================================================= 1 概览
with tabs[0]:
    if df is None:
        st.info("请在左侧选择“内置示例数据”或上传一个 CSV / Excel 文件。")
    else:
        c1, c2, c3, c4 = st.columns(4)
        total_cells = df.shape[0] * df.shape[1]
        miss_rate = df.isna().sum().sum() / max(total_cells, 1) * 100
        c1.metric("数据行数", f"{df.shape[0]:,}")
        c2.metric("字段数", df.shape[1])
        c3.metric("缺失率", f"{miss_rate:.1f}%")
        c4.metric("重复行", int(df.duplicated().sum()))

        st.markdown("#### 字段与缺失情况")
        st.dataframe(missing_summary(df), width="stretch", hide_index=True)

        left, right = st.columns([1.1, 1])
        with left:
            st.markdown("#### 数值字段描述统计")
            num = df.select_dtypes(include=[np.number])
            if num.empty:
                st.caption("当前数据没有数值字段。")
            else:
                st.dataframe(num.describe().T.round(2), width="stretch")
        with right:
            st.markdown("#### 缺失最多的字段")
            ms = df.isna().sum().sort_values(ascending=False).head(8)
            ms = ms[ms > 0]
            if ms.empty:
                st.success("数据完整，没有缺失值。")
            else:
                fig = px.bar(x=ms.index, y=ms.values, labels={"x": "字段", "y": "缺失数"},
                             color=ms.values, color_continuous_scale=["#F3DCC8", "#A61B29"])
                fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                                  coloraxis_showscale=False)
                st.plotly_chart(fig, width="stretch")

        st.markdown("#### 数据预览（前 20 行）")
        st.dataframe(df.head(20), width="stretch")

# ================================================= 2 清洗
with tabs[1]:
    if df is None:
        st.info("请先在左侧加载数据。")
    else:
        st.markdown("#### 选择清洗操作（可组合）")
        c1, c2, c3 = st.columns(3)
        with c1:
            do_dedup = st.checkbox("删除完全重复的行", value=True)
            drop_na_rows = st.checkbox("删除含缺失值的行", value=False)
        with c2:
            fill_na = st.checkbox("填充缺失值", value=True)
            fill_strategy = st.selectbox("填充策略", ["数值列取中位数、类别列取众数", "数值列取均值、类别列填“未知”"])
        with c3:
            handle_outlier = st.checkbox("处理数值异常值（IQR 法）", value=False)
            outlier_action = st.selectbox("异常值处理方式", ["截断到边界值", "删除异常行"])

        if st.button("▶ 执行清洗", type="primary"):
            before = df.shape
            d = df.copy()
            log = []

            if do_dedup:
                n0 = len(d)
                d = d.drop_duplicates()
                log.append(f"删除重复行 {n0 - len(d)} 行")
            if drop_na_rows:
                n0 = len(d)
                d = d.dropna()
                log.append(f"删除含缺失值的行 {n0 - len(d)} 行")
            if fill_na:
                filled = 0
                for col in d.columns:
                    if d[col].isna().sum() == 0:
                        continue
                    filled += int(d[col].isna().sum())
                    if pd.api.types.is_numeric_dtype(d[col]):
                        val = d[col].median() if fill_strategy.startswith("数值列取中位数") else d[col].mean()
                        d[col] = d[col].fillna(round(val, 2) if pd.notna(val) else 0)
                    else:
                        if fill_strategy.startswith("数值列取中位数"):
                            mode = d[col].mode()
                            d[col] = d[col].fillna(mode.iloc[0] if len(mode) else "未知")
                        else:
                            d[col] = d[col].fillna("未知")
                log.append(f"填充缺失值 {filled} 个")
            if handle_outlier:
                num_cols = d.select_dtypes(include=[np.number]).columns
                cnt = 0
                for col in num_cols:
                    mask = detect_outliers(d[col].dropna())
                    cnt += int(mask.sum())
                    if outlier_action == "删除异常行":
                        d = d.loc[~d.index.isin(d[col].dropna()[mask].index)]
                    else:
                        q1, q3 = d[col].quantile(0.25), d[col].quantile(0.75)
                        iqr = q3 - q1
                        d[col] = d[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
                log.append(f"处理数值异常值 {cnt} 个")

            st.session_state["clean_df"] = d
            st.session_state["clean_log"] = log
            st.success(f"清洗完成：{before[0]} 行 × {before[1]} 列 → {d.shape[0]} 行 × {d.shape[1]} 列")

        if "clean_df" in st.session_state:
            d = st.session_state["clean_df"]
            for item in st.session_state.get("clean_log", []):
                st.write("· " + item)
            st.dataframe(d.head(20), width="stretch")
            st.download_button(
                "⬇ 下载清洗后的数据（CSV）",
                d.to_csv(index=False).encode("utf-8-sig"),
                file_name="cleaned_data.csv",
                mime="text/csv",
            )
            if st.button("将清洗结果设为当前数据"):
                st.session_state["df"] = d
                st.success("已更新，切换到其他标签页即可使用清洗后的数据。")
                st.rerun()

# ================================================= 3 筛选与聚合
with tabs[2]:
    if df is None:
        st.info("请先在左侧加载数据。")
    else:
        st.markdown("#### 条件筛选")
        c1, c2, c3 = st.columns([1.2, 1, 1.4])
        col = c1.selectbox("选择字段", df.columns, key="filter_col")
        is_num = pd.api.types.is_numeric_dtype(df[col])
        ops = ["==", "!=", ">", ">=", "<", "<=", "包含"] if not is_num else ["==", "!=", ">", ">=", "<", "<="]
        op = c2.selectbox("比较方式", ops, key="filter_op")
        if is_num:
            _med = pd.to_numeric(df[col], errors="coerce").median()
            val = c3.number_input("阈值", value=float(_med) if pd.notna(_med) else 0.0)
        else:
            options = sorted(df[col].dropna().astype(str).unique().tolist())[:200]
            val = c3.selectbox("取值", options if options else [""], key="filter_val")

        filtered = df.copy()
        if is_num and op != "包含":
            s = pd.to_numeric(filtered[col], errors="coerce")
            m = {"==": s == val, "!=": s != val, ">": s > val, ">=": s >= val,
                 "<": s < val, "<=": s <= val}[op]
            filtered = filtered[m.fillna(False)]
        else:
            s = filtered[col].astype(str)
            filtered = filtered[s.str.contains(str(val), na=False)] if op == "包含" else filtered[s == str(val)]

        st.caption(f"筛选结果：{len(filtered)} 行 / 共 {len(df)} 行")
        st.dataframe(filtered.head(50), width="stretch")

        st.markdown("#### 分组聚合")
        c1, c2, c3 = st.columns([1.4, 1.4, 1])
        gcols = c1.multiselect("分组字段", df.columns.tolist(), default=[df.columns[0]])
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        vcol = c2.selectbox("统计字段", num_cols if num_cols else df.columns.tolist())
        how = c3.selectbox("统计方式", ["求和", "均值", "计数", "最大值", "最小值"])
        if gcols:
            fn = {"求和": "sum", "均值": "mean", "计数": "count", "最大值": "max", "最小值": "min"}[how]
            try:
                out = filtered.groupby(gcols)[vcol].agg(fn).reset_index()
                out.columns = gcols + [f"{vcol}_{how}"]
                out = out.sort_values(out.columns[-1], ascending=False)
                st.dataframe(out, width="stretch", hide_index=True)
                st.download_button("⬇ 下载聚合结果（CSV）",
                                   out.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="groupby_result.csv", mime="text/csv")
            except Exception as e:  # noqa: BLE001
                st.warning(f"无法按该方式聚合：{e}")

        with st.expander("透视表（可选）"):
            c1, c2, c3 = st.columns(3)
            idx = c1.selectbox("行索引", df.columns.tolist(), key="pv_idx")
            cols = c2.selectbox("列字段", df.columns.tolist(), index=min(1, len(df.columns) - 1), key="pv_col")
            vals = c3.selectbox("数值字段", num_cols if num_cols else df.columns.tolist(), key="pv_val")
            agg = st.selectbox("聚合函数", ["sum", "mean", "count"], key="pv_agg")
            try:
                pv = pd.pivot_table(df, index=idx, columns=cols, values=vals,
                                    aggfunc=agg, fill_value=0)
                st.dataframe(pv.round(2), width="stretch")
            except Exception as e:  # noqa: BLE001
                st.warning(f"透视失败：{e}")

# ================================================= 4 可视化
with tabs[3]:
    if df is None:
        st.info("请先在左侧加载数据。")
    else:
        st.markdown("#### 图表配置")
        c1, c2, c3, c4 = st.columns(4)
        chart = c1.selectbox("图表类型", ["柱状图", "折线图", "饼图", "散点图", "直方图", "箱线图"])
        cols = df.columns.tolist()
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        x = c2.selectbox("X 轴（维度）", cols, index=0)
        y = c3.selectbox("Y 轴（数值）", num_cols if num_cols else cols, index=0)
        color = c4.selectbox("颜色分组（可选）", ["（无）"] + cols)

        d = df.copy()
        kw = {}
        if color != "（无）":
            kw["color"] = color

        try:
            if chart == "柱状图":
                agg = d.groupby(x, as_index=False)[y].sum().sort_values(y, ascending=False).head(20)
                fig = px.bar(agg, x=x, y=y, text_auto=".2s", color_discrete_sequence=["#A61B29"])
            elif chart == "折线图":
                fig = px.line(d.sort_values(x), x=x, y=y, markers=True, **kw)
            elif chart == "饼图":
                agg = d.groupby(x, as_index=False)[y].sum()
                fig = px.pie(agg, names=x, values=y, hole=0.42)
            elif chart == "散点图":
                fig = px.scatter(d, x=x, y=y, **kw)
            elif chart == "直方图":
                fig = px.histogram(d, x=y, nbins=30, color_discrete_sequence=["#C0343F"])
            else:
                fig = px.box(d, x=x, y=y, **kw)
            fig.update_layout(height=460, margin=dict(l=10, r=10, t=30, b=10),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")
        except Exception as e:  # noqa: BLE001
            st.warning(f"该图表暂不支持当前字段组合：{e}")

# ================================================= 5 文本分析
with tabs[4]:
    st.markdown("#### 文本输入")
    c1, c2 = st.columns([1, 1])
    with c1:
        txt_file = st.file_uploader("上传 txt 文件", type=["txt"], key="txt_up")
    with c2:
        use_sample = st.checkbox("使用内置示例文本（商品评论）", value=True)

    text = ""
    if txt_file is not None:
        raw = txt_file.getvalue()
        for enc in ENC_LIST:
            try:
                text = raw.decode(enc)
                break
            except Exception:  # noqa: BLE001
                continue
    elif use_sample:
        text = load_sample_text()

    text = st.text_area("或在此粘贴 / 编辑文本", value=text, height=180)

    c1, c2, c3 = st.columns([1, 1.4, 1])
    topn = c1.slider("显示词数 Top N", 5, 50, 15)
    extra_stop = c2.text_input("自定义停用词（用逗号分隔）", "")
    min_len = c3.slider("最短词长", 2, 4, 2)

    if text.strip():
        words = [w for w in tokenize(text, extra_stop) if len(w) >= min_len]
        freq = Counter(words)
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("总字数", len(text))
        s2.metric("分词数", len(words))
        s3.metric("去重词数", len(freq))
        s4.metric("句子数", max(len(re.split(r"[。！？!?；;\n]+", text.strip())) - 1, 1))

        if freq:
            top = pd.DataFrame(freq.most_common(topn), columns=["词语", "词频"])
            c1, c2 = st.columns([1, 1.15])
            with c1:
                st.markdown("#### 高频词")
                st.dataframe(top, width="stretch", hide_index=True, height=380)
            with c2:
                st.markdown("#### 词频柱状图")
                fig = px.bar(top.sort_values("词频"), x="词频", y="词语", orientation="h",
                             color="词频", color_continuous_scale=["#F3DCC8", "#A61B29"])
                fig.update_layout(height=380, coloraxis_showscale=False,
                                  margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, width="stretch")

            st.markdown("#### 词云")
            palette = ["#A61B29", "#C0343F", "#C19755", "#8E141E", "#B3603F",
                       "#D08A6A", "#7A0C13", "#A97C50"]
            st.markdown(html_wordcloud(freq, palette), unsafe_allow_html=True)
            st.download_button("⬇ 下载词频表（CSV）",
                               top.to_csv(index=False).encode("utf-8-sig"),
                               file_name="word_freq.csv", mime="text/csv")
        else:
            st.warning("没有可统计的词语，请检查文本内容或停用词设置。")

# ================================================= 6 情感分析
with tabs[5]:
    st.markdown("#### 情感分析（逐行分析，一行一条评论）")
    default_text = "这个手机性价比很高，用起来很流畅，非常满意。\n物流太慢了，包装还破损了，有点失望。\n东西还行吧，中规中矩，没有特别的惊喜。"
    if "text" in locals() and text.strip():
        default_text = "\n".join([ln for ln in text.splitlines() if ln.strip()][:20])

    content = st.text_area("输入待分析文本", value=default_text, height=160)
    c1, c2 = st.columns([1, 3])
    with c1:
        run = st.button("🔍 开始分析", type="primary")
    with c2:
        st.caption("分值 > 0.6 判为正面，< 0.4 判为负面，其余为中性。")

    if run and content.strip():
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        rows, method = [], "snownlp"
        for ln in lines:
            sc, method = score_sentiment(ln)
            rows.append({"文本": ln, "情感分值": round(sc, 3), "倾向": sentiment_label(sc)})
        res = pd.DataFrame(rows)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("分析条数", len(res))
        m2.metric("平均分值", f"{res['情感分值'].mean():.3f}")
        m3.metric("正面条数", int((res["倾向"] == "正面").sum()))
        m4.metric("负面条数", int((res["倾向"] == "负面").sum()))
        st.caption(f"分析引擎：{method}")

        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.dataframe(res, width="stretch", hide_index=True)
        with c2:
            dist = res["倾向"].value_counts()
            fig = px.pie(values=dist.values, names=dist.index, hole=0.45,
                         color=dist.index,
                         color_discrete_map={"正面": "#A61B29", "中性": "#C19755", "负面": "#6B6B6B"})
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, width="stretch")

        fig2 = px.bar(res, x="文本", y="情感分值", color="倾向",
                      color_discrete_map={"正面": "#A61B29", "中性": "#C19755", "负面": "#7A7A7A"})
        fig2.add_hline(y=0.6, line_dash="dot", line_color="#A61B29")
        fig2.add_hline(y=0.4, line_dash="dot", line_color="#7A7A7A")
        fig2.update_layout(height=340, xaxis_tickangle=-25,
                           margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig2, width="stretch")

        st.download_button("⬇ 下载分析结果（CSV）",
                           res.to_csv(index=False).encode("utf-8-sig"),
                           file_name="sentiment_result.csv", mime="text/csv")

st.markdown(
    '<div class="tip">💡 全部计算在会话内完成，数据不会保存到服务器。'
    "如需批量处理更大的文件，可自行修改 data 目录下的示例数据。</div>",
    unsafe_allow_html=True,
)
