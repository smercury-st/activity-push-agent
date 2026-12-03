# -*- coding: utf-8 -*-
"""活动推流 AI Agent —— 主程序（v2.2：①含数据导入与预估触达，条件组交并混合）。

① 活动信息（目标/简介/预期触达人数）+ 用户数据导入 + AI 生成方案 + 人工确认
   → 预估触达人数：超预期时可 [AI 重新圈选] 或 [按原方案执行]
② 圈选结果与名单（各规则命中、导出）
③ 推流模拟（圈选组 vs 随机对照组）  ④ 效果分析
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

import analysis
import data_utils
import gen_data
import llm
import selector
import simulation
import tag_system
import tagging

st.set_page_config(page_title="活动推流 AI Agent", page_icon="🚀", layout="wide")

# 防搜索引擎收录（noindex）：与"链接不公开"构成双重保险。
# 托管平台无法自定义 robots.txt，这里做两层：①页面内 meta robots（Googlebot 宽容）；
# ②组件脚本向 <head> 注入标准位置标记（主流引擎执行 JS 后遵守）。
# 组件模块（已公告弃用）将来被移除时静默降级，仅剩①层 + 链接不公开的主保障。
st.markdown('<meta name="robots" content="noindex, nofollow">', unsafe_allow_html=True)
try:
    import streamlit.components.v1 as _components
    _components.html(
        "<script>var m=document.createElement('meta');m.name='robots';"
        "m.content='noindex,nofollow';document.head.appendChild(m);</script>",
        height=0)
except Exception:
    pass

st.markdown(
    """<style>
    /* ===== Apple 风格全局 ===== */
    [data-testid="stAppDeployButton"] {display: none !important;}
    [data-testid="stStatusWidget"] {display: none !important;}
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    hr {display: none !important;}

    html, body {
        background: #f5f5f7 !important;
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
                     "PingFang SC", "Microsoft YaHei", sans-serif;
    }
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        background: #f5f5f7 !important;
        font-family: inherit;
        color: #1d1d1f;
    }
    [data-testid="stHeader"] {background: transparent !important;}
    .block-container, [data-testid="stMainBlockContainer"] {
        max-width: 1150px; margin: 0 auto;
        padding: 2.4rem 2.4rem 5rem;
    }

    /* ===== 白色大圆角卡片（st.container(border=True)） ===== */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff; border: none !important;
        border-radius: 18px !important;
        padding: 1.9rem 2.1rem !important;
        box-shadow: none;
    }

    /* ===== 按钮：胶囊形，主=Apple蓝，次=白底细边 ===== */
    .stButton > button {
        border-radius: 980px !important; border: none !important;
        padding: 0.5rem 1.45rem !important;
        font-weight: 600 !important; letter-spacing: -0.01em;
    }
    .stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
        background: #0071e3 !important; color: #ffffff !important;
    }
    .stButton > button[kind="primary"]:hover {background: #0077ed !important;}
    .stButton > button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
        background: #ffffff !important; color: #1d1d1f !important;
        box-shadow: inset 0 0 0 1px #d2d2d7 !important;
    }
    .stDownloadButton > button {
        border-radius: 980px !important; border: none !important;
        padding: 0.5rem 1.45rem !important; font-weight: 600 !important;
        background: #ffffff !important; color: #1d1d1f !important;
        box-shadow: inset 0 0 0 1px #d2d2d7 !important;
    }

    /* ===== 输入控件：浅灰圆角底，聚焦蓝色细环 ===== */
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea {
        background: #f5f5f7 !important; color: #1d1d1f !important;
        border: 1.5px solid transparent !important; border-radius: 10px !important;
    }
    [data-testid="stTextInput"] input:focus, [data-testid="stNumberInput"] input:focus,
    [data-testid="stTextArea"] textarea:focus {
        border-color: #0071e3 !important; background: #ffffff !important;
    }
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
        background: #f5f5f7 !important;
        border: 1.5px solid transparent !important; border-radius: 10px !important;
        box-shadow: none !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #fbfbfd !important;
        border: 1.5px dashed #c7c7cc !important; border-radius: 12px !important;
    }
    input[type="radio"], input[type="checkbox"] {accent-color: #0071e3;}

    /* ===== 指标卡：浅灰圆角底 + 30px 粗数字 ===== */
    [data-testid="stMetric"] {
        background: #fbfbfd; border-radius: 14px; padding: 1rem 1.15rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.85rem !important; font-weight: 700 !important;
        letter-spacing: -0.02em; color: #1d1d1f;
    }
    [data-testid="stMetricLabel"] {font-size: 0.78rem !important; color: #86868b !important;}

    /* ===== 提示条 / 折叠面板 / 进度 ===== */
    [data-testid="stAlert"] {border-radius: 12px !important;}
    [data-testid="stExpander"] {
        border-radius: 14px !important; border-color: #e8e8ed !important;
        background: #ffffff;
    }
    [data-testid="stProgress"] > div > div > div {background-color: #0071e3;}

    /* ===== 侧边栏 ===== */
    [data-testid="stSidebar"] {
        background: #ffffff !important;
        border-right: 1px solid #e8e8ed;
    }
    [data-testid="stDataFrame"] {border-radius: 12px; overflow: hidden;}

    /* ===== 自绘元素：hero / 步骤胶囊 / 区块编号标题 ===== */
    .app-hero {text-align: center; margin: 0.4rem 0 2.1rem;}
    .app-hero .t {font-size: 2.55rem; font-weight: 700; letter-spacing: -0.03em; color: #1d1d1f;}
    .app-hero .s {color: #86868b; font-size: 1.02rem; margin-top: 0.55rem;}
    .app-pills {display: flex; gap: 8px; justify-content: center; flex-wrap: wrap;
                margin-bottom: 2rem;}
    .pill {font-size: 12.5px; padding: 6px 15px; border-radius: 980px;
           background: #e8e8ed; color: #86868b; font-weight: 500;}
    .pill.on {background: #1d1d1f; color: #ffffff;}
    .pill.done {background: #e8e8ed; color: #1d1d1f;}
    .sec-head {display: flex; align-items: baseline; gap: 13px; margin: 0 0 1.05rem;}
    .sec-num {color: #0071e3; font-size: 14px; font-weight: 700; letter-spacing: 0.1em;}
    .sec-title {color: #1d1d1f; font-size: 23px; font-weight: 700; letter-spacing: -0.02em;}
    </style>""",
    unsafe_allow_html=True)

LABELED_SAMPLE = pathlib.Path(__file__).resolve().parent / "data" / "用户标签数据_平台导出1000条.csv"
WUHAN_SAMPLE = pathlib.Path(__file__).resolve().parent / "data" / "用户标签数据_茶话弄武汉1000条.csv"
RAW_SAMPLE = pathlib.Path(__file__).resolve().parent / "data" / "用户行为数据_原始500条.csv"

for k, v in {"model_name": "glm-4-flash", "plan_confirmed": False, "data_ok": False,
             "pushed": False, "events_df": None, "ctrl_events": None,
             "force_plan": False}.items():
    st.session_state.setdefault(k, v)


def _default_api_key():
    """平台 Secrets（云端部署）/ 本地 .streamlit/secrets.toml 中预置的演示 Key。
    仅在服务端解析，绝不写入任何页面控件（控件状态会回传访客浏览器）。
    strip() 防御 Secrets 粘贴时混入的首尾空格/换行导致的鉴权失败。"""
    try:
        return (st.secrets.get("DEFAULT_API_KEY", "") or "").strip()
    except Exception:
        return ""  # 未配置 Secrets（本地默认状态）


def _effective_api_key():
    """实际生效的云端 Key：访客自填优先，否则用平台 Secrets 的内置演示 Key。
    安全要点：内置 Key 仅在服务端解析，绝不写入任何页面控件——
    Streamlit 控件状态会回传访客浏览器，掩码显示防不住抓包。"""
    return (st.session_state.get("api_key_custom") or "").strip() or _default_api_key()


def _llm_mode():
    return llm.LABEL2MODE.get(st.session_state.llm_mode, llm.MODE_MOCK)


def _llm_base_url():
    if _llm_mode() != llm.MODE_API:
        return ""
    prov = llm.PROVIDERS.get(st.session_state.get("provider", "zhipu"), {})
    return prov.get("base_url") or st.session_state.get("custom_url", "")


def _clear_push():
    for k in ("events_df", "ctrl_events", "push_cfg"):
        st.session_state.pop(k, None)
    st.session_state.pushed = False


def _clear_selection():
    """方案变化时清下游结果；数据状态（data_ok/raw_df 等）保留，仅重新导入时清。"""
    for k in ("selection",):
        st.session_state.pop(k, None)
    _clear_push()


def _flat_rules(plan: dict) -> list:
    return [r for g in (plan.get("条件组") or [plan.get("圈选规则") or []]) for r in g]


def _reset_plan_edit(plan: dict):
    """方案更新时重建编辑器状态。rid 带版本号：新方案的控件 key 全新，
    避免 Streamlit 控件状态按旧 key 粘滞导致页面显示旧规则。"""
    st.session_state._plan_ver = st.session_state.get("_plan_ver", 0) + 1
    ver = st.session_state._plan_ver
    groups = plan.get("条件组") or [plan.get("圈选规则") or []]
    st.session_state.plan_edit = {
        "条件组": [[dict(r) for r in g] for g in groups],
        "排除规则": [dict(r) for r in plan.get("排除规则", [])]}
    st.session_state.group_ids = [[f"v{ver}g{gi}r{ri}" for ri in range(len(g))]
                                  for gi, g in enumerate(groups)]
    st.session_state.excl_ids = [f"v{ver}e{n}" for n in range(len(plan.get("排除规则", [])))]
    st.session_state._id_seq = 100


# ---------------------------------------------------------------- 侧边栏
with st.sidebar:
    st.title("⚙️ 控制面板")
    # 引擎/服务商/Key/模拟参数统一收进折叠区：部署版默认内置 Key + 云端引擎，
    # 访客开箱即用、无需理解引擎细节；本地未配 Key 时自动展开便于配置。
    with st.expander("⚙️ AI 引擎与模拟参数（高级）", expanded=not _default_api_key()):
        _mode_opts = list(llm.MODE_LABELS.values())
        _mode_idx = 0  # 默认模拟 AI（零联网）
        if _default_api_key():  # 部署版已内置演示 Key → 默认云端 GLM，访客开箱即用
            for _i, _lbl in enumerate(_mode_opts):
                if "云端" in _lbl:
                    _mode_idx = _i
                    break
        st.selectbox("AI 引擎", _mode_opts, key="llm_mode", index=_mode_idx)
        st.session_state.setdefault("provider", "zhipu")

        def _on_provider_change():
            rec = llm.PROVIDERS[st.session_state.provider]["推荐模型"]
            st.session_state.model_name = ("glm-4-flash" if st.session_state.provider == "zhipu"
                                           else (rec[0] if rec else ""))

        if _llm_mode() == llm.MODE_API:
            st.selectbox("云端服务商", options=list(llm.PROVIDERS.keys()),
                         format_func=lambda k: llm.PROVIDERS[k]["名称"],
                         key="provider", on_change=_on_provider_change)
            prov = llm.PROVIDERS[st.session_state.provider]
            st.caption(prov["说明"])
            st.text_input("模型名称", key="model_name")
            if prov["推荐模型"]:
                st.caption("可选：" + "、".join(prov["推荐模型"]))
            if st.session_state.provider == "custom":
                st.text_input("接口地址（OpenAI 兼容，如 https://xxx/v1）", key="custom_url",
                              placeholder="https://api.example.com/v1")
            st.text_input("使用自己的 API Key（可选）", type="password", key="api_key_custom",
                          help="仅保存在本页内存中，关闭页面即消失；留空则使用系统内置演示 Key")
            if _default_api_key():
                st.caption("✅ 已内置演示 Key（服务端保密，访客不可见），可直接体验；也可在上方填入自己的 Key 替换")
            else:
                st.caption("未配置内置 Key：请填入你的 API Key 才能使用云端 AI")
            if st.button("🔗 测试云端连接", key="btn_test_api"):
                with st.spinner("正在测试连接…"):
                    st.session_state["api_test_result"] = llm.test_api_connection(
                        st.session_state.model_name, _effective_api_key(),
                        base_url=_llm_base_url())
        else:
            st.text_input("模型名称（Ollama 填本地模型，如 qwen2.5:7b-instruct）", key="model_name")
        if "api_test_result" in st.session_state:
            msg = st.session_state.pop("api_test_result")
            (st.success if msg.startswith("连接成功") else st.error)(msg)
        st.checkbox("每次推流随机模拟（结果不重复）", value=True, key="sim_random")
        st.slider("模拟推流批次数", 4, 20, 10, key="n_batches")
        st.slider("固定随机种子（关闭随机模式时生效）", 0, 9999, 42, key="sim_seed",
                  disabled=st.session_state.get("sim_random", True))
    if st.button("🔄 重置全部流程"):
        st.session_state.clear()
        st.rerun()
    with st.expander("📞 最近 AI 调用记录"):
        log = llm.get_call_log()
        if log:
            st.dataframe(pd.DataFrame(log), width="stretch", height=240)
        else:
            st.caption("暂无真实 LLM 调用记录（模拟 AI 模式不联网）。")
    with st.expander("🔒 数据与访问安全说明"):
        st.markdown(
            "- 本地运行仅监听本机（127.0.0.1）；云端部署版链接不公开，且页面注入 noindex 标记，搜索引擎不会收录\n"
            "- 圈选是**本地集合运算**，不上传任何用户数据\n"
            "- 仅“云端”引擎联网：发送活动文本、字段名/前3行示例、④的汇总统计指标（均不含用户ID与明细）\n"
            "- 课堂演示采用概率模拟（不发生真实推送）；生产环境对接真实投放平台并实时回收数据")

_hero_steps = ["方案与数据", "圈选名单", "推流模拟", "效果分析"]
_hero_flags = [bool(st.session_state.get("plan_confirmed")),
               "selection" in st.session_state,
               bool(st.session_state.get("pushed")),
               st.session_state.get("events_df") is not None]


def _pill_cls(i: int, done: bool) -> str:
    if done:
        return "done"
    return "on" if True in _hero_flags[:i] else ""


_pills = "".join(
    f'<span class="pill {_pill_cls(i, f)}">{s}</span>'
    for i, (s, f) in enumerate(zip(_hero_steps, _hero_flags)))
st.markdown(
    '<div class="app-hero"><div class="t">活动推流 AI Agent</div>'
    '<div class="s">通用人群圈选 · AI 生成方案 · 数据闭环迭代</div></div>'
    f'<div class="app-pills">{_pills}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- 工具
def _excel_bytes(sheets: dict) -> bytes:
    import io
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in sheets.items():
            df.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()


def _small_fig(fig):
    fig.update_layout(height=280, margin=dict(t=36, l=10, r=10, b=10))
    return fig


def _funnel_fig(s: dict, title: str, height: int = 460):
    """漏斗看板（参考成熟转化漏斗 UI）：
    每级梯形内嵌 大数字 + 较上一级转化率 + 占推送比；同色系渐变、隐藏坐标轴、收紧留白。"""
    import plotly.graph_objects as go
    names = ["推送", "到达", "点击", "转化"]
    vals = [s["推送人数"], s["到达人数"], s["点击人数"], s["转化人数"]]
    push = max(vals[0], 1)
    texts = []
    for i, v in enumerate(vals):
        if i == 0:
            texts.append(f"<b>{v:,}</b> 人<br><span style='font-size:13px'>占推送 100%</span>")
        else:
            prev_rate = v / max(vals[i - 1], 1)
            texts.append(f"<b>{v:,}</b> 人<br><span style='font-size:13px'>"
                         f"较上级 {prev_rate:.0%} ｜ 占推送 {v / push:.0%}</span>")
    fig = go.Figure(go.Funnel(
        y=names, x=vals, text=texts, textinfo="text", textposition="inside",
        textfont_size=18,
        marker={"color": ["#1668a3", "#2f86c4", "#5fa8d9", "#93c7e8"],
                "line": {"width": 0}},
        connector={"line": {"color": "#c9d6e3", "width": 1, "dash": "solid"}},
        hovertemplate="%{y}：%{x:,} 人<extra></extra>"))
    fig.update_layout(
        title=dict(text=title, font=dict(size=17), x=0.01, xanchor="left"),
        height=height, margin=dict(t=52, l=8, r=8, b=14),
        yaxis=dict(tickfont=dict(size=15), ticksuffix="   ", showline=False),
        xaxis_visible=False, xaxis_showgrid=False,
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        uniformtext=dict(minsize=12, mode="hide"))
    return fig


def _rule_perf_fig(rule_perf: pd.DataFrame, overall: float):
    """分规则转化率 · 水平条形看板：数值标签外置、整体参考线、色深随转化率、悬停明细。"""
    import plotly.graph_objects as go
    rp = rule_perf.sort_values("转化率")
    vmax = max(rp["转化率"].max() if len(rp) else 0, overall) * 1.25 or 0.01
    fig = go.Figure(go.Bar(
        x=rp["转化率"], y=rp["规则"], orientation="h",
        marker=dict(color=rp["转化率"], colorscale="Blues", cmin=0, cmax=vmax,
                    line=dict(width=0)),
        text=[f"{v:.1%}" for v in rp["转化率"]],
        textposition="outside", textfont=dict(size=13, color="#1f3b57"),
        customdata=np.stack([rp["命中人数"], rp["转化数"]], axis=-1),
        hovertemplate="%{y}<br>转化率 %{x:.1%} ｜ 命中 %{customdata[0]} 人 ｜ 转化 %{customdata[1]} 人"
                      "<extra></extra>"))
    fig.add_vline(x=overall, line_dash="dot", line_color="#e15759", line_width=1.5,
                  annotation_text=f"整体 {overall:.1%}",
                  annotation_font_size=11, annotation_font_color="#e15759")
    fig.update_layout(
        title=dict(text="分规则转化率", font=dict(size=16), x=0.01, xanchor="left"),
        height=max(240, 42 * len(rp) + 96), margin=dict(t=50, l=8, r=42, b=16),
        xaxis=dict(tickformat=".0%", range=[0, vmax], gridcolor="#eef2f6",
                   zeroline=False, tickfont=dict(size=11)),
        yaxis=dict(tickfont=dict(size=12.5), automargin=True),
        showlegend=False, plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
    return fig


def _hitcount_fig(hitcount: pd.DataFrame, overall: float):
    """命中规则数 × 转化率 · 柱状看板：数值标签、整体参考线、悬停显示人数。"""
    import plotly.graph_objects as go
    hc = hitcount.copy()
    hc["组"] = hc["命中规则数"].astype(str) + " 条"
    vmax = max(hc["转化率"].max() if len(hc) else 0, overall) * 1.3 or 0.01
    fig = go.Figure(go.Bar(
        x=hc["组"], y=hc["转化率"],
        marker=dict(color="#2f86c4", line=dict(width=0)),
        text=[f"{v:.1%}<br><span style='font-size:11px;color:#6b7c8f'>{n} 人</span>"
              for v, n in zip(hc["转化率"], hc["用户数"])],
        textposition="outside", textfont=dict(size=13, color="#1f3b57"),
        customdata=hc["用户数"],
        hovertemplate="命中 %{x}<br>转化率 %{y:.1%} ｜ %{customdata} 人<extra></extra>"))
    fig.add_hline(y=overall, line_dash="dot", line_color="#e15759", line_width=1.5,
                  annotation_text=f"整体 {overall:.1%}",
                  annotation_font_size=11, annotation_font_color="#e15759")
    fig.update_layout(
        title=dict(text="命中规则数 × 转化率", font=dict(size=16), x=0.01, xanchor="left"),
        height=300, margin=dict(t=50, l=8, r=16, b=16),
        yaxis=dict(tickformat=".0%", range=[0, vmax], gridcolor="#eef2f6",
                   zeroline=False, tickfont=dict(size=11)),
        xaxis=dict(tickfont=dict(size=12.5)),
        showlegend=False, plot_bgcolor="#ffffff", paper_bgcolor="#ffffff")
    return fig


def _do_add_uids(uids: set):
    """人工补圈：写入 manual_added_ids（重算不丢失）+ 立即更新当前人群包 + 补充模拟推送。"""
    sel = st.session_state.selection
    df_all = st.session_state.df
    in_pkg = set(sel["selected"]["用户ID"])
    all_ids = set(df_all["用户ID"])
    valid = {u for u in uids if u in all_ids}
    to_add = valid - in_pkg
    skipped_in = len({u for u in uids if u not in all_ids})
    already = len({u for u in uids if u in in_pkg})
    if not to_add:
        st.info(f"无需补圈：{already} 人已在人群包中，{skipped_in} 个 UID 不在数据表中。")
        return
    manual = st.session_state.get("manual_added_ids") or set()
    st.session_state["manual_added_ids"] = manual | to_add
    for r in st.session_state.get("leak_rows") or []:  # 个案档案标记已补圈（保留记录供报告呈现）
        if r["用户ID"] in to_add:
            r["状态"] = "已人工补圈"
    add_df = df_all[df_all["用户ID"].isin(to_add)].copy()
    add_df["命中规则数"] = 0
    add_df["响应倾向"] = 0.5
    sel["selected"] = pd.concat([sel["selected"], add_df], ignore_index=True)
    sel["入选人数"] = len(sel["selected"])
    st.session_state.selection = sel
    if st.session_state.get("events_df") is not None:
        extra = simulation.run_all(add_df, 2, seed=99)
        st.session_state.events_df = pd.concat(
            [st.session_state.events_df, extra], ignore_index=True)
        st.session_state.pop("report_cache", None)  # 事件变化 → 报告需重生成
    note = (f"✅ 已补圈 {len(to_add)} 人（响应倾向按 0.5 计，重算不丢失）；"
            + (f"{already} 人已在包内跳过；" if already else "")
            + (f"{skipped_in} 个 UID 不在数据表中已忽略；" if skipped_in else "")
            + "演示环境已补充模拟推送，生产环境为向投放平台追加下发。")
    st.success(note)


def _current_seed():
    return None if st.session_state.get("sim_random", True) else int(st.session_state.sim_seed)


# ---------------------------------------------------------------- 值控件与规则编辑器
def _data_values_for(tag_name: str) -> list:
    """从已导入数据中提取该标签列的真实去重取值（多值列自动拆分）。"""
    df = (st.session_state.get("df") if st.session_state.get("df") is not None
          else st.session_state.get("raw_df"))
    if df is None or tag_name not in df.columns:
        return []
    import re as _re
    s = df[tag_name].dropna().astype(str)
    s = s[~s.isin(("未知", "nan"))]
    if s.empty:
        return []
    if s.str.contains("[、,，;；/]").any():
        vals = set()
        for cell in s.head(500):
            vals.update(v.strip() for v in _re.split(r"[、,，;；/]+", cell) if v.strip())
        return sorted(vals)
    return sorted(s.unique())


def _render_value_widget(tag, op, cur, key):
    t = tag["类型"]
    if t == "数值":
        if op == "介于":
            c1, c2, c3 = st.columns([1, 1, 1])
            lo = c1.number_input("最小", 0.0, 200.0, float(cur.get("最小", 0) or 0), 1.0,
                                 key=f"{key}_lo")
            inf = c3.checkbox("上不封顶(∞)", value=cur.get("最大") is None, key=f"{key}_inf")
            hi = None
            if not inf:
                hi = c2.number_input("最大", 0.0, 200.0,
                                     float(cur.get("最大") or min(lo + 30, 120)), 1.0,
                                     key=f"{key}_hi")
            return {"最小": float(lo), "最大": None if inf else float(hi)}
        return st.number_input("值", 0.0, 100000.0, float(cur.get("值", 0) or 0), 1.0,
                               key=f"{key}_v")
    # 类别/多值/时段/等级：数据中有真实取值 → 可输入 + 下方提示最相近选项；
    # 无数据 → 用标签库固定下拉
    opts = [str(v) for v in tag.get("取值", [])]
    data_vals = _data_values_for(tag["名称"])
    if not data_vals and "取值" in tag:
        default = str(cur.get("值") or opts[0])
        return st.selectbox("值", opts, index=opts.index(default) if default in opts else 0,
                            key=f"{key}_v")
    default = str(cur.get("值") or "")
    val = st.text_input("值", value=default, key=f"{key}_v",
                        help=("可选值提示：" + "、".join(data_vals[:8])
                              + (f" …共{len(data_vals)}种" if len(data_vals) > 8 else ""))
                        if data_vals else None)
    return val


_TAG_NAMES = [t["名称"] for _g, tags in tag_system.TAG_GROUPS for t in tags]


def _used_tags(exclude_self=None, gi=None, kind="条件组") -> set:
    """返回已被占用的标签集合。

    查重范围：同一【条件组内】不可重复；跨组允许重复（组间并集语义）；
    排除规则独立一套（与圈选组互不影响）。
    """
    pe = st.session_state.get("plan_edit") or {"条件组": [], "排除规则": []}
    used = set()
    groups = pe.get("条件组") or []
    for j, g in enumerate(groups):
        if kind == "条件组" and gi is not None and j == gi:
            continue  # 本组的标签由调用方自行排除（保留当前编辑行）
        used |= {r.get("标签") for r in g}
    if kind != "条件组":
        # 排除规则行：占用 = 全部圈选组 + 其他排除行
        used |= {r.get("标签") for g in groups for r in g}
        used |= {r.get("标签") for r in pe.get("排除规则", [])}
    else:
        used |= {r.get("标签") for r in pe.get("排除规则", [])}
    used.discard(None)
    if exclude_self:
        used.discard(exclude_self)
    return used


def _render_rule_row(cur, rid, kind, gi=None):
    """渲染一行规则（标签/运算符/值/删除），返回规范化后的规则。
    标签下拉只显示未被其他行占用的标签（同一标签全方案仅允许出现一次）。"""
    c0, c1, c2, c4 = st.columns([2.2, 1.4, 3.0, 0.5])
    # 标签与数据联动：已导入数据的标签列优先且完整保留；未导入的标签置底（也可选，AI 打标兜底可用）
    df_cols = set(st.session_state.df.columns) if "df" in st.session_state else set()
    raw_cols = (set(st.session_state.raw_df.columns)
                if st.session_state.get("raw_df") is not None else set())
    have_cols = df_cols | raw_cols
    avail = [n for n in _TAG_NAMES if n not in _used_tags(exclude_self=cur.get("标签"))]
    avail.sort(key=lambda n: (n not in have_cols,))  # 数据中存在的标签排前面
    if cur.get("标签") in avail:
        avail = [cur["标签"]] + [n for n in avail if n != cur["标签"]]
    name = c0.selectbox("标签", avail,
                        index=avail.index(cur["标签"]) if cur.get("标签") in avail else 0,
                        key=f"{rid}_tag", label_visibility="collapsed")
    tag = tag_system.get_tag(name)
    ops = tag_system.OPERATORS_BY_TYPE.get(tag["类型"], ["等于"])
    op = c1.selectbox("运算符", ops,
                      index=ops.index(cur.get("运算符")) if cur.get("运算符") in ops else 0,
                      key=f"{rid}_op", label_visibility="collapsed")
    with c2:
        val = _render_value_widget(tag, op, cur, f"{rid}")
    del_key = f"{rid}_del"
    if c4.button("🗑", key=del_key, help="删除此规则"):
        rules_ref = (st.session_state.plan_edit[kind][gi]
                     if kind == "条件组" else st.session_state.plan_edit[kind])
        pos = next((i for i, r in enumerate(rules_ref) if id(r) == id(cur)), None)
        if pos is not None:
            rules_ref.pop(pos)
            ids = (st.session_state.group_ids[gi] if kind == "条件组"
                   else st.session_state.excl_ids)
            if pos < len(ids):
                ids.pop(pos)
        _clear_selection()
        st.rerun()
    rule = {"标签": name, "运算符": op}
    rule.update(val if isinstance(val, dict) else {"值": val})
    return rule


def _new_rule(first=None, gi=None, kind="条件组"):
    used = _used_tags(gi=gi, kind=kind)
    name = first if (first and first not in used) else next(
        (n for n in _TAG_NAMES if n not in used), _TAG_NAMES[0])
    tag = tag_system.get_tag(name)
    op0 = tag_system.OPERATORS_BY_TYPE[tag["类型"]][0]
    rule = {"标签": name, "运算符": op0}
    if tag["类型"] == "数值":
        rule.update({"最小": 18, "最大": 50} if op0 == "介于" else {"值": 3})
    else:
        rule["值"] = _data_values_for(name)[0] if _data_values_for(name) else (
            str(tag["取值"][0]) if "取值" in tag else "")
    return rule


def _render_groups_editor():
    """条件组编辑器：组内交集、组间并集。"""
    st.markdown("**圈选条件组**（组内规则取**交集**；组与组之间取**并集**）")
    groups = st.session_state.plan_edit["条件组"]
    ids = st.session_state.group_ids
    new_groups = []
    for gi in range(len(groups)):
        g_rules, g_ids = groups[gi], ids[gi]
        head = st.columns([4, 1])
        head[0].markdown(f"**条件组 {gi + 1}**（同时满足以下全部）"
                         + ("　`∪`" if len(groups) > 1 else ""))
        if head[1].button("删除组", key=f"delgroup_{gi}",
                           disabled=len(groups) <= 1, help="删除整个条件组"):
            st.session_state.plan_edit["条件组"].pop(gi)
            st.session_state.group_ids.pop(gi)
            _clear_selection()
            st.rerun()
        new_rules = []
        for pos, rid in enumerate(list(g_ids)):
            if pos < len(g_rules):
                new_rules.append(_render_rule_row(g_rules[pos], rid, "条件组", gi=gi))
        st.session_state.plan_edit["条件组"][gi] = new_rules
        new_groups.append(new_rules)
        bcol, _ = st.columns([1, 3])
        if bcol.button("＋ 组内添加规则", key=f"addrule_{gi}"):
            st.session_state.plan_edit["条件组"][gi].append(_new_rule(gi=gi))
            st.session_state._id_seq += 1
            st.session_state.group_ids[gi].append(f"g{gi}r{st.session_state._id_seq}")
            _clear_selection()
            st.rerun()
        if gi < len(groups) - 1:
            st.markdown("`∪` **或**")
    if st.button("＋ 新建条件组（并集扩大人群）", key="addgroup"):
        st.session_state.plan_edit["条件组"].append([_new_rule()])
        st.session_state._id_seq += 1
        st.session_state.group_ids.append([f"g{len(groups)}r{st.session_state._id_seq}"])
        _clear_selection()
        st.rerun()
    return new_groups


def _render_excl_editor():
    st.caption("排除规则 = 补集：从圈选结果中再剔除满足以下条件的人")
    rules = st.session_state.plan_edit["排除规则"]
    ids = st.session_state.excl_ids
    if not rules:
        st.caption("（暂无排除规则）")
    new_rules = []
    for pos, rid in enumerate(list(ids)):
        if pos < len(rules):
            new_rules.append(_render_rule_row(rules[pos], rid, "排除规则"))
    st.session_state.plan_edit["排除规则"] = new_rules
    if st.button("＋ 添加排除规则", key="addexcl"):
        used_excl = {r.get("标签") for r in st.session_state.plan_edit["排除规则"]}
        first = next((n for n in _TAG_NAMES if n not in used_excl), "推送权限")
        st.session_state.plan_edit["排除规则"].append(_new_rule(first))
        st.session_state._id_seq += 1
        st.session_state.excl_ids.append(f"e{st.session_state._id_seq}")
        _clear_selection()
        st.rerun()


# ---------------------------------------------------------------- 数据处理
def _norm_uid(df):
    if "user_id" in df.columns and "用户ID" not in df.columns:
        df = df.rename(columns={"user_id": "用户ID"})
    if "用户ID" not in df.columns:
        st.error("⛔ 数据缺少主键列「用户ID」（或 user_id），请核对模板后重新上传。")
        st.stop()
    df["用户ID"] = df["用户ID"].astype(str).str.strip()
    dup = int(df.duplicated("用户ID", keep="first").sum())
    return df.drop_duplicates("用户ID", keep="first").reset_index(drop=True), dup


def _process(raw: pd.DataFrame, source_name: str = ""):
    raw, dup = _norm_uid(raw)
    tag_cols = [c for c in raw.columns if c in tag_system.TAG_INDEX]
    if len(tag_cols) >= 3:
        st.session_state.df = raw
        st.session_state.labeled_ok = True
        st.session_state.raw_df = raw
        note = f"已导入**已打标数据**（识别到 {len(tag_cols)} 个标签列）。"
        if dup:
            note += f" 去重 {dup} 行。"
    else:
        processed, log_df, meta, filled = data_utils.normalize_data(raw)
        st.session_state.raw_processed = (processed, filled, meta)
        st.session_state.labeled_ok = False
        st.session_state.raw_df = raw
        note = ("已导入**原始行为数据**（待方案确认后由 AI 打标兜底生成标签）。")
    st.session_state.data_ok = True
    st.session_state.data_note = note
    st.session_state["raw_df"].attrs["_src_name"] = source_name
    _clear_push()


def _run_tagging_fallback():
    """方案确认后：对原始数据执行 AI 打标兜底，生成标签表 df。"""
    processed, filled, meta = st.session_state.raw_processed
    plan = st.session_state.plan
    need = sorted({r["标签"] for r in _flat_rules(plan)})
    with st.spinner("AI 检查标签可行性并打标…"):
        support = llm.check_tag_support(
            need, data_utils.informative_columns(processed), mode=_llm_mode(),
            model=st.session_state.model_name,
            api_key=_effective_api_key(),
            table_summary=llm.build_table_summary(processed),
            base_url=_llm_base_url(),
            prompt_override=st.session_state.get("prompt_tagsup", ""))
    st.session_state.tag_support = support
    rules = {t: v["规则"] for t, v in support.items()
             if not t.startswith("_") and v.get("可支持")}
    _tags_long, wide, _ut = tagging.tag_users_generic(processed, filled, rules, list(rules.keys()))
    st.session_state.df = wide
    st.session_state.tagging_detail = (support, rules, _tags_long)
    miss = [t for t in need if t not in rules]
    st.session_state.data_note = (
        f"原始数据已由 AI 打标兜底生成 {len(rules)} 个标签"
        + (f"；缺少数据支撑、未生成：{'、'.join(miss)}" if miss else ""))


# ================================================================ 区块 ①
st.markdown('<div class="sec-head"><span class="sec-num">01</span>'
            '<span class="sec-title">活动信息与圈选方案</span></div>', unsafe_allow_html=True)
with st.container(border=True):
    st.text_area("活动目标", value="提升新季数码品类活动的下单转化率", height=68, key="input_goal")
    st.text_area("活动内容简介", value="满减+限时秒杀，主打手机/耳机/平板，价格带500-3000元，晚间黄金档开抢",
                 height=68, key="input_desc")
    st.number_input("预期触达人数（圈选人数预期，超出可选择让 AI 重圈或按原方案执行）",
                    10, 100000, 300, 10, key="target_count")

    c1, c2 = st.columns([3, 2])
    with c1:
        uploaded = st.file_uploader("上传用户数据（已打标数据直接圈选；原始数据将走 AI 打标兜底）",
                                    type=["csv", "xlsx"], key="file_uploader")
    with c2:
        st.caption("已打标数据=数据平台导出（列名=标签名）；原始数据=行为明细。")
        st.download_button("📥 下载模板", gen_data.labeled_template_bytes(),
                           file_name="用户标签数据上传模板.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           width="stretch")
        st.button("⚡ 已打标示例", key="btn_load_labeled", width="stretch",
                  help="载入内置电商侧 1000 人已打标示例（无需上传文件）")
        st.button("🧪 原始数据示例", key="btn_load_raw", width="stretch",
                  help="载入内置 500 条原始行为数据（演示 AI 打标兜底）")
    if uploaded is not None:
        # 上传即自动导入（按文件名+大小判重，避免每次交互重复执行）；无需额外按钮
        _upl_sig = (uploaded.name, getattr(uploaded, "size", 0))
        if st.session_state.get("_upl_sig") != _upl_sig:
            st.session_state["_upl_sig"] = _upl_sig
            with st.spinner("正在导入数据…"):
                _process(data_utils.load_upload(uploaded), source_name=uploaded.name)
    if st.session_state.get("btn_load_labeled") and not st.session_state.get("data_ok"):
        _process(pd.read_csv(LABELED_SAMPLE, encoding="utf-8-sig"),
                 source_name=LABELED_SAMPLE.name)
    if st.session_state.get("btn_load_raw") and not st.session_state.get("data_ok"):
        _process(pd.read_csv(RAW_SAMPLE, encoding="utf-8-sig"),
                 source_name=RAW_SAMPLE.name)
    if st.session_state.get("data_ok"):
        st.success(st.session_state.get("data_note", ""))
        with st.expander("📋 数据预览（前 10 行）"):
            st.dataframe(st.session_state.raw_df.head(10), width="stretch")

    # 常态化内容（目标/简介/人数/数据文件）变化时，自动同步预填默认 Prompt；
    # 同步内容含数据驱动的字段与取值摘要（data_tag_summary）
    _data_src = str(getattr(st.session_state.get("raw_df"), "_src_name", "")) or         str(st.session_state.get("data_note", ""))[:40]
    _plan_fp = (st.session_state.input_goal, st.session_state.input_desc,
                int(st.session_state.target_count), _data_src,
                len(st.session_state.raw_df) if st.session_state.get("data_ok") else 0)
    _data_tags = (tag_system.data_tag_summary(st.session_state.raw_df)
                  if st.session_state.get("data_ok") else "")
    if st.session_state.get("_plan_fp") != _plan_fp:
        st.session_state["prompt_plan"] = llm.preview_plan_prompt(
            goal=_plan_fp[0], desc=_plan_fp[1], target=_plan_fp[2],
            n_users=_plan_fp[4], data_tags=_data_tags)
        st.session_state["_plan_fp"] = _plan_fp
        st.session_state["_plan_user_edited"] = False
    with st.expander("✏️ 自定义 Prompt（已预填系统默认，可直接修改）"):
        st.caption("下方为本次将发送给 AI 的完整 Prompt，随上方输入自动同步；"
                   "手动修改后以你的版本为准，点“重置为默认”可恢复同步。")
        st.text_area("圈选方案 Prompt", key="prompt_plan", height=220)
        if st.button("↺ 重置为默认", key="rst_plan"):
            st.session_state["prompt_plan"] = llm.preview_plan_prompt(
                goal=_plan_fp[0], desc=_plan_fp[1], target=_plan_fp[2],
                n_users=_plan_fp[3], data_tags=_data_tags)
            st.session_state["_plan_user_edited"] = False
            st.rerun()
    if st.button("🤖 AI 生成圈选方案", key="btn_plan", type="primary"):
        with st.spinner("AI 正在生成圈选方案…"):
            n_users = len(st.session_state.raw_df) if st.session_state.get("data_ok") else 0
            # 用户手动改过 Prompt → 用用户的；否则用随输入同步的最新默认
            override = (st.session_state.get("prompt_plan", "")
                        if st.session_state.get("_plan_user_edited") else "")
            _data_tags = (tag_system.data_tag_summary(st.session_state.raw_df)
                          if st.session_state.get("data_ok") else "")
            st.session_state.plan_draft = llm.generate_plan(
                st.session_state.input_goal, st.session_state.input_desc,
                int(st.session_state.target_count), mode=_llm_mode(),
                model=st.session_state.model_name,
                api_key=_effective_api_key(),
                base_url=_llm_base_url(), n_users=n_users,
                prompt_override=override, data_tags=_data_tags,
                df=(st.session_state.get("df") if st.session_state.get("df") is not None
                    else st.session_state.get("raw_df")))
        _reset_plan_edit(st.session_state.plan_draft)
        st.session_state.plan_confirmed = False
        st.session_state.force_plan = False
        _clear_selection()
        st.session_state.plan_history = [st.session_state.plan_draft]

    if "plan_draft" not in st.session_state:
        st.info("按顺序输入：活动目标 → 简介 → 预期触达人数 → 导入用户数据，然后点击“AI 生成圈选方案”。"
                "AI 将从标签库挑标签生成圈选方案，人工确认后计算预估触达人数。")
    else:
        draft = st.session_state.plan_draft
        st.markdown(f'**方案名**：{draft.get("方案名", "")} ｜ **来源**：{draft.get("来源", "")}')
        if draft.get("调整说明"):
            st.info(f"🔁 迭代调整：{draft['调整说明']}")
        if draft.get("风险与假设"):
            with st.expander("⚠️ 风险与假设 / 方案理由"):
                st.markdown("\n".join(f"- {x}" for x in draft["风险与假设"]))
                st.caption(draft.get("方案理由", ""))
        if draft.get("_剔除"):
            st.warning("无效规则已自动剔除：" + "；".join(map(str, draft["_剔除"][:3])))

        if "plan_edit" not in st.session_state:
            _reset_plan_edit(draft)
        _render_groups_editor()
        _render_excl_editor()

        if not st.session_state.get("data_ok"):
            st.caption("💡 尚未导入用户数据：可先确认方案，再在 ① 上方导入数据（或点示例按钮）。")
        if st.button("✔️ 确认方案（计算预估触达人数）", key="btn_confirm_plan", type="primary"):
            pe = st.session_state.plan_edit
            errs, ok_groups, ok_excl = [], [], []
            seen = set()
            for g in pe["条件组"]:
                grp = []
                for r in g:
                    if r.get("标签") in seen:
                        errs.append(f'标签「{r.get("标签")}」重复出现，同一标签仅允许一个条件')
                        continue
                    good, res = tag_system.validate_rule(r)
                    if good:
                        seen.add(res["标签"])
                        grp.append(res)
                    else:
                        errs.append(str(res))
                if grp:
                    ok_groups.append(grp)
            for r in pe["排除规则"]:
                if r.get("标签") in seen:
                    errs.append(f'标签「{r.get("标签")}」重复出现，同一标签仅允许一个条件')
                    continue
                good, res = tag_system.validate_rule(r)
                if good:
                    seen.add(res["标签"])
                    ok_excl.append(res)
                else:
                    errs.append(str(res))
            if not ok_groups:
                st.error("至少需要一个含合法规则的条件组。" + "；".join(errs[:3]))
            else:
                if errs:
                    st.warning("部分规则不合法已忽略：" + "；".join(errs[:3]))
                st.session_state.plan = {**draft, "条件组": ok_groups, "排除规则": ok_excl}
                st.session_state.plan_confirmed = True
                st.session_state.force_plan = False
                _clear_selection()
                if st.session_state.get("data_ok"):
                    st.success("✅ 方案已确认。预估触达人数已在本页下方「02 圈选结果与名单」区块计算完成。")
                else:
                    st.warning("✅ 方案已确认。**你还未导入用户数据**——请在 ① 上方导入数据（或点示例按钮），"
                               "导入后「02 圈选结果与名单」区块才会计算预估触达人数。")

# ================================================================ 区块 ②
st.markdown('<div class="sec-head"><span class="sec-num">02</span>'
            '<span class="sec-title">圈选结果与名单</span></div>', unsafe_allow_html=True)
with st.container(border=True):
    if not (st.session_state.get("plan_confirmed") and st.session_state.get("data_ok")):
        st.info("请先在 ① 完成方案确认与数据导入。此区块展示圈选执行结果：预估触达、各规则命中与名单。")
    else:
        if "df" not in st.session_state:
            if st.session_state.get("labeled_ok"):
                st.session_state.df = st.session_state.raw_df
            else:
                _tag_fp = (plan.get("方案名", ""), len(st.session_state.raw_df))
                _tag_default = llm.preview_tag_support_prompt(
                    sorted({r["标签"] for r in _flat_rules(plan)}),
                    data_utils.informative_columns(st.session_state.raw_processed[0]),
                    llm.build_table_summary(st.session_state.raw_processed[0]))
                if (st.session_state.get("_tag_fp") != _tag_fp
                        or st.session_state.get("_tag_default") != _tag_default):
                    st.session_state["prompt_tagsup"] = _tag_default
                    st.session_state["_tag_fp"] = _tag_fp
                    st.session_state["_tag_default"] = _tag_default
                with st.expander("✏️ 自定义标签检查 Prompt（已预填系统默认，可直接修改）"):
                    st.text_area("标签检查 Prompt", key="prompt_tagsup", height=200)
                    if st.button("↺ 重置为默认", key="rst_tagsup"):
                        st.session_state["prompt_tagsup"] = _tag_default
                        st.rerun()
                if st.button("🤖 AI 标签可行性检查（开始打标）", key="btn_tagsup", type="primary"):
                    _run_tagging_fallback()
                    st.success(st.session_state.get("data_note", ""))
                if "df" not in st.session_state:
                    st.info("导入的是未打标数据，点上方按钮开始 AI 标签可行性检查。")
        if not st.session_state.get("labeled_ok", False) and "tagging_detail" in st.session_state:
            support, rules, _tl = st.session_state.tagging_detail
            with st.expander("📐 AI 打标规则（兜底路径）"):
                st.caption(f'检查来源：{support.get("_来源", "")}')
                st.dataframe(tagging.rules_to_table(rules), width="stretch")

        plan = st.session_state.plan
        df = st.session_state.df
        sel = selector.select_users(df, plan["条件组"], plan["排除规则"])
        # 人工补圈的用户不随重算丢失：每次重算后合并回人群包（响应倾向按 0.5 计）
        manual = st.session_state.get("manual_added_ids") or set()
        if manual:
            cur_ids = set(sel["selected"]["用户ID"])
            add_df = df[df["用户ID"].isin(manual) & ~df["用户ID"].isin(cur_ids)].copy()
            if len(add_df):
                add_df["命中规则数"] = 0
                add_df["响应倾向"] = 0.5
                sel["selected"] = pd.concat([sel["selected"], add_df], ignore_index=True)
                sel["入选人数"] = len(sel["selected"])
        st.session_state.selection = sel
        target = int(st.session_state.target_count)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("数据总人数", sel["总数"])
        m2.metric("预估触达人数", sel["入选人数"])
        m3.metric("占全体", f'{sel["入选人数"] / max(sel["总数"], 1):.0%}')
        m4.metric("预期触达", target)

        if sel["缺失标签列"]:
            st.error(f"方案使用了数据中不存在的标签列：{'、'.join(sel['缺失标签列'])}。"
                     f"请返回 ① 修改方案，或上传包含这些标签的数据。")
            if st.button("⬆️ 返回 ① 修改方案", key="btn_back_plan"):
                st.session_state.plan_confirmed = False
                _clear_selection()
                st.rerun()
        elif sel["入选人数"] > target and not st.session_state.get("force_plan"):
            over = sel["入选人数"] - target
            st.error(f"⛔ 预估触达 **{sel['入选人数']}** 人，超出预期 {target} 人"
                     f"（超出 {over} 人，{over / max(target, 1):.0%}）。请选择：")
            cc1, cc2 = st.columns(2)
            _rev_fp = (plan.get("方案名", ""), sel["入选人数"], target)
            _rev_default = llm.preview_revise_prompt(
                plan, target, sel["入选人数"], sel["规则命中"], n_users=len(df))
            if (st.session_state.get("_rev_fp") != _rev_fp
                    or st.session_state.get("_rev_default") != _rev_default):
                st.session_state["prompt_revise"] = _rev_default
                st.session_state["_rev_fp"] = _rev_fp
                st.session_state["_rev_default"] = _rev_default
            with st.expander("✏️ 自定义迭代 Prompt（已预填系统默认，可直接修改）"):
                st.text_area("迭代 Prompt", key="prompt_revise", height=200)
                if st.button("↺ 重置为默认", key="rst_revise"):
                    st.session_state["prompt_revise"] = _rev_default
                    st.rerun()
            if cc1.button("🔁 让 AI 重新圈选（推荐）", key="btn_revise", type="primary"):
                la = st.session_state.get("leak_analysis") or {}
                leak_note = ("；".join(la.get("下一轮修正建议", [])[:3])
                             if la.get("下一轮修正建议") else "")
                with st.spinner("AI 正在根据执行反馈调整圈选方案…"):
                    new_plan = llm.revise_plan(
                        st.session_state.plan, target, sel["入选人数"], sel["规则命中"],
                        mode=_llm_mode(), model=st.session_state.model_name,
                        api_key=_effective_api_key(),
                        base_url=_llm_base_url(), n_users=len(df), leak_note=leak_note,
                        prompt_override=st.session_state.get("prompt_revise", ""),
                        df=df)
                st.session_state.plan_draft = new_plan
                _reset_plan_edit(new_plan)
                st.session_state.plan_confirmed = False
                st.session_state.force_plan = False
                _clear_selection()
                st.session_state.plan_history = st.session_state.get("plan_history", []) + [new_plan]
                st.rerun()
            if cc2.button("▶️ 按原方案继续执行", key="btn_force"):
                st.session_state.force_plan = True
                st.rerun()
            with st.expander("各规则命中人数（反馈给 AI 的依据）"):
                st.dataframe(pd.DataFrame([{"规则/组": k, "命中人数": v}
                                           for k, v in sel["规则命中"].items()]),
                             width="stretch", hide_index=True)
        else:
            note = (f"✅ 预估触达 {sel['入选人数']} 人 ≤ 预期 {target} 人，圈选通过。"
                    if sel["入选人数"] <= target else
                    f"⚠️ 已按原方案执行（超出预期，用户已确认放行）。")
            st.success(note)
            with st.expander("各规则/条件组命中人数"):
                st.dataframe(pd.DataFrame([{"规则/组": k, "命中人数": v}
                                           for k, v in sel["规则命中"].items()]),
                             width="stretch", hide_index=True)
            st.markdown("**圈选名单预览**（含命中规则数与响应倾向）")
            st.dataframe(sel["selected"].head(15), width="stretch")
            st.download_button("⬇️ 导出圈选名单 (Excel)",
                               _excel_bytes({"圈选名单": sel["selected"],
                                             "规则命中": pd.DataFrame(
                                                 [{"规则/组": k, "命中人数": v}
                                                  for k, v in sel["规则命中"].items()])}),
                               file_name="圈选名单.xlsx", key="dl_sel", width="stretch")

# ================================================================ 区块 ③
st.markdown('<div class="sec-head"><span class="sec-num">03</span>'
            '<span class="sec-title">推流执行</span></div>', unsafe_allow_html=True)
with st.container(border=True):
    if "selection" not in st.session_state or st.session_state.selection["入选人数"] == 0:
        st.info("请先完成 ①②。生产环境中本环节对接真实投放平台，人群包上线后"
                "实时回收触达/点击/转化；课堂演示采用概率模拟（响应倾向=命中规则比例），"
                "并同步构造同规模随机对照组用于效果对比。")
    else:
        sel = st.session_state.selection
        seed_now = _current_seed()
        st.caption(f"圈选 {sel['入选人数']} 人 ｜ 批次数 {st.session_state.n_batches} ｜ "
                   f"随机模式：{'开启' if seed_now is None else f'固定种子 {seed_now}'}")

        if st.button("🚀 开始推流", key="btn_push", type="primary"):
            seed_used = seed_now
            if seed_used is None:
                seed_used = int(np.random.default_rng().integers(0, 9999))
            prog = st.progress(0.0, text="推流进行中 …")
            f_box = st.empty()
            acc = []
            for i, bdf in enumerate(simulation.iter_batches(
                    sel["selected"], st.session_state.n_batches, seed_used), 1):
                acc.append(bdf)
                prog.progress(i / st.session_state.n_batches,
                              text=f"推流进行中：批次 {i}/{st.session_state.n_batches}"
                                   f"（漏斗随批次实时更新）")
                tmp = pd.concat(acc)
                f_box.plotly_chart(_funnel_fig(analysis.summarize(tmp), "推流漏斗（实时更新）"),
                                   theme=None, width="stretch")
                time.sleep(0.3)
            prog.empty()
            f_box.empty()
            st.session_state.events_df = pd.concat(acc, ignore_index=True)
            ctrl = simulation.build_control_group(
                st.session_state.df, set(sel["selected"]["用户ID"]),
                sel["入选人数"], seed=(None if seed_used is None else seed_used + 1))
            st.session_state.ctrl_events = (simulation.run_all(ctrl, 4, seed_used)
                                            if len(ctrl) else None)
            st.session_state.pushed = True
            st.session_state.push_cfg = (int(st.session_state.n_batches), seed_used,
                                         sel["入选人数"])
            st.success(f"模拟推流完成：圈选组 {sel['入选人数']} 人（种子 {seed_used}）；"
                       f"对照组 {len(ctrl)} 人已同步模拟。请在 ④ 查看对比。")

        if st.session_state.get("events_df") is not None:
            if st.session_state.get("push_cfg", (None,) * 3)[:2] != (int(st.session_state.n_batches), _current_seed()) \
                    and _current_seed() is not None:
                st.warning("推流配置已变化，请重新点击“开始推流”。")
            s = analysis.summarize(st.session_state.events_df)
            k = st.columns(4)
            k[0].metric("转化人数", f'{s["转化人数"]:,}')
            k[1].metric("点击率（点击/到达）", f'{s["点击率"]:.1%}')
            k[2].metric("点击→转化率", f'{s["点击→转化率"]:.1%}')
            k[3].metric("整体转化率（转化/推送）", f'{s["整体转化率"]:.1%}')
            st.plotly_chart(_funnel_fig(s, "推流漏斗（圈选组）", height=520), theme=None, width="stretch")

        # ---- 个案反查与补圈（客服/舆情回流） ----
        st.markdown("##### 🔍 个案反查与补圈（客服 / 舆情回流）")
        st.caption("场景：用户反馈“未收到活动通知，但通过身边人得知并想参与”。输入其 UID 反查"
                   "是未圈选（我方漏圈）还是已圈选未触达（投放平台问题）；漏圈者可人工补入人群包，"
                   "并由 AI 归因漏圈原因、汇入下一轮迭代闭环。")
        uid_input = st.text_area("用户 UID（一行一个，可批量）", height=110, key="lookup_uids",
                                 placeholder="U0001\nU0042\nU0777")
        sel = st.session_state.selection
        in_pkg = set(sel["selected"]["用户ID"])
        df_all = st.session_state.df
        lc1, lc2 = st.columns(2)
        if lc1.button("🔍 反查这些 UID", key="btn_lookup"):
            uids = [u.strip() for u in uid_input.replace("，", chr(10)).split(chr(10)) if u.strip()]
            rows, leaks = [], []
            all_ids = set(df_all["用户ID"])
            for uid in uids:
                if uid in in_pkg:
                    ev = st.session_state.events_df
                    rec = ev[ev["用户ID"] == uid] if ev is not None else None
                    recv = bool(len(rec)) and bool(rec.iloc[0]["已到达"])
                    rows.append({"UID": uid, "反查结果": "✅ 已在人群包",
                                 "责任判定": "已触达" if recv else
                                 "⚠️ 已圈选但未触达 → 排查投放平台到达日志"})
                elif uid not in all_ids:
                    rows.append({"UID": uid, "反查结果": "❌ UID 不在数据表中",
                                 "责任判定": "核对 UID 或数据范围"})
                else:
                    prow = df_all[df_all["用户ID"] == uid].iloc[0]
                    plan = st.session_state.plan
                    misses = []
                    for g in plan["条件组"]:
                        for r in g:
                            if not selector.apply_rule(df_all[df_all["用户ID"] == uid], r).iloc[0]:
                                misses.append(tag_system.rule_text(r))
                    rows.append({"UID": uid, "反查结果": "❌ 未圈选（我方漏圈）",
                                 "责任判定": "被条件排除：" + ("、".join(misses[:3]) if misses else "（组合逻辑）")})
                    tags = {c: prow[c] for c in df_all.columns
                            if c not in ("用户ID", "命中规则数", "响应倾向")}
                    leaks.append({"用户ID": uid, "标签": dict(list(tags.items())[:10]),
                                  "未命中条件": misses})
            st.session_state["lookup_rows"] = rows
            # 个案档案累积合并（按 UID 去重）：新反查不覆盖旧档案，
            # 已人工补圈过的记录更新状态而非删除，供报告呈现完整个案史
            archive = {r["用户ID"]: dict(r)
                       for r in (st.session_state.get("leak_rows") or [])}
            for r in leaks:
                r["状态"] = "漏圈待处理"
                archive[r["用户ID"]] = r
            st.session_state["leak_rows"] = list(archive.values())
            n_leak = len(leaks)
            n_in = sum(1 for r in rows if "已在人群包" in r["反查结果"])
            n_bad = sum(1 for r in rows if "不在数据表" in r["反查结果"])
            total_arch = len(archive)
            if not uids:
                st.warning("未输入有效 UID，请在上方文本框输入（一行一个）。")
            elif n_leak:
                st.success(f"反查完成：本轮 {n_leak} 人漏圈、{n_in} 人在包内"
                           + (f"、{n_bad} 个 UID 无效" if n_bad else "")
                           + f"；个案档案累计 {total_arch} 条（含已补圈）。"
                           "可下方直接补圈；到 ④ 点“重新生成 AI 分析报告”即可获得含个案归因的报告。")
            elif total_arch:
                st.info(f"反查完成：本轮输入的 {n_in} 人已在人群包内"
                        + (f"，{n_bad} 个 UID 无效" if n_bad else "")
                        + f"；历史个案档案 {total_arch} 条仍保留，重新生成报告仍会包含。")
            else:
                st.info(f"反查完成：全部 {n_in} 人已在人群包内"
                        + (f"，{n_bad} 个 UID 无效" if n_bad else "")
                        + "，无漏圈个案，报告无需更新。")
        if "lookup_rows" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["lookup_rows"]), width="stretch", hide_index=True)
            leaks = [r for r in (st.session_state.get("leak_rows") or [])
                     if r.get("状态") != "已人工补圈"]
            if st.session_state.get("leak_rows"):
                n_all = len(st.session_state["leak_rows"])
                n_done = n_all - len(leaks)
                st.info(f"个案档案共 {n_all} 条（待处理 {len(leaks)}、已补圈 {n_done}）。"
                        "可在下方直接补圈，或先让 AI 归因。")
            if leaks:
                if st.button(f"➕ 一键补入 {len(leaks)} 名待处理漏圈用户", key="btn_add_uids"):
                    _do_add_uids({r["用户ID"] for r in leaks})
                _leak_default = llm.preview_leak_prompt(leaks, st.session_state.plan)
                _leak_fp = tuple(sorted(r["用户ID"] for r in leaks))
                if (st.session_state.get("_leak_fp") != _leak_fp
                        or st.session_state.get("_leak_default") != _leak_default):
                    st.session_state["prompt_leak"] = _leak_default
                    st.session_state["_leak_fp"] = _leak_fp
                    st.session_state["_leak_default"] = _leak_default
                with st.expander("✏️ 自定义归因 Prompt（已预填系统默认，可直接修改）"):
                    st.text_area("归因 Prompt", key="prompt_leak", height=200)
                    if st.button("↺ 重置为默认", key="rst_leak"):
                        st.session_state["prompt_leak"] = _leak_default
                        st.rerun()
                if st.button("🤖 AI 漏圈归因（汇入迭代闭环）", key="btn_leak_ai"):
                    with st.spinner("AI 正在归因漏圈原因…"):
                        st.session_state["leak_analysis"] = llm.analyze_leak(
                            leaks, st.session_state.plan, mode=_llm_mode(),
                            model=st.session_state.model_name,
                            api_key=_effective_api_key(),
                            base_url=_llm_base_url(),
                            prompt_override=st.session_state.get("prompt_leak", ""))

        # ---- 独立补圈入口：随时输入 UID 立即圈入（不依赖反查） ----
        st.text_area("补圈用户 UID（一行一个，立即生效）", height=100, key="add_uids",
                     placeholder="U0007\nU0231")
        if st.button("➕ 立即补入当前人群包", key="btn_add_manual"):
            raw = st.session_state.get("add_uids", "")
            uids = {u.strip() for u in raw.replace("，", chr(10)).split(chr(10)) if u.strip()}
            if not uids:
                st.warning("请先输入要补圈的用户 UID。")
            else:
                _do_add_uids(uids)
        if (st.session_state.get("leak_analysis") or {}).get("归因"):
            la = st.session_state.leak_analysis
            st.markdown(f"**AI 漏圈归因**（来源：{la.get('来源', '')}，漏圈 {la.get('漏圈人数', '?')} 人）")
            st.dataframe(pd.DataFrame(la["归因"]), width="stretch", hide_index=True)
            for sug in la.get("下一轮修正建议", []):
                st.markdown(f"- {sug}")
            st.caption("归因结论已汇入 ④ 效果迭代建议，并在下一轮 AI 重圈时作为个案回流参考。")

# ================================================================ 区块 ④
st.markdown('<div class="sec-head"><span class="sec-num">04</span>'
            '<span class="sec-title">效果回收与方案迭代</span></div>', unsafe_allow_html=True)
with st.container(border=True):
    if st.session_state.get("events_df") is None:
        st.info("请先完成 ③ 模拟推流。核心指标：圈选组 vs 随机对照组的转化对比、分规则贡献。")
    else:
        events = st.session_state.events_df
        ctrl_events = st.session_state.ctrl_events
        sel = st.session_state.selection
        plan = st.session_state.plan
        df = st.session_state.df

        summary = analysis.summarize(events)
        cmp_ = analysis.group_compare(events, ctrl_events)
        rule_perf = analysis.rule_performance(_flat_rules(plan), sel["规则掩码"], df, events)
        hitcount = analysis.hitcount_performance(sel["selected"], events)
        suggestions = analysis.build_suggestions(summary, rule_perf, cmp_, plan)
        la = st.session_state.get("leak_analysis") or {}
        if la.get("归因"):
            suggestions.insert(0, "个案回流（客服/舆情）：" + "；".join(
                f'{r.get("原因类型")}（{r.get("涉及条件")}，{r.get("占比", "")}）'
                for r in la["归因"][:2]) + "。详见 ③ 漏圈归因。")

        st.markdown("**圈选组 vs 随机对照组**（圈选有效性的直接证据）")
        v1, v2, v3 = st.columns(3)
        v1.metric("圈选组转化率", f'{cmp_["圈选组转化率"]:.1%}')
        v2.metric("对照组转化率", f'{cmp_["对照组转化率"]:.1%}')
        v3.metric("提升倍数", "∞" if cmp_["提升倍数"] == float("inf")
                  else f'{cmp_["提升倍数"]:.2f}倍')

        left, right = st.columns([3, 2])
        with left:
            if not rule_perf.empty:
                st.plotly_chart(_rule_perf_fig(rule_perf, summary["整体转化率"]),
                                theme=None, width="stretch")
        with right:
            if not hitcount.empty:
                st.plotly_chart(_hitcount_fig(hitcount, summary["整体转化率"]),
                                theme=None, width="stretch")

        st.markdown("**AI 分析报告**")
        # 个案反查数据打通：有反查结果但尚未归因 → 自动归因；组装摘要注入报告 prompt
        leak_rows = st.session_state.get("leak_rows") or []
        pending = [r for r in leak_rows if r.get("状态") != "已人工补圈"]
        if pending and not (st.session_state.get("leak_analysis") or {}).get("归因"):
            st.info(f"检测到 {len(pending)} 名待处理漏圈个案，可在 ③ 使用 AI 归因，"
                    f"或直接重新生成报告。")
        la = st.session_state.get("leak_analysis") or {}
        leak_text = ""
        if leak_rows:
            _lines = [f'- {r["用户ID"]}（{r.get("状态", "漏圈待处理")}）：被排除于 '
                      + "、".join(r["未命中条件"][:2])
                      for r in leak_rows[:10]]
            if la.get("归因"):
                _lines.append("- 归因要点：" + "；".join(
                    f'{x.get("原因类型")}（{x.get("涉及条件")}，{x.get("占比", "")}）'
                    for x in la["归因"][:3]))
            if la.get("下一轮修正建议"):
                _lines.append("- 修正建议：" + "；".join(la["下一轮修正建议"][:3]))
            leak_text = chr(10).join(_lines)
        # 报告缓存 + 用户自选重新生成：数据指纹变化只提示，不自动重生成
        manual_ids = st.session_state.get("manual_added_ids") or set()
        rkey = (len(events), tuple(sorted(r["用户ID"] for r in leak_rows)),
                tuple(sorted(manual_ids)), plan.get("方案名", ""))
        cached = st.session_state.get("report_cache")
        cache_key = st.session_state.get("report_key")

        def _gen_report():
            with st.spinner("AI 正在生成效果分析报告…" if _llm_mode() != llm.MODE_MOCK else None):
                st.session_state["report_cache"] = llm.generate_report_text(
                    summary, cmp_, rule_perf, hitcount, suggestions, plan,
                    mode=_llm_mode(), model=st.session_state.model_name,
                    api_key=_effective_api_key(),
                    base_url=_llm_base_url(), leak_text=leak_text,
                    prompt_override=st.session_state.get("prompt_report", ""))
            st.session_state["report_key"] = rkey

        if cached is None:
            _gen_report()  # 首次推流后生成基线报告
        elif cache_key != rkey:
            st.info("检测到新数据（个案反查 / 补圈 / 重新推流），AI 分析报告待更新。")
        _rep_default = llm.preview_report_prompt(
            summary, cmp_, rule_perf, hitcount, suggestions, plan, leak_text)
        if st.session_state.get("_rep_default") != _rep_default:
            st.session_state["prompt_report"] = _rep_default
            st.session_state["_rep_default"] = _rep_default
        with st.expander("✏️ 自定义报告 Prompt（已预填系统默认，可直接修改）"):
            st.text_area("报告 Prompt", key="prompt_report", height=200)
            if st.button("↺ 重置为默认", key="rst_report"):
                st.session_state["prompt_report"] = _rep_default
                st.rerun()
        if st.button("🔄 重新生成 AI 分析报告", key="btn_regen_report",
                     help="按当前全部数据（含最新反查与补圈）重新生成报告"):
            _gen_report()
        report_text, report_src = st.session_state["report_cache"]
        st.caption(f"报告来源：{report_src}"
                   + (" ｜ 含个案反查归因" if leak_text else ""))
        st.markdown(report_text)
        with st.expander("📄 分规则贡献 / 圈选名单 / 事件明细"):
            st.dataframe(rule_perf, width="stretch")
            st.dataframe(sel["selected"].head(30), width="stretch")
            st.dataframe(events.head(30), width="stretch")

        report = analysis.export_report_excel(summary, cmp_, rule_perf, hitcount,
                                              suggestions, plan, sel["selected"],
                                              events, ctrl_events)
        st.download_button("📥 导出完整分析报告 (Excel)",
                           report, file_name="推流效果分析报告.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           key="dl_report", width="stretch")

st.caption("活动推流 AI Agent v2.3 ｜ 通用人群圈选 · 仅本机可访问 · 演示为模拟，生产接真实投放")
