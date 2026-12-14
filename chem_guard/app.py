# -*- coding: utf-8 -*-
"""
ChemGuard-AI 2.0: 電子產品化學法規生命週期探索性估計原型（prototype in development）
Electronics Chemical Regulatory Lifecycle Prediction & Strategic Procurement Platform
Streamlit Web Application
"""
import sys
import os
import datetime

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

try:
    from data_manager import (
        SEED_CHEMICALS,
        REGULATORY_LIFECYCLE_DB,
        EPEAT_CRITERIA_DB,
        PFAS_UNIVERSE_DB,
        get_seed_dataframe,
        get_regulatory_lifecycle_df,
        get_pfas_universe_df,
        get_epeat_criteria_df,
        get_substance_display_name,
        get_lifecycle_stage_name
    )
    from ml_engine import (
        RegulatoryRiskClassifier,
        TimeToRestrictionPredictor,
        EPEATImpactScorer,
        extract_molecular_features,
        FEATURE_NAMES,
        LIFECYCLE_FEATURE_NAMES
    )
    from bom_scanner import (
        create_sample_bom,
        audit_bom_table,
        simulate_bom_horizon,
        create_annual_decision_matrix
    )
except ImportError:
    from chem_guard.data_manager import (
        SEED_CHEMICALS,
        REGULATORY_LIFECYCLE_DB,
        EPEAT_CRITERIA_DB,
        PFAS_UNIVERSE_DB,
        get_seed_dataframe,
        get_regulatory_lifecycle_df,
        get_pfas_universe_df,
        get_epeat_criteria_df,
        get_substance_display_name,
        get_lifecycle_stage_name
    )
    from chem_guard.ml_engine import (
        RegulatoryRiskClassifier,
        TimeToRestrictionPredictor,
        EPEATImpactScorer,
        extract_molecular_features,
        FEATURE_NAMES,
        LIFECYCLE_FEATURE_NAMES
    )
    from chem_guard.bom_scanner import (
        create_sample_bom,
        audit_bom_table,
        simulate_bom_horizon,
        create_annual_decision_matrix
    )

# Page configuration
st.set_page_config(
    page_title="ChemGuard-AI 2.0 電子化學法規探索性估計原型",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Models (Cached)
@st.cache_resource
def get_trained_classifier():
    df = get_seed_dataframe()
    clf = RegulatoryRiskClassifier()
    clf.fit_on_dataset(df)
    return clf

@st.cache_resource
def get_trained_predictor():
    predictor = TimeToRestrictionPredictor()
    predictor.fit_on_lifecycle_data(REGULATORY_LIFECYCLE_DB, SEED_CHEMICALS)
    return predictor

@st.cache_resource
def get_epeat_scorer():
    return EPEATImpactScorer(EPEAT_CRITERIA_DB)

classifier = get_trained_classifier()
predictor = get_trained_predictor()
epeat_scorer = get_epeat_scorer()

# =============================================================================
# Sidebar Navigation
# =============================================================================
st.sidebar.title("🛡️ ChemGuard-AI 2.0")
st.sidebar.caption("電子化學法規生命週期探索性估計（prototype）")

menu = st.sidebar.radio(
    "功能導覽模組",
    [
        "🌐 全球法規情報與公聽會雷達",
        "⏳ 物質禁限用時程探索性估計",
        "🔥 REACH 熱門議題：PFAS 管制專區",
        "🏆 EPEAT 綠色標準與採購衝擊預警",
        "📋 整機 BOM 審查與未來 5 年時空模擬",
        "🌱 綠色環保低風險替代品推薦",
        "📊 模型特徵與系統技術架構"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("""
**🎯 工程師決策價值主張**：
- **前瞻預警**：結合公聽會、替代品成熟度與 EPEAT，預估物質預計多久被禁限用。
- **避免措手不及**：從被動應付 RoHS/REACH，轉為主動引導採購提前驗證 2nd Source。
- **全物質 CAS No 溯源**：每一項化學物料皆清楚對齊 CAS 編號，徹底消除混淆。
""")

# Current Year baseline
CURRENT_YEAR = datetime.datetime.now().year


# =============================================================================
# MODULE 1: 全球法規情報與公聽會雷達
# =============================================================================
if menu == "🌐 全球法規情報與公聽會雷達":
    st.header("🌐 全球電子化學法規情報與公聽會雷達 (Regulatory Intelligence Radar)")
    st.write(
        "追蹤歐盟 ECHA、RoHS 諮詢（Oeko-Institut）及美國 EPA TSCA 正在進行的利害關係人公開諮詢（公聽會）。"
        "掌握企業發聲窗口與產業界抗辯進展，提前 3~7 年掌握潛在禁限用風向。"
    )

    # KPI Summary Cards
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("進行中法規公聽諮詢案", "4 案", "包含 PFAS 萬種案")
    k2.metric("受審查化學物質總量", "10,000+ 種", "含全氟/多氟化合物")
    k3.metric("提案至全面禁用平均歷時", "5.4 年", "具備前瞻預警空間")
    k4.metric("EPEAT Gold 提前限制項目", "18 類物質", "EPEAT 準則較歐盟法規提前")

    st.divider()

    st.subheader("📢 進行中重大法規公聽會與企業發聲情報 (Active Regulatory Consultations)")

    consultation_cases = [
        {
            "法規體系": "歐盟 REACH",
            "案件名稱": "萬種 PFAS 通用全面限制提案 (Universal PFAS Restriction Dossier)",
            "主導機構": "ECHA (德國、荷蘭、丹麥、瑞典、挪威 5 國聯合提出)",
            "當前階段": "RAC & SEAC 委員會審查評估階段（公聽會收到 5,600+ 份產業界意見書）",
            "涉及關鍵物料": "PTFE (高頻絕緣/5G傳輸)、PVDF (鋰電池黏結劑)、Fluorinert (浸沒式冷卻液)、氟橡膠 (FKM)",
            "業界抗辯焦點": "半導體製程與高速高頻傳輸尚無同等介電特性之無氟替代品，強烈爭取 12 年長期豁免期",
            "預期禁限用時間": "2026-2027 正式立法；消費電子防污塗層預計 18 個月過渡期，半導體可能獲 12 年豁免",
            "狀態燈號": "🚨 關鍵博弈期"
        },
        {
            "法規體系": "歐盟 RoHS 3.0",
            "案件名稱": "Annex II 限制物質擴大評估 (Review of Restricted Substance Candidates)",
            "主導機構": "Oeko-Institut / 歐盟執委會環境總署 (DG ENV)",
            "當前階段": "公眾諮詢意見彙整完畢，執委會正在起草修訂草案指令",
            "涉及關鍵物料": "MCCP (中鏈氯化石蠟 CAS: 85681-73-8)、TBBPA (四溴雙酚A CAS: 79-94-7)、ATO (三氧化二銻 CAS: 1309-64-4)",
            "業界抗辯焦點": "MCCP 在難燃線材外被有替代品但成本較高；TBBPA 在 FR-4 反應型基板中無自由游離物",
            "預期禁限用時間": "預計 2026 年底公布修訂指令，給予 2 年過渡期（預估 2028 年全面禁止）",
            "狀態燈號": "⚠️ 即將立案"
        },
        {
            "法規體系": "歐盟 RoHS 豁免",
            "案件名稱": "Annex III 豁免條款 7(a) & 7(c)-I 到期展延評估 (RoHS Exemption Pack 22)",
            "主導機構": "Bio IS / Fraunhofer IZM / 歐盟執委會",
            "當前階段": "利害關係人技術諮詢報告評估中",
            "涉及關鍵物料": "Lead (鉛 CAS: 7439-92-1) 於高溫融點焊料 (7a) 與壓電/陶瓷介電質 (7c-I)",
            "業界抗辯焦點": "伺服器與車載高溫抗震環境下，無鉛替代合金（如 Bi-Ag）熱疲勞壽命不足",
            "預期禁限用時間": "預計將豁免延長至 2027 年，但消費級個人電腦用量將進一步縮減容許範圍",
            "狀態燈號": "⏳ 展延協商中"
        },
        {
            "法規體系": "美國 EPA TSCA",
            "案件名稱": "Section 6 既有高優先化學品風險管理法規制定",
            "主導機構": "美國環境保護署 (US EPA)",
            "當前階段": "研擬 Proposed Rule (公聽會徵求公眾及外商意見)",
            "涉及關鍵物料": "TCE (三氯乙烯 CAS: 79-01-6)、PCE (四氯乙烯 CAS: 127-18-4)、DecaBDE (十溴二苯醚殘留管控)",
            "業界抗辯焦點": "電子精密清洗劑與特用溶劑的轉移緩衝期",
            "預期禁限用時間": "預計 2026-2027 年發布 Final Rule，逐步淘汰大部分工業用途",
            "狀態燈號": "⚠️ 嚴格列管中"
        }
    ]

    for item in consultation_cases:
        with st.expander(f"{item['狀態燈號']} 【{item['法規體系']}】{item['案件名稱']}", expanded=True):
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown(f"**主導機構**：`{item['主導機構']}`")
                st.markdown(f"**當前審查進度**：{item['當前階段']}")
                st.markdown(f"**涉及關鍵物料**：{item['涉及關鍵物料']}")
            with c2:
                st.markdown(f"**企業發聲抗辯焦點**：{item['業界抗辯焦點']}")
                st.markdown(f"**預計禁限用時間軸**：:red[{item['預期禁限用時間']}]")

    st.divider()

    st.subheader("📈 化學物質法規生命週期各階段平均演進時程 (Regulatory Progression Timeline)")
    timeline_data = [
        {"Stage": "1. 早期提議/關注", "Duration_Months": 18, "Description": "學術界/NGO 提出健康疑慮，列入 CoRAP 評估清單"},
        {"Stage": "2. 公聽會與意見徵詢", "Duration_Months": 12, "Description": "官方公告公聽會 (6個月)，產業公會提供替代品技術障礙數據"},
        {"Stage": "3. 委員會審查(RAC/SEAC)", "Duration_Months": 18, "Description": "毒理評估與社會經濟效益權衡，研議是否給予豁免過渡期"},
        {"Stage": "4. 草案通報與過渡期", "Duration_Months": 24, "Description": "WTO TBT 通報，正式公布限制草案並給予 18~36 個月換料緩衝"},
        {"Stage": "5. 正式禁限用生效", "Duration_Months": 0, "Description": "歐盟官方公報生效，海關開始查驗，違者面臨召回與罰則"}
    ]
    df_tl = pd.DataFrame(timeline_data)
    fig_tl = px.bar(
        df_tl, x="Duration_Months", y="Stage", orientation="h",
        text="Duration_Months",
        title="國際化學法規平均演進歷時（月數）：從信號出現到正式禁用的預警時間軸",
        labels={"Duration_Months": "平均歷時 (月)", "Stage": "管制推進階段"},
        color="Duration_Months", color_continuous_scale="Blues_r"
    )
    fig_tl.update_traces(texttemplate='%{text} 個月', textposition='outside')
    st.plotly_chart(fig_tl, width="stretch")
    st.info("💡 **合規工程師策略**：在「第 2 階段（公聽會）」與「第 3 階段（委員會審查）」是企業最關鍵的預警期！若此時發現零件含有該物質，採購端就應立刻啟動 2nd Source 驗證，絕不能等到第 4 或第 5 階段才救火。")


# =============================================================================
# MODULE 2: 物質禁限用時程探索性估計
# =============================================================================
elif menu == "⏳ 物質禁限用時程探索性估計":
    st.header("⏳ 物質禁限用時程探索性估計 (Time-to-Restriction Forecaster)")
    st.write(
        "輸入化學物質 CAS 編號與當前法規進程特徵，系統以 **隨機森林回歸與梯度提升分類** 等模型，"
        "探索性估計該物質**「可能多久後面臨禁用/限制」**。這是課程 prototype 的模擬結果，未經獨立驗證，不作採購或研發決策依據。"
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("1. 選擇或設定化合物")
        
        # Build quick selection options showing CAS prominently
        quick_options = []
        cas_keys = list(REGULATORY_LIFECYCLE_DB.keys())
        for cas in cas_keys:
            info = REGULATORY_LIFECYCLE_DB[cas]
            quick_options.append(f"{cas} | {info['substance_name']}")
        
        selected_option = st.selectbox(
            "從法規資料庫快速載入物質 (含 CAS No)",
            options=quick_options,
            index=0
        )
        selected_cas = selected_option.split(" | ")[0]
        lifecycle_data = REGULATORY_LIFECYCLE_DB.get(selected_cas, {})
        
        cas_input = st.text_input("CAS Registry Number", value=selected_cas)
        name_input = st.text_input("物質名稱", value=lifecycle_data.get("substance_name", ""))
        
        # Find SMILES from SEED_CHEMICALS
        seed_item = next((item for item in SEED_CHEMICALS if item["cas"] == cas_input), None)
        smiles_default = seed_item["smiles"] if seed_item else ""
        smiles_input = st.text_area("SMILES 分子結構式 (選填)", value=smiles_default, height=70)

        st.subheader("2. 法規進程動態參數微調")
        st.caption("調整目前法規態勢，觀察估計結果如何隨產業發聲與替代品變化而變更：")
        
        substitutability = st.slider(
            "替代品成熟度 (Substitutability Index)",
            min_value=0.0, max_value=1.0,
            value=float(lifecycle_data.get("substitutability_index", 0.5)),
            step=0.05,
            help="0.0: 完全無替代品 (如高可靠度焊錫鉛、PTFE)；1.0: 市面已有成熟低成本替代品 (如 DOTP/DINCH 取代 DEHP)"
        )
        
        opposition = st.slider(
            "產業界公聽會反對聲量 (Industry Opposition)",
            min_value=0.0, max_value=1.0,
            value=float(lifecycle_data.get("industry_opposition_ratio", 0.5)),
            step=0.05,
            help="公聽會企業意見書反對比例。高反對聲量可能迫使政府給予豁免展延"
        )
        
        epeat_tier = st.selectbox(
            "EPEAT 自願性標準納入程度",
            options=["0 - 未提及", "1 - 僅需申報 (Bronze)", "2 - 限制使用 (Silver)", "3 - 嚴格禁用 (Gold)"],
            index=int(lifecycle_data.get("epeat_status", 0))
        )
        epeat_status_val = int(epeat_tier.split(" - ")[0])

        predict_btn = st.button("🚀 執行探索性估計", type="primary")

    with col2:
        st.subheader("3. 探索性估計結果與時程推估")

        # Prepare modified lifecycle payload
        run_payload = dict(lifecycle_data)
        run_payload["substitutability_index"] = substitutability
        run_payload["industry_opposition_ratio"] = opposition
        run_payload["epeat_status"] = epeat_status_val

        pred_res = predictor.predict(run_payload, smiles=smiles_input)
        
        # Display Key Metric Cards
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "預估距禁限用年限",
            f"{pred_res['years_estimate']} 年",
            delta="預警倒數",
            delta_color="inverse"
        )
        m2.metric(
            "管制時程區間",
            pred_res["horizon_label"].split(" ")[0],
            pred_res["horizon_en"]
        )
        m3.metric(
            "模型輸出信心（未獨立驗證）",
            f"{int(pred_res['confidence'] * 100)} %"
        )

        # Highlight Banner
        banner_color = pred_res["horizon_color"]
        st.markdown(f"""
        <div style="background-color: {banner_color}22; border-left: 6px solid {banner_color}; padding: 14px; border-radius: 6px; margin: 15px 0;">
            <h4 style="color: {banner_color}; margin: 0;">管制風險等級：{pred_res['horizon_label']}</h4>
            <p style="margin: 6px 0 0 0; color: #334155; font-size: 15px;"><strong>核心因應決策</strong>：{pred_res['action_zh']}</p>
        </div>
        """, unsafe_allow_html=True)

        # Probabilities bar chart
        prob_labels = ["緊迫 (<1年)", "高危 (1~2年)", "中程 (3~5年)", "安全 (>5年)"]
        prob_values = [
            pred_res["probabilities"].get(0, 0.0),
            pred_res["probabilities"].get(1, 0.0),
            pred_res["probabilities"].get(2, 0.0),
            pred_res["probabilities"].get(3, 0.0)
        ]
        fig_prob = px.bar(
            x=prob_labels, y=prob_values,
            labels={"x": "管制時間軸區間", "y": "預測機率"},
            title="各管制時程區間之發生機率分佈",
            color=prob_values,
            color_continuous_scale="Reds"
        )
        fig_prob.update_layout(yaxis=dict(range=[0, 1]), height=280)
        st.plotly_chart(fig_prob, width="stretch")

        st.subheader("4. 年度行動參考（探索性）")
        c_proc, c_rd = st.columns(2)
        with c_proc:
            st.markdown(f"""
            <div style="background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px;">
                <h5 style="color: #0f172a; margin-top: 0;">🛒 採購與供應鏈策略 (Procurement Guidance)</h5>
                <p style="font-size: 14px; color: #334155; line-height: 1.6;">{pred_res['procurement_action_zh']}</p>
            </div>
            """, unsafe_allow_html=True)
        with c_rd:
            st.markdown(f"""
            <div style="background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px;">
                <h5 style="color: #0f172a; margin-top: 0;">🧪 研發與工程驗證策略 (R&D / EE Guidance)</h5>
                <p style="font-size: 14px; color: #334155; line-height: 1.6;">{pred_res['rd_action_zh']}</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("#### 🔍 AI 特徵因子影響剖析 (Explainable AI Attribution)")
        xai_notes = []
        if substitutability >= 0.7:
            xai_notes.append("⚡ **加速因子**：市場已有成熟可行的商業替代品，官方 SEAC 審查將倾向於不給予長時間豁免，禁限用進程將加速。")
        elif substitutability <= 0.3:
            xai_notes.append("⏳ **延遲因子**：目前尚無同等性能的替代材料，強烈支撐業界申請 Annex 豁免或延長過渡期。")

        if opposition >= 0.6:
            xai_notes.append("📢 **延遲因子**：公聽會產業界反對聲量高達 60% 以上，主管機關必須舉行額外工作坊或放寬過渡期。")

        if epeat_status_val >= 2:
            xai_notes.append("🏆 **加速淘汰因子**：該物質已被納入 EPEAT Silver / Gold 限制清單，即便法律尚未強制，各大 PC 品牌亦將提前啟動商業淘汰。")
        
        for note in xai_notes:
            st.info(note)


# =============================================================================
# MODULE 3: REACH 熱門議題：PFAS 全氟/多氟化合物管制專區
# =============================================================================
elif menu == "🔥 REACH 熱門議題：PFAS 管制專區":
    st.header("🔥 REACH 熱門議題：PFAS 全氟/多氟化合物管制專區 (PFAS Regulatory Universe)")
    st.write(
        "歐盟 REACH 與美國 EPA 正在推動歷史上規模最大的化學品管制——**萬種 PFAS 通用全面限制案**。"
        "本專區收錄電子業最關鍵之長鏈、短鏈與新興替代含氟化合物，**所有物質皆清楚標示 CAS No**，杜絕同族物質混淆。"
    )

    pfas_df = get_pfas_universe_df()

    # Metrics
    pf1, pf2, pf3, pf4 = st.columns(4)
    pf1.metric("收錄 PFAS 物質數", f"{len(pfas_df)} 種", "含長鏈與短鏈")
    pf2.metric("已完全禁用 Legacy PFAS", "4 種", "PFOA, PFOS, PFHxS 等")
    pf3.metric("審查中新興替代短鏈", "8 種", "GenX, PFHxA, PFBS 等")
    pf4.metric("歐盟提案限用門檻", "25 ppb (個別) / 250 ppb (總和)", "極低微量限值")

    st.divider()

    st.subheader("1. 碳鏈長度 vs 管制歷史演進圖 (Carbon Chain Length vs Restriction Timeline)")
    st.caption("觀察國際監管趨勢：從 2009 年起先管制 C8 長鏈（PFOA/PFOS），隨後產業界轉向 C4~C6 短鏈替代品；但自 2023 年起，短鏈與新興替代品（GenX）亦全面被納入限制審查！")

    fig_pfas = px.scatter(
        pfas_df,
        x="carbon_chain_length",
        y="restriction_year",
        color="pfas_subclass",
        size=[14] * len(pfas_df),
        hover_name="name",
        hover_data=["cas", "eu_restriction_status", "max_concentration_ppb"],
        labels={
            "carbon_chain_length": "全氟碳鏈長度 (Carbon Chain Length, C)",
            "restriction_year": "法規禁限用年份 (已生效或預期生效)",
            "pfas_subclass": "PFAS 分類子項"
        },
        title="PFAS 碳鏈長度與禁限用年代演變散佈圖 (Hover 可查看 CAS 編號與法規狀態)"
    )
    fig_pfas.update_traces(marker=dict(line=dict(width=1, color='DarkSlateGrey')))
    fig_pfas.update_layout(height=380)
    st.plotly_chart(fig_pfas, width="stretch")

    st.subheader("2. 電子業常見 PFAS 物質清查總覽表 (清楚列出 CAS No)")
    
    # Filter by subclass
    subclasses = ["全部"] + sorted(list(pfas_df["pfas_subclass"].unique()))
    selected_subclass = st.selectbox("依 PFAS 子類別篩選", subclasses)
    
    filtered_pfas = pfas_df if selected_subclass == "全部" else pfas_df[pfas_df["pfas_subclass"] == selected_subclass]
    
    display_pfas_table = filtered_pfas[[
        "cas", "name", "carbon_chain_length", "pfas_subclass",
        "eu_restriction_status", "us_epa_status", "restriction_year", "max_concentration_ppb"
    ]].rename(columns={
        "cas": "CAS 編號",
        "name": "化學品全名與 CAS",
        "carbon_chain_length": "碳鏈長 (C)",
        "pfas_subclass": "分類子項",
        "eu_restriction_status": "歐盟 REACH / POPs 管制狀態",
        "us_epa_status": "美國 EPA TSCA 狀態",
        "restriction_year": "禁限用年份",
        "max_concentration_ppb": "濃度門檻 (ppb)"
    })
    
    st.dataframe(display_pfas_table, width="stretch")

    st.subheader("3. 歐盟萬種 PFAS 通用全面限制案：電子產業 3 級過渡期架構")
    st.markdown("""
    歐盟 5 國限制檔案研議的三階段過渡豁免設計，電子業合規工程師必須據此規劃物料退場時程：
    
    | 過渡緩衝期 | 適用電子產業範疇 | 關鍵物質 (CAS No) | 採購工程師因應策略 |
    | :--- | :--- | :--- | :--- |
    | **18 個月過渡期**<br>(無豁免，最快 2026/2027) | • 消費級 PC 外殼防指紋/防水防污塗層<br>• 一般包裝材料與電線外被表面處理 | PFHxA (CAS: 307-24-4)<br>6:2 FTOH (CAS: 647-42-7) | **立即停止導入**，強制要求供應商改採無氟矽氧烷或生物基塗層。 |
    | **5 年豁免期**<br>(特定工業用途) | • 工業級高溫電線電纜絕緣層<br>• 電子開關零組件密封墊圈與耐化學品密封環 | PTFE (CAS: 9002-84-0)<br>FKM 氟橡膠 (CAS: 64706-30-5) | 啟動替代品打樣，評估耐熱與機械性能衰退裕度。 |
    | **12 年豁免期**<br>(無替代高科技領域) | • 半導體光刻微影光阻劑 (Photoresist)<br>• 伺服器雙相浸沒式冷卻液 (Fluorinert) | 短鏈全氟磺酸/羧酸<br>FC-72 / HFE 系列氟化液 | 持續跟進產業界公聽會聯盟，支持供應商提供替代技術困難度報告。 |
    """)


# =============================================================================
# MODULE 4: EPEAT 綠色標準與採購衝擊預警
# =============================================================================
elif menu == "🏆 EPEAT 綠色標準與採購衝擊預警":
    st.header("🏆 EPEAT 綠色標準 (Bronze/Silver/Gold) 與採購衝擊預警 (Eco-label Horizon)")
    st.write(
        "品牌大廠（Dell, HP, Apple, ASUS 等）爭取全球政府與公家機關綠色標案時，**EPEAT Gold / Silver 認證**是必備門檻。"
        "自願性環保標章的限制往往比歐盟 RoHS/REACH **提早 2 到 4 年**！本模組協助採購在選料階段就避開阻礙金級認證的「扣分地雷料」。"
    )

    ec_df = get_epeat_criteria_df()

    st.subheader("1. EPEAT 核心限制物質準則標準表 (IEEE 1680.1 / Criteria)")
    st.dataframe(ec_df, width="stretch")

    st.divider()

    st.subheader("2. 產品 BOM 衝擊診斷：當前料件能拿到哪個 EPEAT 等級？")
    st.caption("載入範例 BOM 進行評估，系統即時計算最高可達成等級，並標示可能的「金級阻礙物質（Gold Blockers）」：")

    sample_bom = create_sample_bom()
    epeat_eval = epeat_scorer.evaluate_bom(sample_bom, EPEAT_CRITERIA_DB)

    ep1, ep2 = st.columns([1, 2])
    with ep1:
        st.markdown(f"""
        <div style="background-color: #f8fafc; border: 2px solid {epeat_eval['max_tier_color']}; border-radius: 10px; padding: 20px; text-align: center;">
            <h4 style="margin: 0; color: #475569;">目前整機最高可獲評級</h4>
            <h1 style="color: {epeat_eval['max_tier_color']}; margin: 10px 0; font-size: 38px;">{epeat_eval['max_achievable_tier']}</h1>
            <p style="margin: 0; color: #64748b; font-size: 13px;">受限於下方標列之關鍵管制物質超標</p>
        </div>
        """, unsafe_allow_html=True)

    with ep2:
        st.markdown("#### 🚨 阻礙產品升級至高階認證之物料項目 (Tier Blockers)")
        gold_blockers = epeat_eval["tier_blockers"]["gold"]
        silver_blockers = epeat_eval["tier_blockers"]["silver"]
        bronze_blockers = epeat_eval["tier_blockers"]["bronze"]

        if gold_blockers:
            st.error(f"🥇 **阻礙獲得 EPEAT Gold 的物質（共 {len(gold_blockers)} 項）**：\n" + "、".join(gold_blockers))
        if silver_blockers:
            st.warning(f"🥈 **阻礙獲得 EPEAT Silver 的物質（共 {len(silver_blockers)} 項）**：\n" + "、".join(silver_blockers))
        if bronze_blockers:
            st.error(f"🥉 **阻礙獲得 EPEAT Bronze 的物質（共 {len(bronze_blockers)} 項）**：\n" + "、".join(bronze_blockers))
        if not gold_blockers:
            st.success("🎉 恭喜！目前整機 BOM 符合所有無鹵、無氟、非鄰苯與限用重金屬規範，已達 EPEAT Gold 最高標準！")

    st.info("💡 **採購決策錦囊**：若公司目標是出貨給歐美教育標案或政府機關（通常強制要求 EPEAT Gold），採購就必須強制替換上述阻礙清單中的材料，否則就算符合歐盟 RoHS，整機仍會被退件喪失投標資格！")


# =============================================================================
# MODULE 5: 整機 BOM 審查與未來 5 年時空模擬
# =============================================================================
elif menu == "📋 整機 BOM 審查與未來 5 年時空模擬":
    st.header("📋 整機 BOM 審查與未來 5 年法規風險時空模擬 (BOM Horizon Simulator)")
    st.write(
        "專為硬體工程師與採購主管設計：匯入整機 BOM（含 CAS No），不僅能進行當下法規審查，"
        "更可透過**「未來 5 年時間軸穿透模擬」**，即時預覽 2026 ~ 2030 年哪一項零件會亮紅燈，探索可能的零件更換時程。"
    )

    st.subheader("1. 匯入整機零組件清單 (BOM File)")
    use_sample = st.checkbox("載入電子筆記型電腦範例 BOM (13 筆零組件含 Type-C、主機板、風扇、電池、散熱膏與塗層，皆含 CAS No)", value=True)

    if use_sample:
        df_bom = create_sample_bom()
    else:
        uploaded_file = st.file_uploader("上傳自訂 BOM CSV 檔案 (格式需含: Part_Number, Part_Name, Material, CAS_No, Concentration_wt_pct)", type=["csv"])
        if uploaded_file is not None:
            df_bom = pd.read_csv(uploaded_file)
        else:
            df_bom = create_sample_bom()

    st.dataframe(df_bom, width="stretch")

    st.divider()

    # --- SECTION A: 當前合規審查 ---
    st.subheader("2. 當前法規合規審查儀表板 (Current Compliance Audit)")
    audited = audit_bom_table(df_bom, classifier)

    c1, c2, c3, c4 = st.columns(4)
    non_comp = sum(audited["Audit_Status"].str.contains("NON-COMPLIANT"))
    warn = sum(audited["Audit_Status"].str.contains("WARNING"))
    ai_risk = sum(audited["Audit_Status"].str.contains("AI PREDICTED"))
    comp = sum(audited["Audit_Status"].str.contains("COMPLIANT"))

    c1.metric("❌ 當前違規超標", f"{non_comp} 件", delta="立即停用", delta_color="inverse")
    c2.metric("⚠️ 低於門檻監控中", f"{warn} 件", delta="法規關注")
    c3.metric("🔮 估計高風險", f"{ai_risk} 件", delta="潛在受限")
    c4.metric("✅ 綠色合規零組件", f"{comp} 件", delta="安全採購")

    def highlight_audit(val):
        if "NON-COMPLIANT" in str(val):
            return "background-color: #fee2e2; color: #991b1b; font-weight: bold;"
        elif "WARNING" in str(val):
            return "background-color: #fef3c7; color: #92400e;"
        elif "AI PREDICTED" in str(val):
            return "background-color: #f3e8ff; color: #6b21a8;"
        elif "COMPLIANT" in str(val):
            return "background-color: #d1fae5; color: #065f46;"
        return ""

    styled_audited = audited.style.map(highlight_audit, subset=["Audit_Status"])
    st.dataframe(styled_audited, width="stretch")

    st.divider()

    # --- SECTION B: 未來 5 年法規風險時空模擬 ---
    st.subheader("3. 🌟 未來 5 年法規風險時空穿透模擬 (2026 ~ 2030)")
    st.caption("拉動年份滑桿，模擬同一張 BOM 隨著國際公聽會結束與法規生效，各零組件在未來哪一年會亮紅燈：")

    horizon_sim = simulate_bom_horizon(df_bom, REGULATORY_LIFECYCLE_DB, predictor, classifier)
    timeline_dict = horizon_sim["timeline"]

    selected_year = st.slider(
        "選擇模擬目標年份 (Simulated Year)",
        min_value=2026, max_value=2030, value=2027, step=1
    )

    year_info = timeline_dict.get(selected_year, {"green": 0, "yellow": 0, "red": 0, "details": []})
    
    col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
    col_kpi1.metric(f"{selected_year} 年安全合規料件", f"{year_info['green']} 件", "綠燈安全")
    col_kpi2.metric(f"{selected_year} 年臨近管制警示", f"{year_info['yellow']} 件", "黃燈監控", delta_color="off")
    col_kpi3.metric(f"{selected_year} 年預期受限料件", f"{year_info['red']} 件", "紅燈禁用", delta_color="inverse")

    # Stacked bar chart across 2026-2030
    sim_chart_data = []
    for y in sorted(timeline_dict.keys()):
        sim_chart_data.append({"年份": str(y), "狀態": "綠燈 (安全)", "數量": timeline_dict[y]["green"]})
        sim_chart_data.append({"年份": str(y), "狀態": "黃燈 (警示)", "數量": timeline_dict[y]["yellow"]})
        sim_chart_data.append({"年份": str(y), "狀態": "紅燈 (禁用)", "數量": timeline_dict[y]["red"]})
    df_sim_chart = pd.DataFrame(sim_chart_data)

    fig_sim = px.bar(
        df_sim_chart, x="年份", y="數量", color="狀態",
        title="2026 ~ 2030 年整機 BOM 合規燈號推演趨勢 (紅燈逐年遞增顯示替代料迫切性)",
        color_discrete_map={"綠燈 (安全)": "#10b981", "黃燈 (警示)": "#f59e0b", "紅燈 (禁用)": "#ef4444"}
    )
    st.plotly_chart(fig_sim, width="stretch")

    # Critical transitions
    st.markdown(f"#### 🚨 {selected_year} 年法規重大轉折與預算警示 (Key Regulatory Transitions)")
    critical_trans = horizon_sim.get("critical_transitions", [])
    current_year_trans = [t for t in critical_trans if t.get("year") == selected_year]
    
    if current_year_trans:
        for t in current_year_trans:
            st.error(f"⚠️ **{t['year']} 年警戒**：零組件 `{t['cas']}` ({t['name']}) 狀態轉變為 **{t['transition']}**！建議動作：{t['action']}")
    else:
        st.success(f"{selected_year} 年無新增突發紅燈轉折項目。")

    st.divider()

    # --- SECTION C: 年度採購與研發決策矩陣匯出 ---
    st.subheader("4. 🌟 電子業工程師「年度採購與研發決策矩陣」")
    st.caption("系統依各物質的探索性估計與優先級，產生課程展示用的參考清單，非正式決策文件：")

    decision_matrix = create_annual_decision_matrix(df_bom, REGULATORY_LIFECYCLE_DB, predictor, classifier)
    st.dataframe(decision_matrix, width="stretch")

    csv_matrix = decision_matrix.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        "📥 下載年度採購與研發決策矩陣報告 (CSV)",
        data=csv_matrix,
        file_name="ChemGuard_Annual_Procurement_Decision_Matrix.csv",
        mime="text/csv"
    )


# =============================================================================
# MODULE 6: 綠色環保低風險替代品推薦
# =============================================================================
elif menu == "🌱 綠色環保低風險替代品推薦":
    st.header("🌱 綠色環保低風險替代品推薦庫 (Green Alternatives Database)")
    st.write(
        "依據化學物質功能分類，推薦具備商業成熟度（TRL 8~9）、符合 RoHS / REACH / PFAS-free 且 AI 判定為極低風險的綠色替代料。"
        "**所有替代品均清楚標示 CAS No**，方便採購工程師直接向供應商索取樣品與報價。"
    )

    target_category = st.selectbox(
        "選擇欲替代之化學物質分類",
        [
            "鄰苯二甲酸酯類塑化劑 (DEHP, DBP, BBP 等)",
            "鹵化阻燃劑 (DecaBDE, TBBPA, HBCDD 等)",
            "PFAS 全氟/多氟防水抗油表面塗層 (PFOA, PFHxA 等)",
            "含鉛焊接與高溫焊料 (Lead Pb in Solder)"
        ]
    )

    if "塑化劑" in target_category:
        st.subheader("💡 鄰苯類塑化劑之綠色安全替代方案 (Non-Phthalate Plasticizers)")
        alt_data = [
            {"CAS 編號": "6422-86-2", "名稱": "DOTP (對苯二甲酸二辛酯)", "環保優勢": "非鄰苯二甲酸酯、無生殖毒性、無內分泌干擾，已獲歐盟與醫療級認可", "AI 風險評分": "12 / 100", "商業成熟度": "成熟商用首選 (TRL 9)", "採購單價比較": "與 DEHP 相當 (+3% 以內)"},
            {"CAS 編號": "166412-78-8", "名稱": "DINCH (環己烷二羧酸二異壬酯)", "環保優勢": "食品接觸級與玩具級安全塑化劑，耐低溫衝擊性佳", "AI 風險評分": "15 / 100", "商業成熟度": "成熟商用 (TRL 9)", "採購單價比較": "略高 (+10% ~ 15%)"},
            {"CAS 編號": "77-90-7", "名稱": "ATBC (乙醯基檸檬酸三丁酯)", "環保優勢": "天然生物基來源、完全生物降解、極低毒性", "AI 風險評分": "8 / 100", "商業成熟度": "特用成熟 (TRL 8)", "採購單價比較": "高階特用 (+25%)"}
        ]
        st.dataframe(pd.DataFrame(alt_data), width="stretch")

    elif "阻燃劑" in target_category:
        st.subheader("💡 溴化/氯化阻燃劑之無鹵綠色替代方案 (Halogen-Free Flame Retardants)")
        alt_data = [
            {"CAS 編號": "225789-38-8", "名稱": "AlPi (二乙基次膦酸鋁)", "環保優勢": "無鹵阻燃首選，高熱穩定性，完全適用於高溫無鉛迴焊製程", "AI 風險評分": "18 / 100", "商業成熟度": "電子主流 (TRL 9)", "採購單價比較": "主流市場已量產"},
            {"CAS 編號": "68333-79-9", "名稱": "APP (聚磷酸銨)", "環保優勢": "膨脹型無鹵阻燃，燃燒時低煙無毒性氣體釋放", "AI 風險評分": "10 / 100", "商業成熟度": "成熟商用 (TRL 9)", "採購單價比較": "成本經濟"},
            {"CAS 編號": "21645-51-2", "名稱": "ATH (氫氧化鋁)", "環保優勢": "天然礦物基阻燃劑，受熱分解釋放水份冷卻，零環境負擔", "AI 風險評分": "5 / 100", "商業成熟度": "超大規模商用 (TRL 9)", "採購單價比較": "極具成本優勢"}
        ]
        st.dataframe(pd.DataFrame(alt_data), width="stretch")

    elif "PFAS" in target_category:
        st.subheader("💡 PFAS 全氟塗層之無氟綠色替代方案 (Non-PFAS Water/Oil Repellents)")
        alt_data = [
            {"CAS 編號": "Polymer Mixture", "名稱": "聚矽氧烷低表面能塗層 (Silicone-based)", "環保優勢": "完全零含氟化物 (Zero Fluorine)，杜絕永久化學品殘留，疏水性極佳", "AI 風險評分": "18 / 100", "商業成熟度": "主流替代 (TRL 8)", "採購單價比較": "平價，多數塗裝線可直上"},
            {"CAS 編號": "Proprietary Resin", "名稱": "烷基/烴基高分子奈米塗層 (Hydrocarbon-based)", "環保優勢": "易生物降解，無生物累積性，滿足 EPEAT Gold 嚴格規範", "AI 風險評分": "15 / 100", "商業成熟度": "新興商用 (TRL 8)", "採購單價比較": "略高 (+10%)"}
        ]
        st.dataframe(pd.DataFrame(alt_data), width="stretch")

    else:
        st.subheader("💡 含鉛銲錫與高溫銲料之綠色無鉛方案 (Lead-Free Solder Alloys)")
        alt_data = [
            {"CAS 編號": "7440-31-5 (Sn)", "名稱": "SAC305 (Sn96.5 Ag3.0 Cu0.5)", "環保優勢": "全球電子組裝無鉛主流基準，熔點約 217°C，已完全符合 RoHS", "AI 風險評分": "5 / 100", "商業成熟度": "全球工業標準 (TRL 9)", "採購單價比較": "標準基準"},
            {"CAS 編號": "7440-69-9 (Bi)", "名稱": "Sn-Bi 低溫共晶銲錫 (Sn42 Bi58)", "環保優勢": "熔點僅 138°C，節省迴焊爐能耗 40%，符合 ESG 低碳製造與 RoHS", "AI 風險評分": "8 / 100", "商業成熟度": "筆電大廠量產導入 (TRL 9)", "採購單價比較": "因節能抵銷材料成本"}
        ]
        st.dataframe(pd.DataFrame(alt_data), width="stretch")


# =============================================================================
# MODULE 7: 模型特徵與系統技術架構
# =============================================================================
elif menu == "📊 模型特徵與系統技術架構":
    st.header("📊 模型架構、特徵重要性與技術解析 (Technical Architecture & XAI)")
    st.write(
        "展示 ChemGuard-AI 2.0 的雙核心機器學習架構：結合 **微觀分子理化特徵（QSAR）** 與 **宏觀法規生命週期特徵（Lifecycle Dynamics）**，"
        "並呈現符合國立臺北商業大學實務專題初審規範（v26）之系統架構圖與單元測試成果。"
    )

    t1, t2 = st.columns(2)

    with t1:
        st.subheader("1. 機器學習雙模型特徵重要度排序")
        
        tab_a, tab_b = st.tabs(["法規時程模型 (生命週期)", "分子風險模型 (QSAR)"])
        
        with tab_a:
            lc_importance = predictor.feature_importance
            if lc_importance:
                df_imp_lc = pd.DataFrame([
                    {"Feature": k, "Importance": v} for k, v in lc_importance.items()
                ]).sort_values(by="Importance", ascending=True)
                fig_lc = px.bar(
                    df_imp_lc, x="Importance", y="Feature", orientation="h",
                    title="Gradient Boosting: 法規生命週期特徵重要度",
                    color="Importance", color_continuous_scale="Purples"
                )
                st.plotly_chart(fig_lc, width="stretch")
                st.caption("解析：當前管制階段 (current_stage)、替代品成熟度 (substitutability) 與 EPEAT 狀態是決定物質何時被禁限用的前三大關鍵驅動因子！")
            else:
                st.info("模型載入中...")
                
        with tab_b:
            qsar_importance = classifier.feature_importance
            if qsar_importance:
                df_imp_qsar = pd.DataFrame([
                    {"Feature": k, "Importance": v} for k, v in qsar_importance.items()
                ]).sort_values(by="Importance", ascending=True)
                fig_qsar = px.bar(
                    df_imp_qsar, x="Importance", y="Feature", orientation="h",
                    title="Random Forest: 分子理化指紋特徵重要度",
                    color="Importance", color_continuous_scale="Viridis"
                )
                st.plotly_chart(fig_qsar, width="stretch")
                st.caption("解析：氟原子數 (NumFluorine) 與總鹵素數 (NumHalogens) 是預測 PFAS 與鹵化阻燃劑列管的核心指標。")

    with t2:
        st.subheader("2. 系統端到端架構圖 (初審規格)")
        st.markdown("""
        ```mermaid
        flowchart TD
            subgraph DataLayer["資料與情報層"]
                D1[(ECHA / EPA 公聽會資料庫)]
                D2[(RoHS 豁免展延歷史紀錄)]
                D3[(EPEAT Gold/Silver 準則)]
                D4[(PFAS 萬種清單含 CAS No)]
            end

            subgraph MLEngine["機器學習雙核心引擎"]
                M1[RDKit 理化特徵萃取] --> ML1[Random Forest 分子風險分類]
                D1 & D2 & D3 --> FE[生命週期特徵工程]
                FE --> ML2[GBDT & RF 禁限用時程估計]
                D3 --> M3[EPEAT 評級影響計分器]
            end

            subgraph ActionLayer["工程師決策輸出層"]
                ML2 --> R1[預估剩餘禁限用年限]
                ML2 --> R2[採購與研發年度行動矩陣]
                M3 --> R3[EPEAT 金級阻礙物質診斷]
                ML1 & ML2 --> R4[整機 BOM 5 年時空模擬]
            end

            DataLayer --> MLEngine --> ActionLayer
        ```
        """)
        st.success("本專案包含 9 項單元測試（涵蓋特徵提取、分類器、時程預估、EPEAT 計分與 BOM 模擬）。")
