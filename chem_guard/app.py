# -*- coding: utf-8 -*-
"""
ChemGuard-AI 2.0: Electronics chemical-regulation lifecycle exploratory-estimate prototype (prototype in development)
Electronics Chemical Regulatory Lifecycle Exploratory Estimates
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
    page_title="ChemGuard-AI 2.0 Chemical Regulation Exploratory Estimate Prototype",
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
st.sidebar.caption("Chemical-regulation lifecycle exploratory estimates (prototype)")

menu = st.sidebar.radio(
    "Modules",
    [
        "🌐 Regulatory Intelligence Radar",
        "⏳ Time-to-Restriction Estimate",
        "🔥 PFAS Regulatory Universe",
        "🏆 EPEAT Standards & Impact",
        "📋 BOM Audit & 5-Year Simulation",
        "🌱 Green Alternatives",
        "📊 Model Features & Architecture"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("""
**🎯 What this prototype explores**:
- **Early signals**: combines public consultations, substitute maturity, and EPEAT status to estimate how soon a substance may face restriction.
- **Planning ahead**: a coursework exploration of moving from reactive RoHS/REACH compliance toward earlier second-source qualification.
- **CAS-number traceability**: every substance is keyed to its CAS number to avoid confusion between similar substances.

*Prototype in development; exploratory estimates, not independently validated and not compliance advice.*
""")

# Current Year baseline
CURRENT_YEAR = datetime.datetime.now().year


# =============================================================================
# MODULE 1: Regulatory Intelligence Radar
# =============================================================================
if menu == "🌐 Regulatory Intelligence Radar":
    st.header("🌐 Global Electronics Chemical Regulation Radar (Regulatory Intelligence Radar)")
    st.write(
        "Tracks ongoing stakeholder consultations under EU ECHA, RoHS reviews (Oeko-Institut), and US EPA TSCA. "
        "Seed-data summary of consultation windows and industry responses, used to explore potential restriction signals 3-7 years ahead."
    )

    # KPI Summary Cards
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Active regulatory consultations", "4 cases", "Incl. universal PFAS proposal")
    k2.metric("Substances under review", "10,000+", "Incl. per-/polyfluoroalkyl substances")
    k3.metric("Avg. proposal-to-ban timeline", "5.4 years", "Early-signal window in seed data")
    k4.metric("Substances EPEAT Gold restricts early", "18 categories", "EPEAT criteria ahead of EU rules")

    st.divider()

    st.subheader("📢 Major Active Consultations & Industry Responses")

    consultation_cases = [
        {
            "framework": "EU REACH",
            "case_name": "Universal PFAS Restriction Proposal (Universal PFAS Restriction Dossier)",
            "lead_body": "ECHA (joint proposal by Germany, Netherlands, Denmark, Sweden, Norway)",
            "current_stage": "RAC & SEAC committee review (5,600+ industry comments received in consultation)",
            "key_materials": "PTFE (high-frequency insulation / 5G), PVDF (lithium-battery binder), Fluorinert (immersion cooling), fluoroelastomer (FKM)",
            "industry_focus": "No fluorine-free substitute with equivalent dielectric properties for semiconductor processes and high-speed transmission; industry seeks a 12-year derogation",
            "expected_timeline": "Legislation expected 2026-2027; 18-month transition expected for consumer-electronics coatings, possible 12-year derogation for semiconductors",
            "status": "🚨 Critical negotiation phase"
        },
        {
            "framework": "EU RoHS 3.0",
            "case_name": "Annex II restricted-substance expansion review (Review of Restricted Substance Candidates)",
            "lead_body": "Oeko-Institut / European Commission DG ENV",
            "current_stage": "Public consultation responses compiled; Commission drafting the amending directive",
            "key_materials": "MCCP (medium-chain chlorinated paraffins, CAS: 85681-73-8), TBBPA (tetrabromobisphenol A, CAS: 79-94-7), ATO (antimony trioxide, CAS: 1309-64-4)",
            "industry_focus": "Substitutes exist for MCCP outside flame-retardant cables but cost more; TBBPA is reactively bound in FR-4 substrates with no free monomer",
            "expected_timeline": "Amending directive expected late 2026 with a 2-year transition (full restriction estimated 2028)",
            "status": "⚠️ Proposal imminent"
        },
        {
            "framework": "EU RoHS exemptions",
            "case_name": "Annex III exemptions 7(a) & 7(c)-I renewal review (RoHS Exemption Pack 22)",
            "lead_body": "Bio IS / Fraunhofer IZM / European Commission",
            "current_stage": "Stakeholder technical consultation report under evaluation",
            "key_materials": "Lead (CAS: 7439-92-1) in high-melting-point solder (7a) and piezoelectric/ceramic dielectrics (7c-I)",
            "industry_focus": "Lead-free alloys (e.g. Bi-Ag) have insufficient thermal-fatigue life for server and automotive high-temperature/vibration environments",
            "expected_timeline": "Exemptions expected to extend to 2027, with narrower allowances for consumer PCs",
            "status": "⏳ Renewal under negotiation"
        },
        {
            "framework": "US EPA TSCA",
            "case_name": "Section 6 risk-management rulemaking for existing high-priority chemicals",
            "lead_body": "US Environmental Protection Agency (US EPA)",
            "current_stage": "Proposed rule in preparation (public consultation)",
            "key_materials": "TCE (trichloroethylene, CAS: 79-01-6), PCE (tetrachloroethylene, CAS: 127-18-4), DecaBDE (residual controls)",
            "industry_focus": "Transition periods for electronics precision-cleaning agents and specialty solvents",
            "expected_timeline": "Final rule expected 2026-2027, phasing out most industrial uses",
            "status": "⚠️ Under strict control"
        }
    ]

    for item in consultation_cases:
        with st.expander(f"{item['status']} 【{item['framework']}】{item['case_name']}", expanded=True):
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown(f"**Lead body**: `{item['lead_body']}`")
                st.markdown(f"**Current stage**: {item['current_stage']}")
                st.markdown(f"**Key materials**: {item['key_materials']}")
            with c2:
                st.markdown(f"**Industry response focus**: {item['industry_focus']}")
                st.markdown(f"**Expected restriction timeline**: :red[{item['expected_timeline']}]")

    st.divider()

    st.subheader("📈 Average Duration by Regulatory Lifecycle Stage (Regulatory Progression Timeline)")
    timeline_data = [
        {"Stage": "1. Early proposal / concern", "Duration_Months": 18, "Description": "Academia/NGOs raise health concerns; listed in CoRAP evaluation"},
        {"Stage": "2. Consultation & comments", "Duration_Months": 12, "Description": "Official consultation (6 months); industry associations submit substitute-barrier data"},
        {"Stage": "3. Committee review (RAC/SEAC)", "Duration_Months": 18, "Description": "Toxicology and socio-economic assessment; derogations considered"},
        {"Stage": "4. Draft notification & transition", "Duration_Months": 24, "Description": "WTO TBT notification; draft restriction published with 18-36 month substitution buffer"},
        {"Stage": "5. Restriction in force", "Duration_Months": 0, "Description": "Published in the EU Official Journal; customs enforcement, recalls and penalties"}
    ]
    df_tl = pd.DataFrame(timeline_data)
    fig_tl = px.bar(
        df_tl, x="Duration_Months", y="Stage", orientation="h",
        text="Duration_Months",
        title="Average regulatory progression (months): from first signal to restriction in force",
        labels={"Duration_Months": "Average duration (months)", "Stage": "Regulatory stage"},
        color="Duration_Months", color_continuous_scale="Blues_r"
    )
    fig_tl.update_traces(texttemplate='%{text} months', textposition='outside')
    st.plotly_chart(fig_tl, width="stretch")
    st.info("💡 **Note from compliance practice**: stages 2 (consultation) and 3 (committee review) are typically when companies still have time to qualify a second source, rather than waiting until stages 4-5.")


# =============================================================================
# MODULE 2: Time-to-Restriction Exploratory Estimate
# =============================================================================
elif menu == "⏳ Time-to-Restriction Estimate":
    st.header("⏳ Time-to-Restriction Exploratory Estimate")
    st.write(
        "Enter a CAS number and current regulatory-stage features. The prototype uses **random-forest regression and gradient-boosting classification** models to "
        "produce an exploratory estimate of **how soon the substance may face restriction**. This is a coursework-prototype simulation, not independently validated, and not a basis for procurement or R&D decisions."
    )

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("1. Select or define a compound")
        
        # Build quick selection options showing CAS prominently
        quick_options = []
        cas_keys = list(REGULATORY_LIFECYCLE_DB.keys())
        for cas in cas_keys:
            info = REGULATORY_LIFECYCLE_DB[cas]
            quick_options.append(f"{cas} | {info['substance_name']}")
        
        selected_option = st.selectbox(
            "Load a substance from the seed database (with CAS No.)",
            options=quick_options,
            index=0
        )
        selected_cas = selected_option.split(" | ")[0]
        lifecycle_data = REGULATORY_LIFECYCLE_DB.get(selected_cas, {})
        
        cas_input = st.text_input("CAS Registry Number", value=selected_cas, key=f"cas_input_{selected_cas}")

        # Typing a CAS number that exists in the seed database also loads
        # that substance, not only choosing it from the dropdown above.
        effective_cas = cas_input.strip() if cas_input.strip() in REGULATORY_LIFECYCLE_DB else selected_cas
        if effective_cas != selected_cas:
            lifecycle_data = REGULATORY_LIFECYCLE_DB.get(effective_cas, {})

        name_input = st.text_input("Substance name", value=lifecycle_data.get("substance_name", ""), key=f"name_input_{effective_cas}")
        
        # Find SMILES from SEED_CHEMICALS
        seed_item = next((item for item in SEED_CHEMICALS if item["cas"] == effective_cas), None)
        smiles_default = seed_item["smiles"] if seed_item else ""
        smiles_input = st.text_area("SMILES structure (optional)", value=smiles_default, height=70, key=f"smiles_input_{effective_cas}")

        st.subheader("2. Adjust regulatory-stage parameters")
        st.caption("Adjust the regulatory situation and see how the exploratory estimate changes:")
        
        substitutability = st.slider(
            "Substitute maturity (Substitutability Index)",
            min_value=0.0, max_value=1.0,
            value=float(lifecycle_data.get("substitutability_index", 0.5)),
            step=0.05, key=f"substitutability_{effective_cas}",
            help="0.0: no substitute (e.g. lead in high-reliability solder, PTFE); 1.0: mature low-cost substitutes available (e.g. DOTP/DINCH replacing DEHP)"
        )
        
        opposition = st.slider(
            "Industry opposition in consultation (Industry Opposition)",
            min_value=0.0, max_value=1.0,
            value=float(lifecycle_data.get("industry_opposition_ratio", 0.5)),
            step=0.05, key=f"opposition_{effective_cas}",
            help="Share of opposing industry comments in consultation. High opposition may lead to derogation extensions."
        )
        
        epeat_tier = st.selectbox(
            "EPEAT voluntary-standard inclusion level",
            options=["0 - Not mentioned", "1 - Disclosure only (Bronze)", "2 - Restricted use (Silver)", "3 - Strictly prohibited (Gold)"],
            index=int(lifecycle_data.get("epeat_status", 0)),
            key=f"epeat_tier_{effective_cas}"
        )
        epeat_status_val = int(epeat_tier.split(" - ")[0])

        predict_btn = st.button("🚀 Run exploratory estimate", type="primary")

    with col2:
        st.subheader("3. Exploratory estimate result")

        # Prepare modified lifecycle payload
        run_payload = dict(lifecycle_data)
        run_payload["substitutability_index"] = substitutability
        run_payload["industry_opposition_ratio"] = opposition
        run_payload["epeat_status"] = epeat_status_val

        pred_res = predictor.predict(run_payload, smiles=smiles_input)
        
        # Display Key Metric Cards
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Estimated years to restriction",
            f"{pred_res['years_estimate']} years",
            delta="exploratory countdown",
            delta_color="inverse"
        )
        m2.metric(
            "Restriction horizon band",
            pred_res["horizon_label"].split(" ")[0],
            pred_res["horizon_en"]
        )
        m3.metric(
            "Model output confidence (not independently validated)",
            f"{int(pred_res['confidence'] * 100)} %"
        )

        # Highlight Banner
        banner_color = pred_res["horizon_color"]
        st.markdown(f"""
        <div style="background-color: {banner_color}22; border-left: 6px solid {banner_color}; padding: 14px; border-radius: 6px; margin: 15px 0;">
            <h4 style="color: {banner_color}; margin: 0;">Regulatory risk band: {pred_res['horizon_label']}</h4>
            <p style="margin: 6px 0 0 0; color: #334155; font-size: 15px;"><strong>Suggested response (exploratory)</strong>: {pred_res['action_zh']}</p>
        </div>
        """, unsafe_allow_html=True)

        # Probabilities bar chart
        prob_labels = ["Imminent (<1 yr)", "High (1-2 yrs)", "Medium (3-5 yrs)", "Long-term (>5 yrs)"]
        prob_values = [
            pred_res["probabilities"].get(0, 0.0),
            pred_res["probabilities"].get(1, 0.0),
            pred_res["probabilities"].get(2, 0.0),
            pred_res["probabilities"].get(3, 0.0)
        ]
        fig_prob = px.bar(
            x=prob_labels, y=prob_values,
            labels={"x": "Horizon band", "y": "Model probability"},
            title="Model probability by horizon band (exploratory)",
            color=prob_values,
            color_continuous_scale="Reds"
        )
        fig_prob.update_layout(yaxis=dict(range=[0, 1]), height=280)
        st.plotly_chart(fig_prob, width="stretch")

        st.subheader("4. Annual action reference (exploratory)")
        c_proc, c_rd = st.columns(2)
        with c_proc:
            st.markdown(f"""
            <div style="background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px;">
                <h5 style="color: #0f172a; margin-top: 0;">🛒 Procurement & supply-chain notes (exploratory)</h5>
                <p style="font-size: 14px; color: #334155; line-height: 1.6;">{pred_res['procurement_action_zh']}</p>
            </div>
            """, unsafe_allow_html=True)
        with c_rd:
            st.markdown(f"""
            <div style="background-color: #f8fafc; border: 1px solid #cbd5e1; border-radius: 8px; padding: 14px;">
                <h5 style="color: #0f172a; margin-top: 0;">🧪 R&D / engineering validation notes (exploratory)</h5>
                <p style="font-size: 14px; color: #334155; line-height: 1.6;">{pred_res['rd_action_zh']}</p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("#### 🔍 Feature-factor notes (Explainable AI Attribution)")
        xai_notes = []
        if substitutability >= 0.7:
            xai_notes.append("⚡ **Accelerating factor**: mature commercial substitutes exist, so SEAC review may be less likely to grant long derogations.")
        elif substitutability <= 0.3:
            xai_notes.append("⏳ **Delaying factor**: no equal-performance substitute yet, supporting industry requests for annex exemptions or longer transitions.")

        if opposition >= 0.6:
            xai_notes.append("📢 **Delaying factor**: industry opposition above 60% in consultation may prompt extra workshops or longer transitions.")

        if epeat_status_val >= 2:
            xai_notes.append("🏆 **Accelerating phase-out factor**: the substance is in EPEAT Silver/Gold restriction lists, so PC brands may phase it out commercially before legal deadlines.")
        
        for note in xai_notes:
            st.info(note)


# =============================================================================
# MODULE 3: PFAS Regulatory Universe
# =============================================================================
elif menu == "🔥 PFAS Regulatory Universe":
    st.header("🔥 PFAS Regulatory Universe")
    st.write(
        "EU REACH and US EPA are pursuing very large-scale PFAS controls, including the **universal PFAS restriction proposal**. "
        "This module lists key long-chain, short-chain, and emerging fluorinated substances for electronics, **each labelled with its CAS number**."
    )

    pfas_df = get_pfas_universe_df()

    # Metrics
    pf1, pf2, pf3, pf4 = st.columns(4)
    pf1.metric("PFAS substances in seed data", f"{len(pfas_df)}", "Long- and short-chain")
    pf2.metric("Legacy PFAS fully restricted", "4", "PFOA, PFOS, PFHxS, etc.")
    pf3.metric("Emerging short-chain under review", "8", "GenX, PFHxA, PFBS, etc.")
    pf4.metric("EU proposal thresholds", "25 ppb (individual) / 250 ppb (sum)", "Very low trace limits")

    st.divider()

    st.subheader("1. Carbon Chain Length vs Restriction Timeline")
    st.caption("Trend in the seed data: C8 long-chain PFAS (PFOA/PFOS) were restricted first from 2009, industry shifted to C4-C6 short-chain substitutes, and since 2023 short-chain and emerging substitutes (GenX) have also entered restriction review.")

    fig_pfas = px.scatter(
        pfas_df,
        x="carbon_chain_length",
        y="restriction_year",
        color="pfas_subclass",
        size=[14] * len(pfas_df),
        hover_name="name",
        hover_data=["cas", "eu_restriction_status", "max_concentration_ppb"],
        labels={
            "carbon_chain_length": "Perfluorinated carbon chain length (C)",
            "restriction_year": "Restriction year (in force or expected)",
            "pfas_subclass": "PFAS subclass"
        },
        title="PFAS carbon chain length vs restriction year (hover for CAS number and status)"
    )
    fig_pfas.update_traces(marker=dict(line=dict(width=1, color='DarkSlateGrey')))
    fig_pfas.update_layout(height=380)
    st.plotly_chart(fig_pfas, width="stretch")

    st.subheader("2. Common electronics PFAS overview (with CAS numbers)")
    
    # Filter by subclass
    subclasses = ["All"] + sorted(list(pfas_df["pfas_subclass"].unique()))
    selected_subclass = st.selectbox("Filter by PFAS subclass", subclasses)
    
    filtered_pfas = pfas_df if selected_subclass == "All" else pfas_df[pfas_df["pfas_subclass"] == selected_subclass]
    
    display_pfas_table = filtered_pfas[[
        "cas", "name", "carbon_chain_length", "pfas_subclass",
        "eu_restriction_status", "us_epa_status", "restriction_year", "max_concentration_ppb"
    ]].rename(columns={
        "cas": "CAS No.",
        "name": "Substance name (with CAS)",
        "carbon_chain_length": "Chain length (C)",
        "pfas_subclass": "Subclass",
        "eu_restriction_status": "EU REACH / POPs status",
        "us_epa_status": "US EPA TSCA status",
        "restriction_year": "Restriction year",
        "max_concentration_ppb": "Concentration threshold (ppb)"
    })
    
    st.dataframe(display_pfas_table, width="stretch")

    st.subheader("3. EU universal PFAS proposal: three transition tiers for electronics")
    st.markdown("""
    Three transition tiers discussed in the five-country restriction dossier (seed-data summary, not legal advice):

    | Transition | Electronics scope | Key substances (CAS No.) | Example response |
    | :--- | :--- | :--- | :--- |
    | **18-month transition**<br>(no derogation, earliest 2026/2027) | • Consumer PC anti-fingerprint / water- and stain-resistant coatings<br>• General packaging and cable-jacket surface treatments | PFHxA (CAS: 307-24-4)<br>6:2 FTOH (CAS: 647-42-7) | Stop new adoption; ask suppliers for fluorine-free silicone or bio-based coatings. |
    | **5-year derogation**<br>(specific industrial uses) | • Industrial high-temperature cable insulation<br>• Seals and gaskets in electronic switches | PTFE (CAS: 9002-84-0)<br>FKM fluoroelastomer (CAS: 64706-30-5) | Start substitute sampling; assess heat/mechanical performance margins. |
    | **12-year derogation**<br>(high-tech uses without substitutes) | • Semiconductor photoresists<br>• Server two-phase immersion cooling fluids (Fluorinert) | Short-chain perfluorosulfonic/carboxylic acids<br>FC-72 / HFE fluorinated fluids | Follow industry consultation alliances and supplier technical-difficulty reports. |
    """)


# =============================================================================
# MODULE 4: EPEAT Standards & Impact
# =============================================================================
elif menu == "🏆 EPEAT Standards & Impact":
    st.header("🏆 EPEAT Standards (Bronze/Silver/Gold) & Impact (Eco-label Horizon)")
    st.write(
        "For brands (Dell, HP, Apple, ASUS, etc.) bidding on government green-procurement contracts, **EPEAT Gold / Silver certification** is often a requirement. "
        "Voluntary eco-label restrictions often arrive **2-4 years earlier** than EU RoHS/REACH. This module explores which materials could block a Gold rating at material-selection time."
    )

    ec_df = get_epeat_criteria_df()

    st.subheader("1. EPEAT core restricted-substance criteria (IEEE 1680.1 / Criteria)")
    st.dataframe(ec_df, width="stretch")

    st.divider()

    st.subheader("2. Product BOM impact check: which EPEAT tier could this BOM reach?")
    st.caption("Loads the sample BOM, estimates the highest achievable tier, and flags possible Gold Blockers:")

    sample_bom = create_sample_bom()
    epeat_eval = epeat_scorer.evaluate_bom(sample_bom, EPEAT_CRITERIA_DB)

    ep1, ep2 = st.columns([1, 2])
    with ep1:
        st.markdown(f"""
        <div style="background-color: #f8fafc; border: 2px solid {epeat_eval['max_tier_color']}; border-radius: 10px; padding: 20px; text-align: center;">
            <h4 style="margin: 0; color: #475569;">Highest achievable tier (sample BOM)</h4>
            <h1 style="color: {epeat_eval['max_tier_color']}; margin: 10px 0; font-size: 38px;">{epeat_eval['max_achievable_tier']}</h1>
            <p style="margin: 0; color: #64748b; font-size: 13px;">Limited by the restricted substances listed below</p>
        </div>
        """, unsafe_allow_html=True)

    with ep2:
        st.markdown("#### 🚨 Materials blocking higher tiers (Tier Blockers)")
        gold_blockers = epeat_eval["tier_blockers"]["gold"]
        silver_blockers = epeat_eval["tier_blockers"]["silver"]
        bronze_blockers = epeat_eval["tier_blockers"]["bronze"]

        if gold_blockers:
            st.error(f"🥇 **Substances blocking EPEAT Gold ({len(gold_blockers)} items)**:\n" + ", ".join(gold_blockers))
        if silver_blockers:
            st.warning(f"🥈 **Substances blocking EPEAT Silver ({len(silver_blockers)} items)**:\n" + ", ".join(silver_blockers))
        if bronze_blockers:
            st.error(f"🥉 **Substances blocking EPEAT Bronze ({len(bronze_blockers)} items)**:\n" + ", ".join(bronze_blockers))
        if not gold_blockers:
            st.success("🎉 The sample BOM meets the halogen-free, fluorine-free, non-phthalate, and restricted-heavy-metal criteria in this seed dataset (EPEAT Gold in this prototype check).")

    st.info("💡 **Context**: education and government tenders in the US/EU often require EPEAT Gold, so materials on the blocker list may need replacement even if the product already meets EU RoHS.")


# =============================================================================
# MODULE 5: BOM Audit & 5-Year Simulation
# =============================================================================
elif menu == "📋 BOM Audit & 5-Year Simulation":
    st.header("📋 BOM Audit & 5-Year Regulatory-Risk Simulation (BOM Horizon Simulator)")
    st.write(
        "Import a product BOM (with CAS numbers) to audit it against current rules, "
        "and explore a **5-year horizon simulation** showing which parts may turn red between 2026 and 2030."
    )

    st.subheader("1. Import the product BOM (BOM File)")
    use_sample = st.checkbox("Load the sample laptop BOM (13 parts incl. Type-C, motherboard, fan, battery, thermal paste and coatings, all with CAS numbers)", value=True)

    if use_sample:
        df_bom = create_sample_bom()
    else:
        uploaded_file = st.file_uploader("Upload a custom BOM CSV (columns: Part_Number, Part_Name, Material, CAS_No, Concentration_wt_pct)", type=["csv"])
        if uploaded_file is not None:
            df_bom = pd.read_csv(uploaded_file)
        else:
            df_bom = create_sample_bom()

    st.dataframe(df_bom, width="stretch")

    st.divider()

    # --- SECTION A: Current compliance audit ---
    st.subheader("2. Current Compliance Audit")
    audited = audit_bom_table(df_bom, classifier)

    c1, c2, c3, c4 = st.columns(4)
    non_comp = sum(audited["Audit_Status"].str.contains("NON-COMPLIANT"))
    warn = sum(audited["Audit_Status"].str.contains("WARNING"))
    ai_risk = sum(audited["Audit_Status"].str.contains("AI PREDICTED"))
    comp = sum(audited["Audit_Status"].str.contains("COMPLIANT"))

    c1.metric("❌ Currently non-compliant", f"{non_comp} items", delta="stop use", delta_color="inverse")
    c2.metric("⚠️ Below threshold, monitoring", f"{warn} items", delta="regulatory attention")
    c3.metric("🔮 Estimated high risk", f"{ai_risk} items", delta="potential future restriction")
    c4.metric("✅ Compliant parts", f"{comp} items", delta="lower risk")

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

    # --- SECTION B: 5-year regulatory-risk simulation ---
    st.subheader("3. 🌟 5-Year Regulatory-Risk Simulation (2026-2030)")
    st.caption("Move the year slider to simulate when each part in the same BOM may turn red as consultations end and rules take effect:")

    horizon_sim = simulate_bom_horizon(df_bom, REGULATORY_LIFECYCLE_DB, predictor, classifier)
    timeline_dict = horizon_sim["timeline"]

    selected_year = st.slider(
        "Select simulation year (Simulated Year)",
        min_value=2026, max_value=2030, value=2027, step=1
    )

    year_info = timeline_dict.get(selected_year, {"green": 0, "yellow": 0, "red": 0, "details": []})
    
    col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
    col_kpi1.metric(f"Compliant parts in {selected_year}", f"{year_info['green']} items", "green")
    col_kpi2.metric(f"Parts nearing restriction in {selected_year}", f"{year_info['yellow']} items", "yellow / monitor", delta_color="off")
    col_kpi3.metric(f"Parts expected restricted in {selected_year}", f"{year_info['red']} items", "red / restricted", delta_color="inverse")

    # Stacked bar chart across 2026-2030
    sim_chart_data = []
    for y in sorted(timeline_dict.keys()):
        sim_chart_data.append({"Year": str(y), "Status": "Green (compliant)", "Count": timeline_dict[y]["green"]})
        sim_chart_data.append({"Year": str(y), "Status": "Yellow (warning)", "Count": timeline_dict[y]["yellow"]})
        sim_chart_data.append({"Year": str(y), "Status": "Red (restricted)", "Count": timeline_dict[y]["red"]})
    df_sim_chart = pd.DataFrame(sim_chart_data)

    fig_sim = px.bar(
        df_sim_chart, x="Year", y="Count", color="Status",
        title="2026-2030 BOM compliance-light trend (rising red count indicates substitution urgency)",
        color_discrete_map={"Green (compliant)": "#10b981", "Yellow (warning)": "#f59e0b", "Red (restricted)": "#ef4444"}
    )
    st.plotly_chart(fig_sim, width="stretch")

    # Critical transitions
    st.markdown(f"#### 🚨 Key Regulatory Transitions in {selected_year}")
    critical_trans = horizon_sim.get("critical_transitions", [])
    current_year_trans = [t for t in critical_trans if t.get("year") == selected_year]
    
    if current_year_trans:
        for t in current_year_trans:
            st.error(f"⚠️ **{t['year']} alert**: part substance `{t['cas']}` ({t['name']}) changes to **{t['transition']}**. Suggested action (exploratory): {t['action']}")
    else:
        st.success(f"No new red-light transitions in {selected_year}.")

    st.divider()

    # --- SECTION C: Annual procurement & R&D reference matrix export ---
    st.subheader("4. 🌟 Annual Procurement & R&D Reference Matrix")
    st.caption("Reference list generated from exploratory estimates and priorities for coursework demonstration; not a formal decision document:")

    decision_matrix = create_annual_decision_matrix(df_bom, REGULATORY_LIFECYCLE_DB, predictor, classifier)
    st.dataframe(decision_matrix, width="stretch")

    csv_matrix = decision_matrix.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        "📥 Download annual procurement & R&D reference matrix (CSV)",
        data=csv_matrix,
        file_name="ChemGuard_Annual_Procurement_Decision_Matrix.csv",
        mime="text/csv"
    )


# =============================================================================
# MODULE 6: Green Alternatives
# =============================================================================
elif menu == "🌱 Green Alternatives":
    st.header("🌱 Green Alternatives Database")
    st.write(
        "Lower-risk alternatives by substance function, with commercial maturity (TRL 8-9) and RoHS / REACH / PFAS-free positioning in the seed data. "
        "**Each alternative is labelled with its CAS number** for supplier sampling and quotation requests."
    )

    target_category = st.selectbox(
        "Select the substance category to substitute",
        [
            "Phthalate plasticizers (DEHP, DBP, BBP, etc.)",
            "Halogenated flame retardants (DecaBDE, TBBPA, HBCDD, etc.)",
            "PFAS water/oil-repellent coatings (PFOA, PFHxA, etc.)",
            "Lead solder & high-temperature solder (Lead Pb in Solder)"
        ]
    )

    if "plasticizers" in target_category:
        st.subheader("💡 Non-Phthalate Plasticizers")
        alt_data = [
            {"CAS No.": "6422-86-2", "Name": "DOTP (dioctyl terephthalate)", "Environmental advantage": "Non-phthalate, no reproductive toxicity or endocrine disruption; recognised in EU and medical-grade uses", "Model risk score": "12 / 100", "Commercial maturity": "Mature commercial first choice (TRL 9)", "Price comparison": "Comparable to DEHP (within +3%)"},
            {"CAS No.": "166412-78-8", "Name": "DINCH (diisononyl cyclohexane-1,2-dicarboxylate)", "Environmental advantage": "Food-contact and toy-grade plasticizer with good low-temperature impact resistance", "Model risk score": "15 / 100", "Commercial maturity": "Mature commercial (TRL 9)", "Price comparison": "Slightly higher (+10% to 15%)"},
            {"CAS No.": "77-90-7", "Name": "ATBC (acetyl tributyl citrate)", "Environmental advantage": "Bio-based, fully biodegradable, very low toxicity", "Model risk score": "8 / 100", "Commercial maturity": "Specialty mature (TRL 8)", "Price comparison": "Premium specialty (+25%)"}
        ]
        st.dataframe(pd.DataFrame(alt_data), width="stretch")

    elif "flame retardants" in target_category:
        st.subheader("💡 Halogen-Free Flame Retardants")
        alt_data = [
            {"CAS No.": "225789-38-8", "Name": "AlPi (aluminium diethylphosphinate)", "Environmental advantage": "Halogen-free flame-retardant option with high thermal stability for lead-free reflow", "Model risk score": "18 / 100", "Commercial maturity": "Electronics mainstream (TRL 9)", "Price comparison": "In mainstream mass production"},
            {"CAS No.": "68333-79-9", "Name": "APP (ammonium polyphosphate)", "Environmental advantage": "Intumescent halogen-free flame retardant; low smoke, no toxic gas release", "Model risk score": "10 / 100", "Commercial maturity": "Mature commercial (TRL 9)", "Price comparison": "Cost-effective"},
            {"CAS No.": "21645-51-2", "Name": "ATH (aluminium hydroxide)", "Environmental advantage": "Mineral-based flame retardant; releases water on heating for cooling", "Model risk score": "5 / 100", "Commercial maturity": "Very large-scale commercial (TRL 9)", "Price comparison": "Strong cost advantage"}
        ]
        st.dataframe(pd.DataFrame(alt_data), width="stretch")

    elif "PFAS" in target_category:
        st.subheader("💡 Non-PFAS Water/Oil Repellents")
        alt_data = [
            {"CAS No.": "Polymer Mixture", "Name": "Silicone-based low-surface-energy coating", "Environmental advantage": "Zero fluorine, no forever-chemical residue, excellent hydrophobicity", "Model risk score": "18 / 100", "Commercial maturity": "Mainstream alternative (TRL 8)", "Price comparison": "Affordable; works on most coating lines"},
            {"CAS No.": "Proprietary Resin", "Name": "Hydrocarbon-based polymer nano-coating", "Environmental advantage": "Biodegradable, non-bioaccumulative, meets strict EPEAT Gold criteria", "Model risk score": "15 / 100", "Commercial maturity": "Emerging commercial (TRL 8)", "Price comparison": "Slightly higher (+10%)"}
        ]
        st.dataframe(pd.DataFrame(alt_data), width="stretch")

    else:
        st.subheader("💡 Lead-Free Solder Alloys")
        alt_data = [
            {"CAS No.": "7440-31-5 (Sn)", "Name": "SAC305 (Sn96.5 Ag3.0 Cu0.5)", "Environmental advantage": "Global lead-free electronics assembly baseline, melting point about 217°C, RoHS compliant", "Model risk score": "5 / 100", "Commercial maturity": "Global industry standard (TRL 9)", "Price comparison": "Standard baseline"},
            {"CAS No.": "7440-69-9 (Bi)", "Name": "Sn-Bi low-temperature eutectic solder (Sn42 Bi58)", "Environmental advantage": "Melting point only 138°C, about 40% lower reflow energy, RoHS compliant", "Model risk score": "8 / 100", "Commercial maturity": "In mass production at laptop makers (TRL 9)", "Price comparison": "Energy savings offset material cost"}
        ]
        st.dataframe(pd.DataFrame(alt_data), width="stretch")


# =============================================================================
# MODULE 7: Model Features & Architecture
# =============================================================================
elif menu == "📊 Model Features & Architecture":
    st.header("📊 Model Architecture, Feature Importance & Technical Notes (Technical Architecture & XAI)")
    st.write(
        "Shows the ChemGuard-AI 2.0 two-model architecture: **molecular physicochemical features (QSAR)** plus **regulatory lifecycle features (Lifecycle Dynamics)**, "
        "with the system architecture diagram and unit-test summary from the coursework prototype."
    )

    t1, t2 = st.columns(2)

    with t1:
        st.subheader("1. Feature importance of the two models")
        
        tab_a, tab_b = st.tabs(["Regulatory timeline model (lifecycle)", "Molecular risk model (QSAR)"])
        
        with tab_a:
            lc_importance = predictor.feature_importance
            if lc_importance:
                df_imp_lc = pd.DataFrame([
                    {"Feature": k, "Importance": v} for k, v in lc_importance.items()
                ]).sort_values(by="Importance", ascending=True)
                fig_lc = px.bar(
                    df_imp_lc, x="Importance", y="Feature", orientation="h",
                    title="Gradient Boosting: regulatory lifecycle feature importance",
                    color="Importance", color_continuous_scale="Purples"
                )
                st.plotly_chart(fig_lc, width="stretch")
                st.caption("Note: current stage, substitutability, and EPEAT status are the top three drivers in this seed-data model.")
            else:
                st.info("Model loading...")
                
        with tab_b:
            qsar_importance = classifier.feature_importance
            if qsar_importance:
                df_imp_qsar = pd.DataFrame([
                    {"Feature": k, "Importance": v} for k, v in qsar_importance.items()
                ]).sort_values(by="Importance", ascending=True)
                fig_qsar = px.bar(
                    df_imp_qsar, x="Importance", y="Feature", orientation="h",
                    title="Random Forest: molecular feature importance",
                    color="Importance", color_continuous_scale="Viridis"
                )
                st.plotly_chart(fig_qsar, width="stretch")
                st.caption("Note: fluorine count (NumFluorine) and total halogen count (NumHalogens) are core indicators for PFAS and halogenated flame retardants in this model.")

    with t2:
        st.subheader("2. End-to-end system architecture diagram")
        st.markdown("""
        ```mermaid
        flowchart TD
            subgraph DataLayer["Data & intelligence layer"]
                D1[(ECHA / EPA consultation seed data)]
                D2[(RoHS exemption history)]
                D3[(EPEAT Gold/Silver criteria)]
                D4[(PFAS list with CAS numbers)]
            end

            subgraph MLEngine["Two-model ML engine"]
                M1[RDKit feature extraction] --> ML1[Random Forest molecular risk classification]
                D1 & D2 & D3 --> FE[Lifecycle feature engineering]
                FE --> ML2[GBDT & RF time-to-restriction estimate]
                D3 --> M3[EPEAT tier impact scorer]
            end

            subgraph ActionLayer["Exploratory output layer"]
                ML2 --> R1[Estimated years to restriction]
                ML2 --> R2[Annual procurement & R&D reference matrix]
                M3 --> R3[EPEAT Gold blocker check]
                ML1 & ML2 --> R4[Product BOM 5-year simulation]
            end

            DataLayer --> MLEngine --> ActionLayer
        ```
        """)
        st.success("This prototype includes 9 unit tests (feature extraction, classifier, timeline estimate, EPEAT scoring, and BOM simulation).")
