# -*- coding: utf-8 -*-
"""
ChemGuard-AI 2.0 BOM (Bill of Materials) & FMD Compliance Audit Scanner
Enhanced with Multi-Year Regulatory Horizon Simulation

功能說明：
  - 產生電子產品 BOM 範例資料（含 CAS 編號與物質名稱）
  - 逐行審計 BOM 物料，依 RoHS/REACH/PFAS 法規與 AI 預測分類風險
  - 多年度法規地平線模擬（Horizon Simulation）：預測各物質未來數年的合規狀態變化
  - 年度策略決策矩陣（Annual Decision Matrix）：為採購端與研發端提供行動建議
"""
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

import pandas as pd
import datetime
try:
    from chem_guard.data_manager import SEED_CHEMICALS, REGULATORY_LIFECYCLE_DB
    from chem_guard.ml_engine import RegulatoryRiskClassifier, TimeToRestrictionPredictor, extract_molecular_features
except ImportError:
    from data_manager import SEED_CHEMICALS, REGULATORY_LIFECYCLE_DB
    from ml_engine import RegulatoryRiskClassifier, TimeToRestrictionPredictor, extract_molecular_features


# ============================================================================
# 1. 產生範例 BOM 資料表
# ============================================================================

def create_sample_bom() -> pd.DataFrame:
    """
    Generate a realistic electronics BOM for testing and demonstration.

    產生一張模擬筆記型電腦的 BOM 資料表（12–15 筆），涵蓋：
      - RoHS 限用物質（如 Lead、DEHP）
      - REACH SVHC 高關注物質（如 TBBPA、D5、BPA）
      - PFAS 新興管制物質（如 PFOA、GenX/HFPO-DA、PFHxA、PFBS）
      - 安全替代材料（如 DOTP、Tin、Copper）
      - 中短鏈氯化石蠟（如 SCCP）

    每筆記錄的 Substance_Name 欄位皆包含 CAS 編號，方便追溯。
    """
    sample_data = [
        # --- 既有零件 (Existing Parts) ---
        {
            "Part_Number": "CONN-001",
            "Part_Name": "Type-C Cable Jacket",
            "Supplier": "Foxconn",
            "Material": "PVC Sheath",
            "CAS_No": "117-81-7",
            "Substance_Name": "DEHP (CAS: 117-81-7)",
            "Concentration_wt_pct": 0.25,
        },
        {
            "Part_Number": "CONN-001",
            "Part_Name": "Type-C Cable Jacket",
            "Supplier": "Foxconn",
            "Material": "PVC Sheath",
            "CAS_No": "6422-86-2",
            "Substance_Name": "DOTP (CAS: 6422-86-2)",
            "Concentration_wt_pct": 15.0,
        },
        {
            "Part_Number": "PCB-MAIN-901",
            "Part_Name": "Mainboard Substrate",
            "Supplier": "Unimicron",
            "Material": "FR-4 Laminate",
            "CAS_No": "79-94-7",
            "Substance_Name": "TBBPA (CAS: 79-94-7)",
            "Concentration_wt_pct": 0.08,
        },
        {
            "Part_Number": "PCB-MAIN-901",
            "Part_Name": "Mainboard Solder",
            "Supplier": "Unimicron",
            "Material": "SAC305",
            "CAS_No": "7440-31-5",
            "Substance_Name": "Tin (CAS: 7440-31-5)",
            "Concentration_wt_pct": 96.5,
        },
        {
            "Part_Number": "PCB-MAIN-901",
            "Part_Name": "Legacy Solder Point",
            "Supplier": "Vendor-B",
            "Material": "Sn-Pb Solder",
            "CAS_No": "7439-92-1",
            "Substance_Name": "Lead (CAS: 7439-92-1)",
            "Concentration_wt_pct": 0.35,
        },
        {
            "Part_Number": "CHASSIS-04",
            "Part_Name": "Laptop Top Cover",
            "Supplier": "Catcher",
            "Material": "Al-Mg Alloy",
            "CAS_No": "7440-50-8",
            "Substance_Name": "Copper (CAS: 7440-50-8)",
            "Concentration_wt_pct": 0.02,
        },
        {
            "Part_Number": "BATT-5000",
            "Part_Name": "Li-ion Battery Gasket",
            "Supplier": "Simplo",
            "Material": "Fluoroelastomer",
            "CAS_No": "335-67-1",
            "Substance_Name": "PFOA (CAS: 335-67-1)",
            "Concentration_wt_pct": 0.05,
        },
        {
            "Part_Number": "FAN-COOL-02",
            "Part_Name": "Cooling Fan Lubricant",
            "Supplier": "Delta",
            "Material": "Silicone Grease",
            "CAS_No": "541-02-6",
            "Substance_Name": "D5 Siloxane (CAS: 541-02-6)",
            "Concentration_wt_pct": 0.15,
        },

        # --- 新增零件 (New Parts for v2.0) ---
        {
            "Part_Number": "COAT-WP-03",
            "Part_Name": "Waterproof Coating",
            "Supplier": "3M Taiwan",
            "Material": "Fluoropolymer Coating",
            "CAS_No": "13252-13-6",
            "Substance_Name": "GenX / HFPO-DA (CAS: 13252-13-6)",
            "Concentration_wt_pct": 0.003,
        },
        {
            "Part_Number": "KB-MEM-07",
            "Part_Name": "Keyboard Membrane",
            "Supplier": "Chicony",
            "Material": "Chlorinated Paraffin Film",
            "CAS_No": "85535-84-8",
            "Substance_Name": "SCCP (CAS: 85535-84-8)",
            "Concentration_wt_pct": 0.12,
        },
        {
            "Part_Number": "DISP-AF-11",
            "Part_Name": "Display Anti-Fingerprint Coating",
            "Supplier": "AU Optronics",
            "Material": "AF Nano Coating",
            "CAS_No": "307-24-4",
            "Substance_Name": "PFHxA (CAS: 307-24-4)",
            "Concentration_wt_pct": 0.008,
        },
        {
            "Part_Number": "THERM-05",
            "Part_Name": "Thermal Paste",
            "Supplier": "Cooler Master",
            "Material": "Silicone Thermal Compound",
            "CAS_No": "80-05-7",
            "Substance_Name": "BPA (CAS: 80-05-7)",
            "Concentration_wt_pct": 0.05,
        },
        {
            "Part_Number": "PCB-COAT-12",
            "Part_Name": "PCB Conformal Coating",
            "Supplier": "Henkel",
            "Material": "Fluorinated Acrylic Coating",
            "CAS_No": "375-73-5",
            "Substance_Name": "PFBS (CAS: 375-73-5)",
            "Concentration_wt_pct": 0.002,
        },
    ]
    return pd.DataFrame(sample_data)


# ============================================================================
# 2. BOM 合規審計（逐行審查）
# ============================================================================

def audit_bom_table(bom_df: pd.DataFrame, classifier: RegulatoryRiskClassifier) -> pd.DataFrame:
    """
    Audit each line in BOM against known regulations and ML predictive risk.

    審計邏輯：
      1. 比對 SEED_CHEMICALS 資料庫，取得法規狀態與 SMILES
      2. 以 RegulatoryRiskClassifier 進行 AI 風險預測
      3. 依 RoHS/REACH 門檻值（一般 0.1 wt%、鎘 0.01 wt%）判定合規狀態
      4. 回傳含 CAS 編號的完整審計結果 DataFrame
    """
    db_lookup = {item["cas"]: item for item in SEED_CHEMICALS}

    results = []
    for _, row in bom_df.iterrows():
        cas = str(row.get("CAS_No", "")).strip()
        wt = float(row.get("Concentration_wt_pct", 0.0))

        # --- 比對已知法規資料庫 ---
        if cas in db_lookup:
            known_item = db_lookup[cas]
            is_known_restricted = known_item["is_restricted"] == 1
            reg_desc = known_item["regulation"]
            smiles = known_item["smiles"]
        else:
            is_known_restricted = False
            reg_desc = "Not in seed DB (Screened by AI)"
            smiles = ""

        # --- AI 預測風險分數 ---
        if smiles:
            pred = classifier.predict_substance(smiles)
            ml_risk_score = round(pred["risk_score"] * 100, 1)
            ml_risk_level = pred["risk_level"]
        else:
            ml_risk_score = 50.0
            ml_risk_level = "Unknown (No SMILES)"

        # --- 門檻合規判定 ---
        # REACH SVHC / RoHS 一般門檻 0.1 wt% (1000 ppm)；鎘 (Cd) 為 0.01 wt%
        threshold = 0.01 if cas == "7440-43-9" else 0.1
        if is_known_restricted and wt >= threshold:
            audit_status = "NON-COMPLIANT (above threshold)"
            status_color = "red"
        elif is_known_restricted and wt < threshold:
            audit_status = "WARNING (below threshold, regulatory risk remains)"
            status_color = "orange"
        elif ml_risk_score >= 70:
            audit_status = "AI PREDICTED HIGH RISK (potential future restriction)"
            status_color = "purple"
        else:
            audit_status = "COMPLIANT (meets green criteria)"
            status_color = "green"

        # --- 確保 Substance_Name 包含 CAS 編號 ---
        substance_name = str(row.get("Substance_Name", ""))
        if cas and f"CAS: {cas}" not in substance_name:
            substance_name = f"{substance_name} (CAS: {cas})"

        results.append({
            "Part_Number": row.get("Part_Number"),
            "Part_Name": row.get("Part_Name"),
            "Supplier": row.get("Supplier"),
            "CAS_No": cas,
            "Substance_Name": substance_name,
            "Concentration_wt_pct": wt,
            "Regulatory_Status": reg_desc,
            "AI_Risk_Score": ml_risk_score,
            "Audit_Status": audit_status,
            "Status_Color": status_color,
        })

    return pd.DataFrame(results)


# ============================================================================
# 3. 多年度法規地平線模擬 (Multi-Year Regulatory Horizon Simulation)
# ============================================================================

def simulate_bom_horizon(
    bom_df: pd.DataFrame,
    lifecycle_db: dict,
    predictor: TimeToRestrictionPredictor,
    classifier: RegulatoryRiskClassifier,
    target_years: list = None,
) -> dict:
    """
    Simulate how a BOM's compliance status changes over multiple future years.

    多年度法規地平線模擬：
      對 BOM 中每項物質，依 REGULATORY_LIFECYCLE_DB 與 TimeToRestrictionPredictor
      推算其在各目標年度的合規狀態（綠 / 黃 / 紅），並追蹤狀態轉變與預算警示。

    Parameters
    ----------
    bom_df : pd.DataFrame
        BOM 資料表（需含 CAS_No、Substance_Name、Concentration_wt_pct）
    lifecycle_db : dict
        法規生命週期資料庫（REGULATORY_LIFECYCLE_DB），鍵為 CAS 編號
    predictor : TimeToRestrictionPredictor
        預估限用時間的 ML 預測器
    classifier : RegulatoryRiskClassifier
        法規風險分類器
    target_years : list, optional
        模擬目標年度清單，預設 [2026, 2027, 2028, 2029, 2030]

    Returns
    -------
    dict
        {
            "timeline": {
                2026: {"green": N, "yellow": N, "red": N, "details": [...]},
                ...
            },
            "critical_transitions": [...],
            "budget_alerts": [...]
        }
    """
    if target_years is None:
        target_years = [2026, 2027, 2028, 2029, 2030]

    current_year = datetime.datetime.now().year
    db_lookup = {item["cas"]: item for item in SEED_CHEMICALS}

    # --- 為每項物質建立基線狀態與預估限用年 ---
    substance_records = []
    seen_cas = set()
    for _, row in bom_df.iterrows():
        cas = str(row.get("CAS_No", "")).strip()
        if not cas or cas in seen_cas:
            continue
        seen_cas.add(cas)

        substance_name = str(row.get("Substance_Name", ""))
        if cas and f"CAS: {cas}" not in substance_name:
            substance_name = f"{substance_name} (CAS: {cas})"

        # 從 lifecycle_db 查詢法規階段與預估限用年
        lifecycle_info = lifecycle_db.get(cas, {})
        current_stage = lifecycle_info.get("current_stage", "unknown")
        expected_restriction_year = lifecycle_info.get("expected_restriction_year", None)

        # 若 lifecycle_db 無資料，以 ML 預測器補充
        if expected_restriction_year is None:
            smiles = db_lookup.get(cas, {}).get("smiles", "")
            try:
                pred_result = predictor.predict(lifecycle_info, smiles=smiles)
                predicted_years = pred_result.get("years_estimate", None)
                if predicted_years is not None:
                    expected_restriction_year = current_year + int(round(predicted_years))
            except Exception:
                pass

            # 若仍無法預測，依 classifier 風險分數推算
            if expected_restriction_year is None:
                smiles = db_lookup.get(cas, {}).get("smiles", "")
                if smiles:
                    try:
                        risk_pred = classifier.predict_substance(smiles)
                        risk_score = risk_pred["risk_score"]
                        if risk_score >= 0.70:
                            expected_restriction_year = current_year + 2
                        elif risk_score >= 0.40:
                            expected_restriction_year = current_year + 5
                        # else: 低風險，不設預估限用年
                    except Exception:
                        pass

        # 判斷目前是否已為已限用物質
        is_restricted = db_lookup.get(cas, {}).get("is_restricted", 0) == 1

        substance_records.append({
            "cas": cas,
            "name": substance_name,
            "current_stage": current_stage,
            "expected_restriction_year": expected_restriction_year,
            "is_restricted": is_restricted,
        })

    # --- 逐年模擬合規狀態 ---
    timeline = {}
    # 追蹤每項物質的前一年狀態，用於偵測轉變
    prev_status = {}

    critical_transitions = []
    budget_alerts = []

    for year in sorted(target_years):
        year_details = []
        counts = {"green": 0, "yellow": 0, "red": 0}

        for rec in substance_records:
            cas = rec["cas"]
            name = rec["name"]
            exp_year = rec["expected_restriction_year"]
            is_restricted = rec["is_restricted"]

            # --- 判定該年度的合規狀態 ---
            if is_restricted and year >= current_year:
                # 已被限用的物質在所有目標年度皆為紅燈
                status = "red"
            elif exp_year is not None:
                years_until = exp_year - year
                if years_until <= 0:
                    # 預估限用年已過或正好到達 → 紅燈
                    status = "red"
                elif years_until <= 2:
                    # 距限用 ≤2 年 → 黃燈（警示）
                    status = "yellow"
                else:
                    status = "green"
            else:
                # 無限用時間預估 → 綠燈
                status = "green"

            counts[status] += 1
            year_details.append({
                "cas": cas,
                "name": name,
                "status": status,
                "expected_restriction_year": exp_year,
            })

            # --- 追蹤狀態轉變 ---
            prev = prev_status.get(cas, None)
            if prev is not None and prev != status:
                transition_label = f"{prev}→{status}"
                # 建議行動
                if status == "red":
                    action = "Start substitute-material qualification immediately; notify supply chain to phase out"
                elif status == "yellow":
                    action = "Start substitute evaluation; include in next-quarter procurement planning"
                else:
                    action = "Keep monitoring regulatory developments"

                critical_transitions.append({
                    "year": year,
                    "cas": cas,
                    "name": name,
                    "transition": transition_label,
                    "action": action,
                })

            prev_status[cas] = status

        timeline[year] = {
            "green": counts["green"],
            "yellow": counts["yellow"],
            "red": counts["red"],
            "details": year_details,
        }

        # --- 預算警示：該年度有 ≥2 個物質轉變為黃或紅 ---
        transitions_this_year = [
            t for t in critical_transitions if t["year"] == year
        ]
        escalations = [
            t for t in transitions_this_year
            if t["transition"].endswith("red") or t["transition"].endswith("yellow")
        ]
        if len(escalations) >= 2:
            budget_alerts.append({
                "year": year,
                "affected_parts": len(escalations),
                "estimated_impact": "Budget needed for substitute qualification",
            })
        elif len(escalations) == 1:
            budget_alerts.append({
                "year": year,
                "affected_parts": 1,
                "estimated_impact": "Consider reserving a small qualification budget",
            })

    return {
        "timeline": timeline,
        "critical_transitions": critical_transitions,
        "budget_alerts": budget_alerts,
    }


# ============================================================================
# 4. 年度策略決策矩陣 (Annual Strategic Decision Matrix)
# ============================================================================

def create_annual_decision_matrix(
    bom_df: pd.DataFrame,
    lifecycle_db: dict,
    predictor: TimeToRestrictionPredictor,
    classifier: RegulatoryRiskClassifier,
) -> pd.DataFrame:
    """
    Generate annual strategic decision matrix for procurement & R&D.

    年度策略決策矩陣：
      結合法規生命週期資料庫、ML 預測器與風險分類器，為 BOM 中每項物質產生
      採購端建議與研發端建議，並以優先度分級（1 = 最緊急，4 = 例行監控）。

    Returns
    -------
    pd.DataFrame
        含以下欄位：
        - CAS_No：化學物質 CAS 編號
        - Substance_Name：物質名稱（含 CAS）
        - Part_Number：零件編號
        - Current_Stage：法規階段
        - Years_Estimate：預估剩餘年限
        - Risk_Level：風險等級
        - Procurement_Action：採購端建議
        - RD_Action：研發端建議
        - Priority：優先度 (1–4)
    """
    current_year = datetime.datetime.now().year
    db_lookup = {item["cas"]: item for item in SEED_CHEMICALS}

    rows = []
    seen_cas_part = set()

    for _, row in bom_df.iterrows():
        cas = str(row.get("CAS_No", "")).strip()
        part_number = str(row.get("Part_Number", ""))
        key = f"{cas}|{part_number}"
        if key in seen_cas_part:
            continue
        seen_cas_part.add(key)

        substance_name = str(row.get("Substance_Name", ""))
        if cas and f"CAS: {cas}" not in substance_name:
            substance_name = f"{substance_name} (CAS: {cas})"

        # --- 法規階段與預估年限 ---
        lifecycle_info = lifecycle_db.get(cas, {})
        current_stage = lifecycle_info.get("current_stage", "unknown")
        expected_restriction_year = lifecycle_info.get("expected_restriction_year", None)

        # 以 ML 預測器補充
        if expected_restriction_year is None:
            smiles = db_lookup.get(cas, {}).get("smiles", "")
            try:
                pred_result = predictor.predict(lifecycle_info, smiles=smiles)
                predicted_years = pred_result.get("years_estimate", None)
                if predicted_years is not None:
                    expected_restriction_year = current_year + int(round(predicted_years))
            except Exception:
                pass

        # 計算預估剩餘年限
        if expected_restriction_year is not None:
            years_estimate = max(0, expected_restriction_year - current_year)
        else:
            years_estimate = None

        # --- AI 風險等級 ---
        smiles = db_lookup.get(cas, {}).get("smiles", "")
        is_restricted = db_lookup.get(cas, {}).get("is_restricted", 0) == 1
        if smiles:
            try:
                risk_pred = classifier.predict_substance(smiles)
                risk_score = risk_pred["risk_score"]
            except Exception:
                risk_score = 0.5
        else:
            risk_score = 0.5

        # --- 風險分級與建議 ---
        if is_restricted or (years_estimate is not None and years_estimate <= 0):
            risk_level = "🔴 Restricted"
            procurement_action = "Stop purchasing; switch to a compliant substitute"
            rd_action = "Urgently start substitute qualification and reliability testing"
            priority = 1
        elif (years_estimate is not None and years_estimate <= 2) or risk_score >= 0.70:
            risk_level = "🟠 High risk"
            procurement_action = "Start alternate-supplier evaluation; prepare a switch plan"
            rd_action = "Accelerate substitute R&D validation and test reporting"
            priority = 2
        elif (years_estimate is not None and years_estimate <= 5) or risk_score >= 0.40:
            risk_level = "🟡 Medium risk"
            procurement_action = "Monitor regulation; review inventory strategy"
            rd_action = "Add to R&D substitution roadmap; start feasibility assessment"
            priority = 3
        else:
            risk_level = "🟢 Low risk"
            procurement_action = "Keep current supply chain; routine compliance checks"
            rd_action = "Follow regulatory announcements; no immediate action"
            priority = 4

        # 顯示預估年限（若無資料則標示 N/A）
        years_display = f"{years_estimate} years" if years_estimate is not None else "N/A (keep monitoring)"

        rows.append({
            "CAS_No": cas,
            "Substance_Name": substance_name,
            "Part_Number": part_number,
            "Current_Stage": current_stage,
            "Years_Estimate": years_display,
            "Risk_Level": risk_level,
            "Procurement_Action": procurement_action,
            "RD_Action": rd_action,
            "Priority": priority,
        })

    result_df = pd.DataFrame(rows)
    # 依優先度排序（1 = 最緊急）
    result_df = result_df.sort_values("Priority", ascending=True).reset_index(drop=True)
    return result_df
