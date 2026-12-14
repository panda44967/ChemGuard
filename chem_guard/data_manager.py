# -*- coding: utf-8 -*-
"""
ChemGuard-AI 2.0: Electronics Chemical Regulatory Lifecycle Prediction
                   & Procurement Decision Platform

核心資料模組 — 包含：
  • SEED_CHEMICALS          : 種子化學物質清單（~55 筆），含 CAS 編號
  • REGULATORY_LIFECYCLE_DB : 法規生命週期資料庫（30+ 筆），用於 ML 訓練
  • EPEAT_CRITERIA_DB       : EPEAT 綠色電子認證標準
  • PFAS_UNIVERSE_DB        : PFAS 全氟/多氟化合物專題資料庫
  • Helper functions        : DataFrame 轉換與顯示輔助函式
"""

import pandas as pd
from typing import Optional

# =============================================================================
# 1. SEED_CHEMICALS — 種子化學物質清單
#    每筆皆包含 CAS 編號，並在 name 欄位中重複標示 CAS 以利快速辨識
# =============================================================================
SEED_CHEMICALS = [
    # -------------------------------------------------------------------------
    # 受限/高關注物質 — RoHS / REACH SVHC / POPs / PFAS
    # -------------------------------------------------------------------------
    # === 鄰苯二甲酸酯類（Phthalate Plasticizers） ===
    {"cas": "117-81-7", "name": "Bis(2-ethylhexyl) phthalate / DEHP (CAS: 117-81-7)",
     "smiles": "CCCCC(CC)COC(=O)C1=CC=CC=C1C(=O)OCC(CC)CCCC",
     "category": "Plasticizer", "is_restricted": 1,
     "regulation": "RoHS & REACH SVHC (ED/Reprotoxic)"},

    {"cas": "84-74-2", "name": "Dibutyl phthalate / DBP (CAS: 84-74-2)",
     "smiles": "CCCCOC(=O)C1=CC=CC=C1C(=O)OCCCC",
     "category": "Plasticizer", "is_restricted": 1,
     "regulation": "RoHS & REACH SVHC (Reprotoxic)"},

    {"cas": "85-68-7", "name": "Benzyl butyl phthalate / BBP (CAS: 85-68-7)",
     "smiles": "CCCCOC(=O)C1=CC=CC=C1C(=O)OCC2=CC=CC=C2",
     "category": "Plasticizer", "is_restricted": 1,
     "regulation": "RoHS & REACH SVHC (Reprotoxic)"},

    {"cas": "84-69-5", "name": "Diisobutyl phthalate / DIBP (CAS: 84-69-5)",
     "smiles": "CC(C)COC(=O)c1ccccc1C(=O)OCC(C)C",
     "category": "Plasticizer", "is_restricted": 1,
     "regulation": "RoHS & REACH SVHC"},

    {"cas": "131-18-0", "name": "Dipentyl phthalate / DPP (CAS: 131-18-0)",
     "smiles": "CCCCCOC(=O)C1=CC=CC=C1C(=O)OCCCCC",
     "category": "Plasticizer", "is_restricted": 1,
     "regulation": "REACH SVHC (Reprotoxic)"},

    {"cas": "84-75-3", "name": "Dihexyl phthalate / DnHP (CAS: 84-75-3)",
     "smiles": "CCCCCCOC(=O)c1ccccc1C(=O)OCCCCCC",
     "category": "Plasticizer", "is_restricted": 1,
     "regulation": "REACH SVHC (Reprotoxic)"},

    # === 溴系阻燃劑（Brominated Flame Retardants） ===
    {"cas": "1163-19-5", "name": "Decabromodiphenyl ether / DecaBDE (CAS: 1163-19-5)",
     "smiles": "Brc1c(Br)c(Br)c(Oc2c(Br)c(Br)c(Br)c(Br)c2Br)c(Br)c1Br",
     "category": "Flame Retardant", "is_restricted": 1,
     "regulation": "RoHS & POPs (PBT/vPvB)"},

    {"cas": "32534-81-9", "name": "Pentabromodiphenyl ether / PentaBDE (CAS: 32534-81-9)",
     "smiles": "Brc1cc(Oc2ccc(Br)c(Br)c2)c(Br)cc1Br",
     "category": "Flame Retardant", "is_restricted": 1,
     "regulation": "RoHS & POPs"},

    {"cas": "25637-99-4", "name": "Hexabromocyclododecane / HBCDD (CAS: 25637-99-4)",
     "smiles": "BrC1CC(Br)CC(Br)CC(Br)CC(Br)CC1Br",
     "category": "Flame Retardant", "is_restricted": 1,
     "regulation": "REACH SVHC & POPs (PBT)"},

    {"cas": "79-94-7", "name": "Tetrabromobisphenol A / TBBPA (CAS: 79-94-7)",
     "smiles": "CC(C)(c1cc(Br)c(O)c(Br)c1)c2cc(Br)c(O)c(Br)c2",
     "category": "Flame Retardant", "is_restricted": 1,
     "regulation": "REACH SVHC (ED/Carcinogenic)"},

    # === 有機磷系阻燃劑（Organophosphorus Flame Retardants） ===
    {"cas": "1330-78-5", "name": "Tricresyl phosphate / TCP (CAS: 1330-78-5)",
     "smiles": "Cc1ccccc1OP(=O)(Oc2ccccc2C)Oc3ccccc3C",
     "category": "Flame Retardant", "is_restricted": 1,
     "regulation": "REACH SVHC Candidate (Reprotoxic)"},

    {"cas": "115-86-6", "name": "Triphenyl phosphate / TPhP (CAS: 115-86-6)",
     "smiles": "O=P(Oc1ccccc1)(Oc2ccccc2)Oc3ccccc3",
     "category": "Flame Retardant", "is_restricted": 1,
     "regulation": "REACH SVHC Candidate (ED)"},

    # === PFAS — 全氟/多氟烷基化合物（Per- and Polyfluoroalkyl Substances） ===
    {"cas": "335-67-1", "name": "Perfluorooctanoic acid / PFOA (CAS: 335-67-1)",
     "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "POPs & PFAS Restricted (EU 2020)"},

    {"cas": "1763-23-1", "name": "Perfluorooctane sulfonic acid / PFOS (CAS: 1763-23-1)",
     "smiles": "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "POPs & PFAS Restricted (Stockholm 2009)"},

    {"cas": "3825-26-1", "name": "Ammonium perfluorooctanoate / APFO (CAS: 3825-26-1)",
     "smiles": "[NH4+].[O-]C(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "REACH SVHC & PFAS"},

    {"cas": "375-95-1", "name": "Perfluorononanoic acid / PFNA (CAS: 375-95-1)",
     "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "REACH SVHC & PFAS"},

    {"cas": "335-76-2", "name": "Perfluorodecanoic acid / PFDA (CAS: 335-76-2)",
     "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "REACH SVHC & PFAS"},

    {"cas": "355-46-4", "name": "Perfluorohexane sulfonic acid / PFHxS (CAS: 355-46-4)",
     "smiles": "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "REACH SVHC & POPs (2022 listing)"},

    # --- 新增 PFAS 物質 ---
    {"cas": "13252-13-6", "name": "HFPO-DA / GenX (CAS: 13252-13-6)",
     "smiles": "OC(=O)C(F)(F)OC(F)(F)C(F)(F)OC(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "REACH SVHC 2019 & EU Universal PFAS Restriction Proposal"},

    {"cas": "375-73-5", "name": "Perfluorobutane sulfonic acid / PFBS (CAS: 375-73-5)",
     "smiles": "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "REACH SVHC Candidate (2020)"},

    {"cas": "307-24-4", "name": "Perfluorohexanoic acid / PFHxA (CAS: 307-24-4)",
     "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "EU Restriction Proposal (2023, short-chain PFAS)"},

    {"cas": "647-42-7", "name": "6:2 Fluorotelomer alcohol / 6:2 FTOH (CAS: 647-42-7)",
     "smiles": "OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "PFAS Precursor — EU Universal Restriction Scope"},

    {"cas": "678-39-7", "name": "8:2 Fluorotelomer alcohol / 8:2 FTOH (CAS: 678-39-7)",
     "smiles": "OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "PFAS Precursor — Degrades to PFOA"},

    {"cas": "919005-14-4", "name": "ADONA (CAS: 919005-14-4)",
     "smiles": "OC(=O)C(F)(F)OC(F)(F)C(F)(F)OC(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "PFOA Replacement — Under EU Review"},

    {"cas": "2058-94-8", "name": "Perfluoroundecanoic acid / PFUnDA (CAS: 2058-94-8)",
     "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "REACH SVHC & PFAS (C11 PFCA)"},

    {"cas": "307-55-1", "name": "Perfluorododecanoic acid / PFDoDA (CAS: 307-55-1)",
     "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "REACH SVHC & PFAS (C12 PFCA)"},

    {"cas": "72629-94-8", "name": "Perfluorotridecanoic acid / PFTrDA (CAS: 72629-94-8)",
     "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "REACH SVHC & PFAS (C13 PFCA)"},

    {"cas": "376-06-7", "name": "Perfluorotetradecanoic acid / PFTeDA (CAS: 376-06-7)",
     "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "REACH SVHC & PFAS (C14 PFCA)"},

    {"cas": "375-22-4", "name": "Perfluorobutanoic acid / PFBA (CAS: 375-22-4)",
     "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "Short-chain PFAS — EU Universal Restriction Scope"},

    {"cas": "2706-90-3", "name": "Perfluoropentanoic acid / PFPeA (CAS: 2706-90-3)",
     "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
     "category": "Surfactant/PFAS", "is_restricted": 1,
     "regulation": "Short-chain PFAS — EU Universal Restriction Scope"},

    # === 重金屬（Heavy Metals） ===
    {"cas": "7439-92-1", "name": "Lead / Pb (CAS: 7439-92-1)",
     "smiles": "[Pb]",
     "category": "Solder/Alloy", "is_restricted": 1,
     "regulation": "RoHS Restricted (<0.1 wt%)"},

    {"cas": "7440-43-9", "name": "Cadmium / Cd (CAS: 7440-43-9)",
     "smiles": "[Cd]",
     "category": "Pigment/Alloy", "is_restricted": 1,
     "regulation": "RoHS Restricted (<0.01 wt%)"},

    {"cas": "7439-97-6", "name": "Mercury / Hg (CAS: 7439-97-6)",
     "smiles": "[Hg]",
     "category": "Lamp/Relay", "is_restricted": 1,
     "regulation": "RoHS Restricted (<0.1 wt%)"},

    {"cas": "1327-53-3", "name": "Diarsenic trioxide / As₂O₃ (CAS: 1327-53-3)",
     "smiles": "O=[As]O[As]=O",
     "category": "Glass Additive", "is_restricted": 1,
     "regulation": "REACH SVHC (Carcinogenic Cat. 1A)"},

    {"cas": "1333-82-0", "name": "Chromium trioxide / CrO₃ (CAS: 1333-82-0)",
     "smiles": "O=[Cr](=O)=O",
     "category": "Surface Treatment", "is_restricted": 1,
     "regulation": "REACH SVHC (Carcinogenic Cat. 1A) — REACH Authorisation"},

    {"cas": "7646-79-9", "name": "Cobalt dichloride / CoCl₂ (CAS: 7646-79-9)",
     "smiles": "[Co](Cl)Cl",
     "category": "Moisture Indicator", "is_restricted": 1,
     "regulation": "REACH SVHC (Carcinogenic Cat. 1B)"},

    {"cas": "1303-86-2", "name": "Diboron trioxide / B₂O₃ (CAS: 1303-86-2)",
     "smiles": "O=[B]O[B]=O",
     "category": "Glass/Ceramic Additive", "is_restricted": 1,
     "regulation": "REACH SVHC (Reprotoxic Cat. 1B)"},

    # === 其他受限物質 ===
    {"cas": "80-05-7", "name": "Bisphenol A / BPA (CAS: 80-05-7)",
     "smiles": "CC(C)(c1ccc(O)cc1)c2ccc(O)cc2",
     "category": "Polymer Additive", "is_restricted": 1,
     "regulation": "REACH SVHC (Endocrine Disruptor)"},

    {"cas": "541-02-6", "name": "Decamethylcyclopentasiloxane / D5 (CAS: 541-02-6)",
     "smiles": "C[Si]1(C)O[Si](C)(C)O[Si](C)(C)O[Si](C)(C)O[Si](C)(C)O1",
     "category": "Silicone Lubricant", "is_restricted": 1,
     "regulation": "REACH SVHC (vPvB)"},

    {"cas": "556-67-2", "name": "Octamethylcyclotetrasiloxane / D4 (CAS: 556-67-2)",
     "smiles": "C[Si]1(C)O[Si](C)(C)O[Si](C)(C)O[Si](C)(C)O1",
     "category": "Silicone Lubricant", "is_restricted": 1,
     "regulation": "REACH SVHC (PBT/vPvB)"},

    {"cas": "10043-35-3", "name": "Boric acid (CAS: 10043-35-3)",
     "smiles": "OB(O)O",
     "category": "Buffer/Flux", "is_restricted": 1,
     "regulation": "REACH SVHC (Reprotoxic)"},

    {"cas": "85535-84-8", "name": "Short-chain chlorinated paraffins / SCCP (CAS: 85535-84-8)",
     "smiles": "ClCCCCCCCCCCCl",
     "category": "Plasticizer/Flame Retardant", "is_restricted": 1,
     "regulation": "POPs (2017) & REACH SVHC (PBT/vPvB)"},

    {"cas": "85681-73-8", "name": "Medium-chain chlorinated paraffins / MCCP (CAS: 85681-73-8)",
     "smiles": "ClCCCCCCCCCCCCCCCl",
     "category": "Plasticizer/Flame Retardant", "is_restricted": 1,
     "regulation": "REACH SVHC Candidate (vPvB) — Restriction Proposed"},

    # -------------------------------------------------------------------------
    # 安全/綠色/核准替代材料（Negative samples — 非受限）
    # -------------------------------------------------------------------------
    {"cas": "6422-86-2", "name": "Bis(2-ethylhexyl) terephthalate / DOTP (CAS: 6422-86-2)",
     "smiles": "CCCCC(CC)COC(=O)C1=CC=C(C=C1)C(=O)OCC(CC)CCCC",
     "category": "Plasticizer", "is_restricted": 0,
     "regulation": "Approved Non-phthalate Alternative"},

    {"cas": "77-90-7", "name": "Acetyl tributyl citrate / ATBC (CAS: 77-90-7)",
     "smiles": "CCCCOC(=O)CC(CC(=O)OCCCC)(C(=O)OCCCC)OC(=O)C",
     "category": "Plasticizer", "is_restricted": 0,
     "regulation": "Approved Bio-based Plasticizer"},

    {"cas": "166412-78-8", "name": "DINCH / 1,2-CHDI diisononyl ester (CAS: 166412-78-8)",
     "smiles": "CC(C)CCCCCCCOC(=O)C1CCCCC1C(=O)OCCCCCCCC(C)C",
     "category": "Plasticizer", "is_restricted": 0,
     "regulation": "Safe Medical/Food Grade Plasticizer"},

    {"cas": "21645-51-2", "name": "Aluminium hydroxide / ATH (CAS: 21645-51-2)",
     "smiles": "[Al+3].[OH-].[OH-].[OH-]",
     "category": "Flame Retardant", "is_restricted": 0,
     "regulation": "Eco-friendly Mineral Flame Retardant"},

    {"cas": "225789-38-8", "name": "Aluminium diethylphosphinate / AlPi (CAS: 225789-38-8)",
     "smiles": "CC[P](=O)(CC)O[Al](O[P](=O)(CC)CC)O[P](=O)(CC)CC",
     "category": "Flame Retardant", "is_restricted": 0,
     "regulation": "Non-halogenated Green Flame Retardant"},

    {"cas": "68333-79-9", "name": "Ammonium polyphosphate / APP (CAS: 68333-79-9)",
     "smiles": "OP(=O)(O)OP(=O)(O)O",
     "category": "Flame Retardant", "is_restricted": 0,
     "regulation": "Halogen-free Phosphorus Flame Retardant"},

    {"cas": "1309-42-8", "name": "Magnesium hydroxide / Mg(OH)₂ (CAS: 1309-42-8)",
     "smiles": "[Mg+2].[OH-].[OH-]",
     "category": "Flame Retardant", "is_restricted": 0,
     "regulation": "Eco-friendly Mineral Flame Retardant"},

    {"cas": "1332-07-6", "name": "Zinc borate (CAS: 1332-07-6)",
     "smiles": "[Zn+2].[O-]B([O-])O",
     "category": "Flame Retardant", "is_restricted": 0,
     "regulation": "Synergist Flame Retardant (some concern at high exposure)"},

    {"cas": "9002-88-4", "name": "Polyethylene / PE (CAS: 9002-88-4)",
     "smiles": "CCCC",
     "category": "Polymer Matrix", "is_restricted": 0,
     "regulation": "Safe Standard Polymer"},

    {"cas": "9003-07-0", "name": "Polypropylene / PP (CAS: 9003-07-0)",
     "smiles": "CC(C)CC(C)C",
     "category": "Polymer Matrix", "is_restricted": 0,
     "regulation": "Safe Standard Polymer"},

    {"cas": "25038-59-9", "name": "Polyethylene terephthalate / PET (CAS: 25038-59-9)",
     "smiles": "CCOC(=O)c1ccc(cc1)C(=O)OCC",
     "category": "Polymer Matrix", "is_restricted": 0,
     "regulation": "Recyclable Polyester"},

    {"cas": "26100-51-6", "name": "Polylactic acid / PLA (CAS: 26100-51-6)",
     "smiles": "CC(O)C(=O)OC(C)C(=O)O",
     "category": "Polymer Matrix", "is_restricted": 0,
     "regulation": "Bio-based Biodegradable Plastic"},

    {"cas": "38891-99-7", "name": "Bio-based epoxy resin (CAS: 38891-99-7)",
     "smiles": "C(C1CO1)OCC2CO2",
     "category": "Polymer Matrix", "is_restricted": 0,
     "regulation": "Bio-based Epoxy Alternative"},

    {"cas": "67-63-0", "name": "Isopropyl Alcohol / IPA (CAS: 67-63-0)",
     "smiles": "CC(C)O",
     "category": "Solvent/Cleaner", "is_restricted": 0,
     "regulation": "Common Electronics Cleaning Solvent"},

    {"cas": "64-17-5", "name": "Ethanol (CAS: 64-17-5)",
     "smiles": "CCO",
     "category": "Solvent/Cleaner", "is_restricted": 0,
     "regulation": "General Safe Solvent"},

    {"cas": "7732-18-5", "name": "Deionized Water (CAS: 7732-18-5)",
     "smiles": "O",
     "category": "Solvent/Cleaner", "is_restricted": 0,
     "regulation": "DI Water (Baseline)"},

    {"cas": "123-86-4", "name": "n-Butyl acetate (CAS: 123-86-4)",
     "smiles": "CCCCOC(=O)C",
     "category": "Solvent/Coating", "is_restricted": 0,
     "regulation": "Standard Coating Solvent"},

    {"cas": "108-88-3", "name": "Toluene (CAS: 108-88-3)",
     "smiles": "Cc1ccccc1",
     "category": "Solvent", "is_restricted": 0,
     "regulation": "REACH Annex XVII restricted in spray consumer products, industrial regulated"},

    {"cas": "7440-22-4", "name": "Silver / Ag (CAS: 7440-22-4)",
     "smiles": "[Ag]",
     "category": "Conductor", "is_restricted": 0,
     "regulation": "RoHS Compliant Solder Component"},

    {"cas": "7440-31-5", "name": "Tin / Sn (CAS: 7440-31-5)",
     "smiles": "[Sn]",
     "category": "Conductor", "is_restricted": 0,
     "regulation": "Lead-free Solder Alloy Base"},

    {"cas": "7440-50-8", "name": "Copper / Cu (CAS: 7440-50-8)",
     "smiles": "[Cu]",
     "category": "Conductor", "is_restricted": 0,
     "regulation": "Standard PCB Trace Conductor"},

    {"cas": "28553-12-0", "name": "Diisononyl phthalate / DINP (CAS: 28553-12-0)",
     "smiles": "CC(C)CCCCCCCOC(=O)c1ccccc1C(=O)OCCCCCCCC(C)C",
     "category": "Plasticizer", "is_restricted": 0,
     "regulation": "Restricted in Toys only, general EEE OK"},
]


# =============================================================================
# 2. REGULATORY_LIFECYCLE_DB — 法規生命週期資料庫
#    記錄每個物質從初次被標記到完全受限的法規歷程
#    current_stage: 0=未列管, 1=提名/鑑別, 2=公眾諮詢, 3=委員會意見,
#                   4=草案法規/過渡期, 5=完全受限
# =============================================================================
REGULATORY_LIFECYCLE_DB = {
    # --- 重金屬 ---
    "7439-92-1": {
        "substance_name": "Lead / Pb (CAS: 7439-92-1)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 1998,
        "current_stage_entered_year": 2006,
        "expected_restriction_year": 2006,
        "actual_restriction_year": 2006,
        "years_from_flag_to_restriction": 8,
        "substitutability_index": 0.95,
        "industry_opposition_ratio": 0.15,
        "num_public_consultations": 5,
        "num_exemptions_granted": 14,
        "epeat_status": 3,
        "tco_status": 2,
        "key_regulations": ["RoHS Annex II", "REACH Annex XVII", "EU ELV Directive"],
        "latest_news_zh": "鉛已於2006年RoHS指令中完全受限（<0.1 wt%），但在高溫焊接、伺服器等領域仍有豁免。2024年歐盟啟動RoHS豁免復審程序。",
        "decision_action_zh": "維持無鉛製程，持續監控豁免到期日。高可靠性產品可申請豁免延展。",
    },
    "7440-43-9": {
        "substance_name": "Cadmium / Cd (CAS: 7440-43-9)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 1998,
        "current_stage_entered_year": 2006,
        "expected_restriction_year": 2006,
        "actual_restriction_year": 2006,
        "years_from_flag_to_restriction": 8,
        "substitutability_index": 0.90,
        "industry_opposition_ratio": 0.10,
        "num_public_consultations": 4,
        "num_exemptions_granted": 5,
        "epeat_status": 3,
        "tco_status": 2,
        "key_regulations": ["RoHS Annex II", "REACH Annex XVII Entry 23"],
        "latest_news_zh": "鎘於RoHS中限制值為<0.01 wt%，為最嚴格門檻。量子點（QD）顯示器豁免持續討論中。",
        "decision_action_zh": "全面禁用鎘基量子點，轉向InP（磷化銦）量子點替代方案。",
    },
    "7439-97-6": {
        "substance_name": "Mercury / Hg (CAS: 7439-97-6)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 1998,
        "current_stage_entered_year": 2006,
        "expected_restriction_year": 2006,
        "actual_restriction_year": 2006,
        "years_from_flag_to_restriction": 8,
        "substitutability_index": 0.85,
        "industry_opposition_ratio": 0.20,
        "num_public_consultations": 5,
        "num_exemptions_granted": 10,
        "epeat_status": 3,
        "tco_status": 2,
        "key_regulations": ["RoHS Annex II", "Minamata Convention", "EU Mercury Regulation"],
        "latest_news_zh": "汞燈豁免逐步縮減，CCFL背光已被LED全面取代。2024年Minamata公約COP-5進一步收緊汞使用。",
        "decision_action_zh": "確保所有照明元件皆為LED方案，不再採用含汞燈管。",
    },

    # --- 鄰苯二甲酸酯類 ---
    "117-81-7": {
        "substance_name": "DEHP (CAS: 117-81-7)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2008,
        "current_stage_entered_year": 2019,
        "expected_restriction_year": 2019,
        "actual_restriction_year": 2019,
        "years_from_flag_to_restriction": 11,
        "substitutability_index": 0.90,
        "industry_opposition_ratio": 0.25,
        "num_public_consultations": 4,
        "num_exemptions_granted": 3,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["RoHS Annex II (2019)", "REACH SVHC", "REACH Annex XIV"],
        "latest_news_zh": "DEHP已於2019年7月22日起納入RoHS限制（<0.1 wt%），REACH授權日落日期已過。DOTP、DINCH等替代品成熟。",
        "decision_action_zh": "全面轉換至DOTP或ATBC等非鄰苯二甲酸酯可塑劑。",
    },
    "84-74-2": {
        "substance_name": "DBP (CAS: 84-74-2)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2008,
        "current_stage_entered_year": 2019,
        "expected_restriction_year": 2019,
        "actual_restriction_year": 2019,
        "years_from_flag_to_restriction": 11,
        "substitutability_index": 0.92,
        "industry_opposition_ratio": 0.20,
        "num_public_consultations": 3,
        "num_exemptions_granted": 1,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["RoHS Annex II (2019)", "REACH SVHC", "REACH Annex XIV"],
        "latest_news_zh": "DBP已於2019年RoHS修訂指令中受限。替代品選擇豐富，轉型成本低。",
        "decision_action_zh": "確認所有供應商已完成DBP淘汰，更新材料宣告書。",
    },
    "85-68-7": {
        "substance_name": "BBP (CAS: 85-68-7)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2008,
        "current_stage_entered_year": 2019,
        "expected_restriction_year": 2019,
        "actual_restriction_year": 2019,
        "years_from_flag_to_restriction": 11,
        "substitutability_index": 0.93,
        "industry_opposition_ratio": 0.18,
        "num_public_consultations": 3,
        "num_exemptions_granted": 1,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["RoHS Annex II (2019)", "REACH SVHC"],
        "latest_news_zh": "BBP隨四種鄰苯二甲酸酯一同於2019年RoHS修訂中受限。",
        "decision_action_zh": "維持不含BBP政策，確認供應鏈合規宣告。",
    },
    "84-69-5": {
        "substance_name": "DIBP (CAS: 84-69-5)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2009,
        "current_stage_entered_year": 2019,
        "expected_restriction_year": 2019,
        "actual_restriction_year": 2019,
        "years_from_flag_to_restriction": 10,
        "substitutability_index": 0.92,
        "industry_opposition_ratio": 0.18,
        "num_public_consultations": 3,
        "num_exemptions_granted": 1,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["RoHS Annex II (2019)", "REACH SVHC"],
        "latest_news_zh": "DIBP為第四種RoHS受限鄰苯二甲酸酯，2019年全面受限。",
        "decision_action_zh": "確認替代品到位，更新IPC-1752A材料宣告。",
    },

    # --- 溴系阻燃劑 ---
    "1163-19-5": {
        "substance_name": "DecaBDE (CAS: 1163-19-5)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2004,
        "current_stage_entered_year": 2019,
        "expected_restriction_year": 2019,
        "actual_restriction_year": 2019,
        "years_from_flag_to_restriction": 15,
        "substitutability_index": 0.80,
        "industry_opposition_ratio": 0.40,
        "num_public_consultations": 6,
        "num_exemptions_granted": 4,
        "epeat_status": 3,
        "tco_status": 2,
        "key_regulations": ["RoHS (EU) 2015/863", "POPs (2017)", "REACH SVHC"],
        "latest_news_zh": "DecaBDE已列入斯德哥爾摩公約POPs（2017），並於2019年RoHS修訂中受限。部分電子電器豁免至2027年。",
        "decision_action_zh": "全面轉向非鹵素阻燃劑（如AlPi、APP），監控豁免到期時程。",
    },
    "32534-81-9": {
        "substance_name": "PentaBDE (CAS: 32534-81-9)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2001,
        "current_stage_entered_year": 2004,
        "expected_restriction_year": 2004,
        "actual_restriction_year": 2004,
        "years_from_flag_to_restriction": 3,
        "substitutability_index": 0.85,
        "industry_opposition_ratio": 0.25,
        "num_public_consultations": 3,
        "num_exemptions_granted": 1,
        "epeat_status": 3,
        "tco_status": 2,
        "key_regulations": ["POPs (2009)", "RoHS", "EU Directive 2003/11/EC"],
        "latest_news_zh": "PentaBDE為最早列入POPs的溴系阻燃劑之一（2009年），市場已完全淘汰。",
        "decision_action_zh": "確保回收再生料中不含PentaBDE殘留。",
    },
    "25637-99-4": {
        "substance_name": "HBCDD (CAS: 25637-99-4)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2008,
        "current_stage_entered_year": 2014,
        "expected_restriction_year": 2014,
        "actual_restriction_year": 2014,
        "years_from_flag_to_restriction": 6,
        "substitutability_index": 0.75,
        "industry_opposition_ratio": 0.35,
        "num_public_consultations": 4,
        "num_exemptions_granted": 2,
        "epeat_status": 3,
        "tco_status": 2,
        "key_regulations": ["POPs (2013/2014)", "REACH SVHC"],
        "latest_news_zh": "HBCDD於2013年COP-6列入斯德哥爾摩公約，2014年起禁用。EPS/XPS建材豁免已到期。",
        "decision_action_zh": "確保EPS包裝材料不含HBCDD，改用聚合物型阻燃劑。",
    },
    "79-94-7": {
        "substance_name": "TBBPA (CAS: 79-94-7)",
        "current_stage": 2,
        "stage_name": "Public consultation",
        "first_flagged_year": 2020,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2028,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 8,
        "substitutability_index": 0.55,
        "industry_opposition_ratio": 0.60,
        "num_public_consultations": 2,
        "num_exemptions_granted": 0,
        "epeat_status": 1,
        "tco_status": 1,
        "key_regulations": ["REACH SVHC (2020)", "POPs Review Committee Candidate"],
        "latest_news_zh": "TBBPA於2020年列入REACH SVHC清單，斯德哥爾摩公約POPs審查委員會正在評估中。PCB板材中廣泛使用（FR-4基材），替代難度較高。",
        "decision_action_zh": "啟動TBBPA替代方案評估（如反應型磷系阻燃劑），優先於新設計導入替代材料。",
    },

    # === PFAS 類 ===
    "335-67-1": {
        "substance_name": "PFOA (CAS: 335-67-1)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2006,
        "current_stage_entered_year": 2020,
        "expected_restriction_year": 2020,
        "actual_restriction_year": 2020,
        "years_from_flag_to_restriction": 14,
        "substitutability_index": 0.70,
        "industry_opposition_ratio": 0.30,
        "num_public_consultations": 5,
        "num_exemptions_granted": 6,
        "epeat_status": 3,
        "tco_status": 2,
        "key_regulations": ["POPs (EU 2020/784)", "REACH Annex XVII", "US EPA TSCA Section 6"],
        "latest_news_zh": "PFOA已於2020年7月列入歐盟POPs法規，限值25 ppb。半導體製程豁免至2025年已到期。美國EPA於2024年發布PFAS飲用水標準。",
        "decision_action_zh": "確認所有含氟塗層、防水處理已完成PFOA-free轉換。半導體製程尋找非PFAS替代蝕刻液。",
    },
    "1763-23-1": {
        "substance_name": "PFOS (CAS: 1763-23-1)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2002,
        "current_stage_entered_year": 2009,
        "expected_restriction_year": 2009,
        "actual_restriction_year": 2009,
        "years_from_flag_to_restriction": 7,
        "substitutability_index": 0.75,
        "industry_opposition_ratio": 0.25,
        "num_public_consultations": 4,
        "num_exemptions_granted": 5,
        "epeat_status": 3,
        "tco_status": 2,
        "key_regulations": ["POPs (Stockholm Convention 2009)", "EU Directive 2006/122/EC"],
        "latest_news_zh": "PFOS為最早受限的PFAS化合物（2009年斯德哥爾摩公約），半導體與鍍鉻製程豁免已逐步收緊。",
        "decision_action_zh": "完全禁用PFOS，半導體製程使用短鏈氟表面活性劑或無氟替代品。",
    },
    "355-46-4": {
        "substance_name": "PFHxS (CAS: 355-46-4)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2017,
        "current_stage_entered_year": 2022,
        "expected_restriction_year": 2022,
        "actual_restriction_year": 2022,
        "years_from_flag_to_restriction": 5,
        "substitutability_index": 0.65,
        "industry_opposition_ratio": 0.30,
        "num_public_consultations": 3,
        "num_exemptions_granted": 2,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["POPs (Stockholm Convention COP-10, 2022)", "REACH SVHC"],
        "latest_news_zh": "PFHxS於2022年COP-10列入斯德哥爾摩公約POPs，成為第三種受限全氟磺酸類物質。",
        "decision_action_zh": "排查所有含PFHxS之滅火泡沫與表面處理劑，轉換至無氟替代方案。",
    },
    "13252-13-6": {
        "substance_name": "HFPO-DA / GenX (CAS: 13252-13-6)",
        "current_stage": 2,
        "stage_name": "Public consultation",
        "first_flagged_year": 2019,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2027,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 8,
        "substitutability_index": 0.40,
        "industry_opposition_ratio": 0.55,
        "num_public_consultations": 3,
        "num_exemptions_granted": 0,
        "epeat_status": 1,
        "tco_status": 0,
        "key_regulations": ["REACH SVHC (2019)", "EU Universal PFAS Restriction Proposal", "US EPA TSCA"],
        "latest_news_zh": "GenX（HFPO-DA）原為PFOA替代品，但自身毒性已受關注。2019年列入REACH SVHC。歐盟通用PFAS限制提案（2023年提交）將涵蓋所有PFAS包括GenX。美國EPA於2024年設定飲用水中GenX限值10 ppt。",
        "decision_action_zh": "停止將GenX作為替代方案，全面評估非PFAS替代技術。研發無氟防水塗層與脫模劑。",
    },
    "375-73-5": {
        "substance_name": "PFBS (CAS: 375-73-5)",
        "current_stage": 2,
        "stage_name": "Public consultation",
        "first_flagged_year": 2019,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2027,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 8,
        "substitutability_index": 0.45,
        "industry_opposition_ratio": 0.50,
        "num_public_consultations": 2,
        "num_exemptions_granted": 0,
        "epeat_status": 1,
        "tco_status": 0,
        "key_regulations": ["REACH SVHC Candidate (2020)", "EU Universal PFAS Restriction"],
        "latest_news_zh": "PFBS為短鏈PFAS，曾被視為PFOS替代品，但2020年被列入REACH SVHC候選清單。歐盟通用PFAS限制將一併管制。",
        "decision_action_zh": "不再採用PFBS作為替代方案。評估非氟系表面活性劑（如矽氧烷系或碳氫系）。",
    },
    "307-24-4": {
        "substance_name": "PFHxA (CAS: 307-24-4)",
        "current_stage": 2,
        "stage_name": "Public consultation",
        "first_flagged_year": 2020,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2027,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 7,
        "substitutability_index": 0.50,
        "industry_opposition_ratio": 0.45,
        "num_public_consultations": 2,
        "num_exemptions_granted": 0,
        "epeat_status": 1,
        "tco_status": 0,
        "key_regulations": ["EU REACH Restriction Proposal (Germany, 2023)", "EU Universal PFAS"],
        "latest_news_zh": "PFHxA由德國ECHA提交限制提案（2021年），針對C6短鏈PFCA。2023年進入公眾諮詢。預計2027年前正式限制。",
        "decision_action_zh": "監控德國PFHxA限制提案進度。提前評估製程中C6含氟助劑的替代方案。",
    },
    "647-42-7": {
        "substance_name": "6:2 FTOH (CAS: 647-42-7)",
        "current_stage": 1,
        "stage_name": "Nomination / identification",
        "first_flagged_year": 2021,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2028,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 7,
        "substitutability_index": 0.35,
        "industry_opposition_ratio": 0.50,
        "num_public_consultations": 1,
        "num_exemptions_granted": 0,
        "epeat_status": 1,
        "tco_status": 0,
        "key_regulations": ["EU Universal PFAS Restriction Proposal", "PFAS Precursor"],
        "latest_news_zh": "6:2 FTOH為氟碳醇前驅物，環境中可降解為PFHxA。納入歐盟通用PFAS限制範圍。",
        "decision_action_zh": "排查防水塗層與潤滑劑中的FTOH成分，轉向非氟系替代品。",
    },
    "375-22-4": {
        "substance_name": "PFBA (CAS: 375-22-4)",
        "current_stage": 1,
        "stage_name": "Nomination / identification",
        "first_flagged_year": 2022,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2028,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 6,
        "substitutability_index": 0.40,
        "industry_opposition_ratio": 0.45,
        "num_public_consultations": 1,
        "num_exemptions_granted": 0,
        "epeat_status": 1,
        "tco_status": 0,
        "key_regulations": ["EU Universal PFAS Restriction Proposal"],
        "latest_news_zh": "PFBA為C4超短鏈PFAS，雖半衰期短但持久性仍受關注。歐盟通用PFAS限制將全面覆蓋。",
        "decision_action_zh": "將所有PFAS（包括短鏈）納入禁用物質管理清單。",
    },
    "2706-90-3": {
        "substance_name": "PFPeA (CAS: 2706-90-3)",
        "current_stage": 1,
        "stage_name": "Nomination / identification",
        "first_flagged_year": 2022,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2028,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 6,
        "substitutability_index": 0.40,
        "industry_opposition_ratio": 0.45,
        "num_public_consultations": 1,
        "num_exemptions_granted": 0,
        "epeat_status": 1,
        "tco_status": 0,
        "key_regulations": ["EU Universal PFAS Restriction Proposal"],
        "latest_news_zh": "PFPeA為C5短鏈PFAS，與PFBA一同被納入歐盟通用限制提案範圍。",
        "decision_action_zh": "統一管理所有碳鏈長度PFAS，提前佈局無PFAS製程。",
    },

    # === 氯化石蠟 ===
    "85535-84-8": {
        "substance_name": "SCCP (CAS: 85535-84-8)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2008,
        "current_stage_entered_year": 2017,
        "expected_restriction_year": 2017,
        "actual_restriction_year": 2017,
        "years_from_flag_to_restriction": 9,
        "substitutability_index": 0.70,
        "industry_opposition_ratio": 0.35,
        "num_public_consultations": 4,
        "num_exemptions_granted": 3,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["POPs (Stockholm Convention 2017)", "REACH SVHC"],
        "latest_news_zh": "短鏈氯化石蠟（SCCP, C10-C13）於2017年COP-8列入斯德哥爾摩公約。歐盟自2012年起已禁用於金屬加工液。",
        "decision_action_zh": "確認金屬加工液與潤滑油已完全淘汰SCCP，改用酯基替代品。",
    },
    "85681-73-8": {
        "substance_name": "MCCP (CAS: 85681-73-8)",
        "current_stage": 2,
        "stage_name": "Public consultation",
        "first_flagged_year": 2021,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2028,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 7,
        "substitutability_index": 0.55,
        "industry_opposition_ratio": 0.50,
        "num_public_consultations": 2,
        "num_exemptions_granted": 0,
        "epeat_status": 1,
        "tco_status": 0,
        "key_regulations": ["REACH SVHC Candidate", "POPs Review Committee Evaluation"],
        "latest_news_zh": "中鏈氯化石蠟（MCCP, C14-C17）被提名進入斯德哥爾摩公約評估程序，ECHA正進行SVHC評估。預計2025-2026年進入委員會意見階段。",
        "decision_action_zh": "提前規劃MCCP退場時程，評估替代方案（如磷酸酯類可塑劑）。要求供應商提供不含MCCP宣告。",
    },

    # === 其他高關注物質 ===
    "80-05-7": {
        "substance_name": "BPA (CAS: 80-05-7)",
        "current_stage": 4,
        "stage_name": "Draft regulation / transition",
        "first_flagged_year": 2011,
        "current_stage_entered_year": 2020,
        "expected_restriction_year": 2025,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 14,
        "substitutability_index": 0.60,
        "industry_opposition_ratio": 0.50,
        "num_public_consultations": 5,
        "num_exemptions_granted": 3,
        "epeat_status": 1,
        "tco_status": 1,
        "key_regulations": ["REACH SVHC (2017 ED)", "REACH Annex XVII Entry 66 (Thermal Paper)",
                            "EU Food Contact Regulation"],
        "latest_news_zh": "BPA於2017年列入REACH SVHC（內分泌干擾物），感熱紙已禁用。EFSA於2023年大幅下修BPA每日容許攝取量（TDI降至0.2 ng/kg/day），觸發食品接觸材料全面禁用評估。",
        "decision_action_zh": "加速淘汰BPA基環氧樹脂，轉向生質環氧或BPA-free酚醛樹脂。要求PCB基板供應商提供BPA-free方案。",
    },
    "541-02-6": {
        "substance_name": "D5 (CAS: 541-02-6)",
        "current_stage": 4,
        "stage_name": "Draft regulation / transition",
        "first_flagged_year": 2015,
        "current_stage_entered_year": 2018,
        "expected_restriction_year": 2026,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 11,
        "substitutability_index": 0.65,
        "industry_opposition_ratio": 0.40,
        "num_public_consultations": 3,
        "num_exemptions_granted": 2,
        "epeat_status": 0,
        "tco_status": 0,
        "key_regulations": ["REACH SVHC (vPvB, 2018)", "REACH Annex XVII Entry 70"],
        "latest_news_zh": "D5列入REACH SVHC（vPvB），沖洗型化妝品已受限（Annex XVII Entry 70, 0.1% limit）。工業用途限制仍在評估中。",
        "decision_action_zh": "確認散熱膏/潤滑劑中D5含量，評估替代矽氧烷或非矽氧烷方案。",
    },
    "556-67-2": {
        "substance_name": "D4 (CAS: 556-67-2)",
        "current_stage": 4,
        "stage_name": "Draft regulation / transition",
        "first_flagged_year": 2015,
        "current_stage_entered_year": 2018,
        "expected_restriction_year": 2026,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 11,
        "substitutability_index": 0.65,
        "industry_opposition_ratio": 0.40,
        "num_public_consultations": 3,
        "num_exemptions_granted": 2,
        "epeat_status": 0,
        "tco_status": 0,
        "key_regulations": ["REACH SVHC (PBT/vPvB, 2018)", "REACH Annex XVII Entry 70"],
        "latest_news_zh": "D4列入REACH SVHC（PBT/vPvB），與D5一同受限於沖洗型產品。電子材料中殘留量監測中。",
        "decision_action_zh": "排查矽膠類電子材料中D4殘留，與供應商確認低D4/D5等級替代品。",
    },
    "1327-53-3": {
        "substance_name": "Diarsenic trioxide / As₂O₃ (CAS: 1327-53-3)",
        "current_stage": 4,
        "stage_name": "Draft regulation / transition",
        "first_flagged_year": 2010,
        "current_stage_entered_year": 2015,
        "expected_restriction_year": 2026,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 16,
        "substitutability_index": 0.70,
        "industry_opposition_ratio": 0.30,
        "num_public_consultations": 3,
        "num_exemptions_granted": 2,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["REACH SVHC", "REACH Annex XIV (Authorisation Required)"],
        "latest_news_zh": "三氧化二砷為1A類致癌物，已列入REACH授權清單（Annex XIV）。光學玻璃產業仍在申請授權使用。",
        "decision_action_zh": "確認玻璃與光纖材料中不含砷化合物，轉向無砷澄清劑。",
    },
    "1333-82-0": {
        "substance_name": "Chromium trioxide / CrO₃ (CAS: 1333-82-0)",
        "current_stage": 4,
        "stage_name": "Draft regulation / transition",
        "first_flagged_year": 2010,
        "current_stage_entered_year": 2017,
        "expected_restriction_year": 2024,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 14,
        "substitutability_index": 0.50,
        "industry_opposition_ratio": 0.65,
        "num_public_consultations": 5,
        "num_exemptions_granted": 8,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["REACH SVHC", "REACH Annex XIV (Sunset Date 2017/09/21)",
                            "RoHS (Cr VI compounds)"],
        "latest_news_zh": "三氧化鉻（六價鉻來源）已過REACH授權日落日期。航太與硬鍍鉻產業持續申請授權延展。歐盟正評估三價鉻鍍層替代可行性。",
        "decision_action_zh": "全面轉向三價鉻製程或無鉻表面處理（如鋯基轉化膜）。監控授權決定進度。",
    },
    "7646-79-9": {
        "substance_name": "Cobalt dichloride / CoCl₂ (CAS: 7646-79-9)",
        "current_stage": 3,
        "stage_name": "Committee opinion",
        "first_flagged_year": 2010,
        "current_stage_entered_year": 2020,
        "expected_restriction_year": 2027,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 17,
        "substitutability_index": 0.75,
        "industry_opposition_ratio": 0.30,
        "num_public_consultations": 3,
        "num_exemptions_granted": 1,
        "epeat_status": 1,
        "tco_status": 0,
        "key_regulations": ["REACH SVHC", "REACH Annex XIV"],
        "latest_news_zh": "氯化鈷主要用作濕度指示劑（矽膠乾燥劑變色劑），已列入REACH授權清單。替代品（如有機染料指示劑）已成熟。",
        "decision_action_zh": "全面停用鈷鹽變色矽膠，改用無鈷有機指示劑型乾燥劑。",
    },
    "1303-86-2": {
        "substance_name": "Diboron trioxide / B₂O₃ (CAS: 1303-86-2)",
        "current_stage": 2,
        "stage_name": "Public consultation",
        "first_flagged_year": 2015,
        "current_stage_entered_year": 2022,
        "expected_restriction_year": 2029,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 14,
        "substitutability_index": 0.50,
        "industry_opposition_ratio": 0.55,
        "num_public_consultations": 2,
        "num_exemptions_granted": 0,
        "epeat_status": 0,
        "tco_status": 0,
        "key_regulations": ["REACH SVHC (Reprotoxic Cat. 1B)"],
        "latest_news_zh": "三氧化二硼為生殖毒性物質，列入REACH SVHC。在玻璃纖維、陶瓷釉料中廣泛使用，替代難度中等。",
        "decision_action_zh": "監控REACH授權進程，評估玻璃纖維中硼氧化物替代方案可行性。",
    },
    "10043-35-3": {
        "substance_name": "Boric acid (CAS: 10043-35-3)",
        "current_stage": 3,
        "stage_name": "Committee opinion",
        "first_flagged_year": 2010,
        "current_stage_entered_year": 2019,
        "expected_restriction_year": 2027,
        "actual_restriction_year": None,
        "years_from_flag_to_restriction": 17,
        "substitutability_index": 0.60,
        "industry_opposition_ratio": 0.45,
        "num_public_consultations": 3,
        "num_exemptions_granted": 2,
        "epeat_status": 0,
        "tco_status": 0,
        "key_regulations": ["REACH SVHC (Reprotoxic)", "REACH Annex XIV"],
        "latest_news_zh": "硼酸已列入REACH授權清單，助焊劑與蝕刻液中廣泛使用。部分授權申請已獲批。",
        "decision_action_zh": "評估助焊劑中硼酸替代方案，優先選用不含CMR物質之配方。",
    },

    # === 長鏈 PFAS 補充 ===
    "375-95-1": {
        "substance_name": "PFNA (CAS: 375-95-1)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2012,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2023,
        "actual_restriction_year": 2023,
        "years_from_flag_to_restriction": 11,
        "substitutability_index": 0.65,
        "industry_opposition_ratio": 0.30,
        "num_public_consultations": 3,
        "num_exemptions_granted": 2,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["REACH SVHC", "EU Regulation 2021/1297 (C9-C14 PFCAs)"],
        "latest_news_zh": "PFNA隨C9-C14 PFCAs一同於2023年受歐盟REACH Annex XVII限制（25 ppb）。",
        "decision_action_zh": "全面檢測產品中C9+長鏈PFCAs殘留，確保符合新限值。",
    },
    "335-76-2": {
        "substance_name": "PFDA (CAS: 335-76-2)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2012,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2023,
        "actual_restriction_year": 2023,
        "years_from_flag_to_restriction": 11,
        "substitutability_index": 0.65,
        "industry_opposition_ratio": 0.30,
        "num_public_consultations": 3,
        "num_exemptions_granted": 2,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["REACH SVHC", "EU Regulation 2021/1297 (C9-C14 PFCAs)"],
        "latest_news_zh": "PFDA隨C9-C14 PFCAs一同受限。電子產品防水塗層須確認不含。",
        "decision_action_zh": "要求供應商提供C9-C14 PFCAs檢測報告。",
    },
    "2058-94-8": {
        "substance_name": "PFUnDA (CAS: 2058-94-8)",
        "current_stage": 5,
        "stage_name": "Fully restricted",
        "first_flagged_year": 2012,
        "current_stage_entered_year": 2023,
        "expected_restriction_year": 2023,
        "actual_restriction_year": 2023,
        "years_from_flag_to_restriction": 11,
        "substitutability_index": 0.65,
        "industry_opposition_ratio": 0.28,
        "num_public_consultations": 3,
        "num_exemptions_granted": 2,
        "epeat_status": 2,
        "tco_status": 1,
        "key_regulations": ["REACH SVHC", "EU Regulation 2021/1297 (C9-C14 PFCAs)"],
        "latest_news_zh": "PFUnDA (C11)隨長鏈PFCAs群組受限。",
        "decision_action_zh": "統一管理所有C9-C14 PFCAs，確保供應鏈合規。",
    },
}


# =============================================================================
# 3. EPEAT_CRITERIA_DB — EPEAT 綠色電子認證標準資料庫
#    參考 IEEE 1680.1 (PC & Displays), IEEE 1680.2 (Imaging),
#    IEEE 1680.3 (Televisions) 以及 EPEAT Climate+ 標準
# =============================================================================
EPEAT_CRITERIA_DB = {
    "Halogenated Flame Retardants": {
        "bronze_requirement": "Meets RoHS limits (PBB/PBDE < 0.1 wt%). Disclose whether the enclosure contains halogenated flame retardants.",
        "silver_requirement": "Enclosure and mechanical parts must not contain halogenated flame retardants (Cl < 900 ppm, Br < 900 ppm). PCB substrate exempt.",
        "gold_requirement": "Whole product (incl. PCB) free of halogenated flame retardants; PCB must meet IEC 61249-2-21 halogen-free standard.",
        "ieee_standard": "IEEE 1680.1 / 1680.2",
        "effective_year": 2024,
    },
    "PVC/Vinyl": {
        "bronze_requirement": "Disclose PVC use in the product.",
        "silver_requirement": "External cables and large plastic parts (>25 g) PVC-free. List all PVC locations.",
        "gold_requirement": "Whole product PVC-free (including internal cables, labels, packaging).",
        "ieee_standard": "IEEE 1680.1",
        "effective_year": 2024,
    },
    "PFAS": {
        "bronze_requirement": "Disclose PFAS use in the product (lubricants, coatings, sealants, etc.).",
        "silver_requirement": "No PFAS in enclosure surface treatments. Provide a PFAS use list and phase-out schedule.",
        "gold_requirement": "No intentionally added PFAS in the whole product; process PFAS needs a substitution plan with a phase-out deadline.",
        "ieee_standard": "IEEE 1680.1 (2024 Revision) / EPEAT Climate+",
        "effective_year": 2024,
    },
    "Phthalate Plasticizers": {
        "bronze_requirement": "Meets RoHS limits (DEHP/BBP/DBP/DIBP each < 0.1 wt%).",
        "silver_requirement": "RoHS compliant + external cables and grip parts free of all phthalates.",
        "gold_requirement": "Whole product free of phthalate plasticizers; use DOTP/DINCH/ATBC or similar substitutes.",
        "ieee_standard": "IEEE 1680.1",
        "effective_year": 2024,
    },
    "Heavy Metals": {
        "bronze_requirement": "Meets RoHS limits (Pb <0.1%, Cd <0.01%, Hg <0.1%, Cr6+ <0.1%).",
        "silver_requirement": "RoHS compliant + battery free of cadmium and mercury; 100% lead-free solder; restricted beryllium-copper use.",
        "gold_requirement": "Beyond RoHS: zero lead solder (no exemption requests), no arsenic/antimony compounds, phosphor bronze instead of beryllium copper.",
        "ieee_standard": "IEEE 1680.1 / 1680.2 / 1680.3",
        "effective_year": 2024,
    },
    "Beryllium": {
        "bronze_requirement": "Disclose beryllium and beryllium-alloy use in the product.",
        "silver_requirement": "No beryllium alloys in enclosure or user-contact surfaces; label beryllium-copper connectors.",
        "gold_requirement": "Whole product free of beryllium and beryllium alloys; connectors use phosphor bronze or titanium copper instead.",
        "ieee_standard": "IEEE 1680.1",
        "effective_year": 2024,
    },
}


# =============================================================================
# 4. PFAS_UNIVERSE_DB — PFAS 全氟/多氟化合物專題資料庫
#    涵蓋長鏈、短鏈、新興替代品，含碳鏈長度分類
# =============================================================================
PFAS_UNIVERSE_DB = [
    # --- 長鏈 PFAS（Legacy, C≥8 PFCA / C≥6 PFSA） ---
    {
        "cas": "335-67-1",
        "name": "PFOA (CAS: 335-67-1)",
        "carbon_chain_length": 8,
        "pfas_subclass": "Long-chain PFCA",
        "is_legacy_pfas": True,
        "eu_restriction_status": "Fully Restricted (POPs since 2020, EU 2020/784)",
        "us_epa_status": "TSCA Section 6 Final Rule; SDWA MCL 4 ppt (2024)",
        "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": 2020,
        "phase_out_deadline": "2020-07-04",
        "max_concentration_ppb": 25,
    },
    {
        "cas": "1763-23-1",
        "name": "PFOS (CAS: 1763-23-1)",
        "carbon_chain_length": 8,
        "pfas_subclass": "Long-chain PFSA",
        "is_legacy_pfas": True,
        "eu_restriction_status": "Fully Restricted (POPs since 2009)",
        "us_epa_status": "TSCA Significant New Use Rule; SDWA MCL 4 ppt (2024)",
        "smiles": "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": 2009,
        "phase_out_deadline": "2009-05-01",
        "max_concentration_ppb": 25,
    },
    {
        "cas": "375-95-1",
        "name": "PFNA (CAS: 375-95-1)",
        "carbon_chain_length": 9,
        "pfas_subclass": "Long-chain PFCA",
        "is_legacy_pfas": True,
        "eu_restriction_status": "Fully Restricted (EU 2021/1297, effective 2023)",
        "us_epa_status": "TSCA Action Plan; Monitoring",
        "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": 2023,
        "phase_out_deadline": "2023-02-25",
        "max_concentration_ppb": 25,
    },
    {
        "cas": "335-76-2",
        "name": "PFDA (CAS: 335-76-2)",
        "carbon_chain_length": 10,
        "pfas_subclass": "Long-chain PFCA",
        "is_legacy_pfas": True,
        "eu_restriction_status": "Fully Restricted (EU 2021/1297, effective 2023)",
        "us_epa_status": "TSCA Action Plan; Monitoring",
        "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": 2023,
        "phase_out_deadline": "2023-02-25",
        "max_concentration_ppb": 25,
    },
    {
        "cas": "2058-94-8",
        "name": "PFUnDA (CAS: 2058-94-8)",
        "carbon_chain_length": 11,
        "pfas_subclass": "Long-chain PFCA",
        "is_legacy_pfas": True,
        "eu_restriction_status": "Fully Restricted (EU 2021/1297, effective 2023)",
        "us_epa_status": "Monitoring",
        "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": 2023,
        "phase_out_deadline": "2023-02-25",
        "max_concentration_ppb": 25,
    },
    {
        "cas": "307-55-1",
        "name": "PFDoDA (CAS: 307-55-1)",
        "carbon_chain_length": 12,
        "pfas_subclass": "Long-chain PFCA",
        "is_legacy_pfas": True,
        "eu_restriction_status": "Fully Restricted (EU 2021/1297, effective 2023)",
        "us_epa_status": "Monitoring",
        "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": 2023,
        "phase_out_deadline": "2023-02-25",
        "max_concentration_ppb": 25,
    },
    {
        "cas": "72629-94-8",
        "name": "PFTrDA (CAS: 72629-94-8)",
        "carbon_chain_length": 13,
        "pfas_subclass": "Long-chain PFCA",
        "is_legacy_pfas": True,
        "eu_restriction_status": "Fully Restricted (EU 2021/1297, effective 2023)",
        "us_epa_status": "Monitoring",
        "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": 2023,
        "phase_out_deadline": "2023-02-25",
        "max_concentration_ppb": 25,
    },
    {
        "cas": "376-06-7",
        "name": "PFTeDA (CAS: 376-06-7)",
        "carbon_chain_length": 14,
        "pfas_subclass": "Long-chain PFCA",
        "is_legacy_pfas": True,
        "eu_restriction_status": "Fully Restricted (EU 2021/1297, effective 2023)",
        "us_epa_status": "Monitoring",
        "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": 2023,
        "phase_out_deadline": "2023-02-25",
        "max_concentration_ppb": 25,
    },
    {
        "cas": "355-46-4",
        "name": "PFHxS (CAS: 355-46-4)",
        "carbon_chain_length": 6,
        "pfas_subclass": "Long-chain PFSA",
        "is_legacy_pfas": True,
        "eu_restriction_status": "Fully Restricted (POPs, Stockholm COP-10 2022)",
        "us_epa_status": "SDWA MCL under evaluation",
        "smiles": "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": 2022,
        "phase_out_deadline": None,
        "max_concentration_ppb": 25,
    },

    # --- 短鏈 PFAS（Emerging Concern, C<8 PFCA / C<6 PFSA） ---
    {
        "cas": "375-22-4",
        "name": "PFBA (CAS: 375-22-4)",
        "carbon_chain_length": 4,
        "pfas_subclass": "Short-chain PFCA",
        "is_legacy_pfas": False,
        "eu_restriction_status": "Under Universal PFAS Restriction Proposal (2023)",
        "us_epa_status": "Monitoring / UCMR5",
        "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": None,
        "phase_out_deadline": None,
        "max_concentration_ppb": None,
    },
    {
        "cas": "2706-90-3",
        "name": "PFPeA (CAS: 2706-90-3)",
        "carbon_chain_length": 5,
        "pfas_subclass": "Short-chain PFCA",
        "is_legacy_pfas": False,
        "eu_restriction_status": "Under Universal PFAS Restriction Proposal (2023)",
        "us_epa_status": "Monitoring / UCMR5",
        "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": None,
        "phase_out_deadline": None,
        "max_concentration_ppb": None,
    },
    {
        "cas": "307-24-4",
        "name": "PFHxA (CAS: 307-24-4)",
        "carbon_chain_length": 6,
        "pfas_subclass": "Short-chain PFCA",
        "is_legacy_pfas": False,
        "eu_restriction_status": "Restriction Proposal by Germany (2021); Under Evaluation",
        "us_epa_status": "Monitoring / UCMR5",
        "smiles": "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": None,
        "phase_out_deadline": None,
        "max_concentration_ppb": None,
    },
    {
        "cas": "375-73-5",
        "name": "PFBS (CAS: 375-73-5)",
        "carbon_chain_length": 4,
        "pfas_subclass": "Short-chain PFSA",
        "is_legacy_pfas": False,
        "eu_restriction_status": "REACH SVHC Candidate (2020); Universal PFAS Restriction",
        "us_epa_status": "TSCA Active; Monitoring",
        "smiles": "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": None,
        "phase_out_deadline": None,
        "max_concentration_ppb": None,
    },

    # --- 新興替代 PFAS（Under Scrutiny） ---
    {
        "cas": "13252-13-6",
        "name": "HFPO-DA / GenX (CAS: 13252-13-6)",
        "carbon_chain_length": 6,
        "pfas_subclass": "Ether-based PFAS (Emerging)",
        "is_legacy_pfas": False,
        "eu_restriction_status": "REACH SVHC (2019); Universal PFAS Restriction Scope",
        "us_epa_status": "SDWA MCL 10 ppt (2024); TSCA Section 5 Order",
        "smiles": "OC(=O)C(F)(F)OC(F)(F)C(F)(F)OC(F)(F)F",
        "restriction_year": None,
        "phase_out_deadline": None,
        "max_concentration_ppb": 10,
    },
    {
        "cas": "919005-14-4",
        "name": "ADONA (CAS: 919005-14-4)",
        "carbon_chain_length": 7,
        "pfas_subclass": "Ether-based PFAS (Emerging)",
        "is_legacy_pfas": False,
        "eu_restriction_status": "Under Review; Universal PFAS Restriction Scope",
        "us_epa_status": "Monitoring",
        "smiles": "OC(=O)C(F)(F)OC(F)(F)C(F)(F)OC(F)(F)C(F)(F)F",
        "restriction_year": None,
        "phase_out_deadline": None,
        "max_concentration_ppb": None,
    },

    # --- 氟碳醇前驅物（Fluorotelomer Precursors） ---
    {
        "cas": "647-42-7",
        "name": "6:2 FTOH (CAS: 647-42-7)",
        "carbon_chain_length": 8,
        "pfas_subclass": "Fluorotelomer Alcohol (Precursor)",
        "is_legacy_pfas": False,
        "eu_restriction_status": "Universal PFAS Restriction Scope (Precursor to PFHxA)",
        "us_epa_status": "TSCA SNUR; Monitoring",
        "smiles": "OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": None,
        "phase_out_deadline": None,
        "max_concentration_ppb": None,
    },
    {
        "cas": "678-39-7",
        "name": "8:2 FTOH (CAS: 678-39-7)",
        "carbon_chain_length": 10,
        "pfas_subclass": "Fluorotelomer Alcohol (Precursor)",
        "is_legacy_pfas": False,
        "eu_restriction_status": "Universal PFAS Restriction Scope (Degrades to PFOA)",
        "us_epa_status": "TSCA SNUR; Phase-out Agreement",
        "smiles": "OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": None,
        "phase_out_deadline": None,
        "max_concentration_ppb": None,
    },

    # --- PFAS 鹽類 ---
    {
        "cas": "3825-26-1",
        "name": "APFO (CAS: 3825-26-1)",
        "carbon_chain_length": 8,
        "pfas_subclass": "PFOA Salt (Ammonium)",
        "is_legacy_pfas": True,
        "eu_restriction_status": "Fully Restricted with PFOA (POPs EU 2020/784)",
        "us_epa_status": "TSCA Section 6 (with PFOA)",
        "smiles": "[NH4+].[O-]C(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
        "restriction_year": 2020,
        "phase_out_deadline": "2020-07-04",
        "max_concentration_ppb": 25,
    },
]


# =============================================================================
# 5. Helper Functions — 資料存取與顯示輔助函式
# =============================================================================

def get_seed_dataframe() -> pd.DataFrame:
    """將 SEED_CHEMICALS 轉換為 pandas DataFrame。

    Returns:
        pd.DataFrame: 包含 cas, name, smiles, category, is_restricted, regulation 欄位
    """
    return pd.DataFrame(SEED_CHEMICALS)


def get_regulatory_lifecycle_df() -> pd.DataFrame:
    """將 REGULATORY_LIFECYCLE_DB 轉換為 DataFrame，供 ML 模型訓練使用。

    Returns:
        pd.DataFrame: 以 CAS 為索引，包含法規生命週期所有數值與文字欄位
    """
    rows = []
    for cas, info in REGULATORY_LIFECYCLE_DB.items():
        row = {"cas": cas}
        row.update(info)
        # 將 key_regulations 清單轉為分號分隔字串以利 DataFrame 操作
        if "key_regulations" in row and isinstance(row["key_regulations"], list):
            row["key_regulations_str"] = "; ".join(row["key_regulations"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df = df.set_index("cas", drop=False)
    return df


def get_pfas_universe_df() -> pd.DataFrame:
    """將 PFAS_UNIVERSE_DB 轉換為 pandas DataFrame。

    Returns:
        pd.DataFrame: PFAS 化合物清單含碳鏈長度、法規狀態等欄位
    """
    return pd.DataFrame(PFAS_UNIVERSE_DB)


def get_epeat_criteria_df() -> pd.DataFrame:
    """將 EPEAT_CRITERIA_DB 轉換為 pandas DataFrame。

    Returns:
        pd.DataFrame: 以物質類別為索引的 EPEAT 認證標準表
    """
    rows = []
    for category, criteria in EPEAT_CRITERIA_DB.items():
        row = {"substance_category": category}
        row.update(criteria)
        rows.append(row)
    df = pd.DataFrame(rows)
    df = df.set_index("substance_category", drop=False)
    return df


def get_substance_display_name(cas: str) -> str:
    """根據 CAS 編號回傳 'Name (CAS: XXX-XX-X)' 格式的顯示名稱。

    優先從 REGULATORY_LIFECYCLE_DB 查詢，其次從 SEED_CHEMICALS 查詢。
    若查無資料則回傳 'Unknown (CAS: XXX-XX-X)' 格式。

    Args:
        cas: CAS 登記號碼字串

    Returns:
        str: 含 CAS 編號之顯示名稱
    """
    # 優先查詢法規生命週期資料庫
    if cas in REGULATORY_LIFECYCLE_DB:
        return REGULATORY_LIFECYCLE_DB[cas]["substance_name"]

    # 其次查詢種子化學物質清單
    for chem in SEED_CHEMICALS:
        if chem["cas"] == cas:
            return chem["name"]

    # 查詢 PFAS 資料庫
    for pfas in PFAS_UNIVERSE_DB:
        if pfas["cas"] == cas:
            return pfas["name"]

    return f"Unknown (CAS: {cas})"


def get_lifecycle_stage_name(stage: int) -> str:
    """Convert a regulatory lifecycle stage number to its English name.

    Args:
        stage: integer stage number, 0-5

    Returns:
        str: English stage name
    """
    stage_names = {
        0: "Not listed",
        1: "Nomination / identification",
        2: "Public consultation",
        3: "Committee opinion",
        4: "Draft regulation / transition",
        5: "Fully restricted",
    }
    return stage_names.get(stage, "Unknown stage")


def get_cas_to_name_mapping() -> dict:
    """建立 CAS 編號 → 顯示名稱 的完整對照字典。

    合併所有資料來源（SEED_CHEMICALS, REGULATORY_LIFECYCLE_DB, PFAS_UNIVERSE_DB）。

    Returns:
        dict: {cas_string: display_name_string}
    """
    mapping = {}

    # 從種子資料
    for chem in SEED_CHEMICALS:
        mapping[chem["cas"]] = chem["name"]

    # 從法規生命週期資料庫（覆寫，優先度較高）
    for cas, info in REGULATORY_LIFECYCLE_DB.items():
        mapping[cas] = info["substance_name"]

    # 從 PFAS 資料庫（僅補充不存在的）
    for pfas in PFAS_UNIVERSE_DB:
        if pfas["cas"] not in mapping:
            mapping[pfas["cas"]] = pfas["name"]

    return mapping
