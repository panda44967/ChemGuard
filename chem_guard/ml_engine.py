# -*- coding: utf-8 -*-
"""
ChemGuard-AI 2.0 Machine Learning Engine
Molecular QSAR + Regulatory Lifecycle + Time-to-Restriction Prediction
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# SECTION 1: Molecular Feature Extraction (KEEP existing, enhanced)
# ============================================================
FEATURE_NAMES = [
    "MolWt", "LogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "NumFluorine", "NumHalogens", "NumAromaticRings", "HeavyAtomCount"
]

def extract_molecular_features(smiles_str: str) -> dict:
    """Extract physical and chemical features from SMILES string using RDKit."""
    # 使用 RDKit 從 SMILES 字串中提取分子物化特徵
    try:
        mol = Chem.MolFromSmiles(smiles_str)
        if mol is None:
            return {f: 0.0 for f in FEATURE_NAMES}
        
        num_fluorine = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 9)
        num_chlorine = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 17)
        num_bromine = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 35)
        num_iodine = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 53)
        num_halogens = num_fluorine + num_chlorine + num_bromine + num_iodine

        features = {
            "MolWt": float(Descriptors.MolWt(mol)),
            "LogP": float(Crippen.MolLogP(mol)),
            "TPSA": float(Descriptors.TPSA(mol)),
            "NumHDonors": float(Descriptors.NumHDonors(mol)),
            "NumHAcceptors": float(Descriptors.NumHAcceptors(mol)),
            "NumRotatableBonds": float(Descriptors.NumRotatableBonds(mol)),
            "NumFluorine": float(num_fluorine),
            "NumHalogens": float(num_halogens),
            "NumAromaticRings": float(Descriptors.NumAromaticRings(mol)),
            "HeavyAtomCount": float(mol.GetNumHeavyAtoms())
        }
        return features
    except Exception as e:
        return {f: 0.0 for f in FEATURE_NAMES}


# ============================================================
# SECTION 2: Regulatory Risk Classifier (KEEP existing, enhanced)
# ============================================================
class RegulatoryRiskClassifier:
    """Original binary classifier: predicts if a substance is likely restricted."""
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=5)
        self.is_trained = False
        self.feature_importance = {}

    def fit_on_dataset(self, df: pd.DataFrame):
        """在資料集上訓練二元分類模型，預測物質是否被禁限用"""
        X_list = []
        y_list = []
        for _, row in df.iterrows():
            feats = extract_molecular_features(row['smiles'])
            X_list.append([feats[col] for col in FEATURE_NAMES])
            y_list.append(row['is_restricted'])
            
        X = np.array(X_list)
        y = np.array(y_list)
        self.model.fit(X, y)
        self.is_trained = True
        self.feature_importance = dict(zip(FEATURE_NAMES, self.model.feature_importances_))
        return self

    def predict_substance(self, smiles_str: str) -> dict:
        """Predict regulatory risk and provide risk factor breakdown."""
        feats = extract_molecular_features(smiles_str)
        X_test = np.array([[feats[col] for col in FEATURE_NAMES]])
        
        if not self.is_trained:
            prob = 0.5
        else:
            prob = float(self.model.predict_proba(X_test)[0][1])

        if prob >= 0.70:
            risk_level = "High Risk (likely to face restriction)"
            color = "#ef4444"
        elif prob >= 0.40:
            risk_level = "Medium Risk (monitor / possible SVHC candidate)"
            color = "#f59e0b"
        else:
            risk_level = "Low Risk (meets green criteria in seed data)"
            color = "#10b981"

        # 根據分子特徵產生風險標記說明
        risk_flags = []
        if feats["NumFluorine"] >= 3:
            risk_flags.append(f"Contains {int(feats['NumFluorine'])} fluorine atoms: PFAS forever-chemical characteristics, under EU/US review.")
        if feats["NumHalogens"] >= 3 and feats["NumFluorine"] == 0:
            risk_flags.append(f"Contains {int(feats['NumHalogens'])} halogen atoms (Br/Cl): persistent halogenated flame-retardant characteristics (RoHS/POPs concern).")
        if feats["LogP"] >= 4.5:
            risk_flags.append(f"High lipophilicity (LogP = {feats['LogP']:.2f} >= 4.5): bioaccumulation indicator.")
        if feats["NumAromaticRings"] >= 2:
            risk_flags.append("Multiple aromatic rings: potential endocrine-disruptor or persistent environmental hormone risk.")
        if not risk_flags:
            risk_flags.append("Molecular properties meet general safer-chemical criteria; no long-chain perfluoro or polybromo substituents.")

        return {
            "risk_score": prob,
            "risk_level": risk_level,
            "color": color,
            "features": feats,
            "risk_flags": risk_flags
        }


# ============================================================
# SECTION 3: NEW - Time-to-Restriction Predictor
# ============================================================
# 法規生命週期模型特徵名稱
LIFECYCLE_FEATURE_NAMES = [
    "current_stage",           # 0-5 regulatory stage (法規階段)
    "years_in_current_stage",  # how long in current stage (停留年數)
    "substitutability_index",  # 0-1, availability of alternatives (替代品可用性)
    "industry_opposition_ratio",  # 0-1, how much industry pushes back (產業反對比)
    "num_public_consultations",   # number of consultations held (公聽會次數)
    "num_exemptions_granted",     # number of exemptions given (豁免數量)
    "epeat_status",            # 0-3, EPEAT restriction level (EPEAT 限制等級)
    "tco_status",              # 0-2, TCO restriction level (TCO 限制等級)
    # Molecular features (subset) - 分子特徵子集
    "mol_num_fluorine",        # PFAS indicator (PFAS 指標)
    "mol_num_halogens",        # halogen indicator (鹵素指標)
    "mol_logp",                # bioaccumulation (生物累積性)
    "mol_molwt",               # molecular weight (分子量)
]

class TimeToRestrictionPredictor:
    """
    Predicts estimated years until a chemical substance faces regulatory restriction.
    Uses both regulatory lifecycle features and molecular QSAR features.
    
    預測化學物質距離法規禁限用的預估年數。
    結合法規生命週期特徵與分子 QSAR 特徵進行預測。
    
    Output categories:
    - 0: Imminent (< 1 year) - 緊迫
    - 1: High Risk (1-2 years) - 高危
    - 2: Medium Term (3-5 years) - 中程觀察  
    - 3: Long Term / Safe (> 5 years or exempt) - 長期安全
    """
    
    HORIZON_LABELS = {
        0: {"label": "Imminent (<1 yr)", "en": "Imminent", "color": "#dc2626", "action": "Freeze use in new designs; start substitute-material ECN"},
        1: {"label": "High (1-2 yrs)", "en": "High Risk", "color": "#ea580c", "action": "Start second-source qualification and sample testing"},
        2: {"label": "Medium (3-5 yrs)", "en": "Medium Term", "color": "#ca8a04", "action": "Monitor regulatory developments; follow consultations"},
        3: {"label": "Long-term (>5 yrs)", "en": "Long Term Safe", "color": "#16a34a", "action": "Lower-risk window; normal procurement"},
    }
    
    def __init__(self):
        self.classifier = GradientBoostingClassifier(
            n_estimators=80, max_depth=4, random_state=42, learning_rate=0.1
        )
        self.regressor = RandomForestRegressor(
            n_estimators=60, max_depth=5, random_state=42
        )
        self.is_trained = False
        self.feature_importance = {}
    
    def _build_feature_vector(self, lifecycle_data: dict, smiles: str = "") -> list:
        """Build feature vector from lifecycle data and optional molecular features.
        從法規生命週期資料與分子特徵建構特徵向量。"""
        import datetime
        current_year = datetime.datetime.now().year
        
        mol_feats = extract_molecular_features(smiles) if smiles else {f: 0.0 for f in FEATURE_NAMES}
        
        years_in_stage = current_year - lifecycle_data.get("current_stage_entered_year", current_year)
        
        return [
            lifecycle_data.get("current_stage", 0),
            max(0, years_in_stage),
            lifecycle_data.get("substitutability_index", 0.5),
            lifecycle_data.get("industry_opposition_ratio", 0.5),
            lifecycle_data.get("num_public_consultations", 0),
            lifecycle_data.get("num_exemptions_granted", 0),
            lifecycle_data.get("epeat_status", 0),
            lifecycle_data.get("tco_status", 0),
            mol_feats.get("NumFluorine", 0),
            mol_feats.get("NumHalogens", 0),
            mol_feats.get("LogP", 0),
            mol_feats.get("MolWt", 0),
        ]
    
    def _compute_horizon_class(self, lifecycle_data: dict) -> int:
        """Determine the ground truth horizon class from lifecycle data.
        根據法規生命週期資料決定真實的時間區間類別。"""
        import datetime
        current_year = datetime.datetime.now().year
        
        actual_year = lifecycle_data.get("actual_restriction_year")
        expected_year = lifecycle_data.get("expected_restriction_year")
        
        if actual_year and actual_year <= current_year:
            return 0  # Already restricted = imminent (treat as known)
        
        target_year = expected_year or (current_year + 10)
        years_remaining = target_year - current_year
        
        if years_remaining <= 1:
            return 0
        elif years_remaining <= 2:
            return 1
        elif years_remaining <= 5:
            return 2
        else:
            return 3
    
    def _compute_years_remaining(self, lifecycle_data: dict) -> float:
        """Compute estimated years remaining for regression target.
        計算迴歸目標的預估剩餘年數。"""
        import datetime
        current_year = datetime.datetime.now().year
        
        actual_year = lifecycle_data.get("actual_restriction_year")
        expected_year = lifecycle_data.get("expected_restriction_year")
        
        if actual_year and actual_year <= current_year:
            return 0.0
        
        target_year = expected_year or (current_year + 10)
        return max(0.0, float(target_year - current_year))
    
    def fit_on_lifecycle_data(self, lifecycle_db: dict, seed_chemicals: list):
        """
        Train on the regulatory lifecycle database.
        在法規生命週期資料庫上訓練模型。
        
        lifecycle_db: dict keyed by CAS number with lifecycle metadata
        seed_chemicals: list of dicts with 'cas' and 'smiles' fields
        """
        smiles_lookup = {item["cas"]: item.get("smiles", "") for item in seed_chemicals}
        
        X_list = []
        y_class_list = []
        y_reg_list = []
        
        for cas, data in lifecycle_db.items():
            smiles = smiles_lookup.get(cas, "")
            features = self._build_feature_vector(data, smiles)
            horizon_class = self._compute_horizon_class(data)
            years_remaining = self._compute_years_remaining(data)
            
            X_list.append(features)
            y_class_list.append(horizon_class)
            y_reg_list.append(years_remaining)
        
        if len(X_list) < 5:
            self.is_trained = False
            return self
            
        X = np.array(X_list)
        y_class = np.array(y_class_list)
        y_reg = np.array(y_reg_list)
        
        # 訓練分類器 (時間區間類別)
        self.classifier.fit(X, y_class)
        
        # 訓練迴歸器 (連續剩餘年數)
        self.regressor.fit(X, y_reg)
        
        self.is_trained = True
        self.feature_importance = dict(zip(LIFECYCLE_FEATURE_NAMES, self.classifier.feature_importances_))
        
        return self
    
    def predict(self, lifecycle_data: dict = None, smiles: str = "") -> dict:
        """
        Predict time-to-restriction for a substance.
        預測物質距離法規禁限用的時間。
        Returns dict with horizon_class, label, years_estimate, confidence, action recommendation.
        """
        if isinstance(lifecycle_data, str):
            smiles, lifecycle_data = lifecycle_data, (smiles if isinstance(smiles, dict) else {})
        if lifecycle_data is None:
            lifecycle_data = {}
            
        features = self._build_feature_vector(lifecycle_data, smiles if isinstance(smiles, str) else "")
        X = np.array([features])
        
        if not self.is_trained:
            return {
                "horizon_class": 2,
                "horizon_label": self.HORIZON_LABELS[2]["label"],
                "horizon_color": self.HORIZON_LABELS[2]["color"],
                "years_estimate": 3.0,
                "confidence": 0.25,
                "probabilities": {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25},
                "action_zh": self.HORIZON_LABELS[2]["action"],
                "procurement_action_zh": "Model not trained yet; load the regulatory lifecycle database first.",
                "rd_action_zh": "Model not trained yet.",
            }
        
        # 分類預測 (Classification prediction)
        horizon_class = int(self.classifier.predict(X)[0])
        probabilities = self.classifier.predict_proba(X)[0]
        prob_dict = {}
        for i, cls in enumerate(self.classifier.classes_):
            prob_dict[int(cls)] = float(probabilities[i])
        # 填充缺失的類別 (Fill missing classes)
        for c in range(4):
            if c not in prob_dict:
                prob_dict[c] = 0.0
        
        confidence = max(prob_dict.values())
        
        # 迴歸預測 (Regression prediction) - 連續年數
        years_estimate = max(0.0, float(self.regressor.predict(X)[0]))
        
        # 根據預測結果產生行動建議 (Generate action recommendations based on horizon)
        label_info = self.HORIZON_LABELS.get(horizon_class, self.HORIZON_LABELS[2])
        
        procurement_actions = {
            0: "⛔ Stop signing long-term contracts. Check inventory and discuss exit arrangements with suppliers. No new purchase orders (exploratory note).",
            1: "⚠️ Ask suppliers for green-compliance evidence (EPEAT Silver/Gold). Assess substitute price premiums and start second-source qualification.",
            2: "📋 Normal procurement, but require full material disclosure (FMD) from suppliers. Track regulation and prepare a substitute list.",
            3: "✅ Annual bulk-material contract negotiation can proceed. Keep standard procurement process.",
        }
        rd_actions = {
            0: "🔧 Start an ECN (engineering change notice) to switch substitutes. Do not design into next-generation models.",
            1: "🧪 Run electrical/mechanical/reliability sample tests on substitutes. Prepare an alternative BOM.",
            2: "🔍 Track substitute maturity. If none exists, provide technical data supporting industry derogation requests.",
            3: "✅ Keep the current design; no material change needed.",
        }
        
        return {
            "horizon_class": horizon_class,
            "horizon_label": label_info["label"],
            "horizon_en": label_info["en"],
            "horizon_color": label_info["color"],
            "years_estimate": round(years_estimate, 1),
            "confidence": round(confidence, 3),
            "probabilities": prob_dict,
            "action_zh": label_info["action"],
            "procurement_action_zh": procurement_actions.get(horizon_class, ""),
            "rd_action_zh": rd_actions.get(horizon_class, ""),
        }


# ============================================================
# SECTION 4: NEW - EPEAT Impact Scorer
# ============================================================
class EPEATImpactScorer:
    """
    Evaluates how a product BOM's substance profile affects EPEAT certification tiers.
    Determines if a product can achieve Bronze, Silver, or Gold based on contained substances.
    
    評估產品 BOM 中的物質對 EPEAT 認證等級的影響。
    根據所含物質判斷產品可達到 Bronze、Silver 或 Gold 等級。
    """
    
    def __init__(self, epeat_criteria_db: dict):
        self.criteria = epeat_criteria_db
    
    def evaluate_substance(self, cas: str, category: str, concentration_wt_pct: float) -> dict:
        """
        Evaluate a single substance against EPEAT tier requirements.
        評估單一物質是否符合 EPEAT 各等級門檻要求。
        Returns dict with tier_impact for bronze, silver, gold.
        """
        # 檢查各類別的限制標準
        impacts = {"bronze": "PASS", "silver": "PASS", "gold": "PASS"}
        matched_criterion = None
        
        for cat_key, criteria in self.criteria.items():
            restricted_cas_list = criteria.get("restricted_cas", [])
            if cas in restricted_cas_list or category.lower() in cat_key.lower():
                matched_criterion = criteria
                
                # 檢查各等級門檻值 (Check thresholds)
                bronze_threshold = criteria.get("bronze_max_ppm", None)
                silver_threshold = criteria.get("silver_max_ppm", None)
                gold_threshold = criteria.get("gold_max_ppm", None)
                
                conc_ppm = concentration_wt_pct * 10000  # wt% 轉換為 ppm
                
                if gold_threshold is not None and conc_ppm > gold_threshold:
                    impacts["gold"] = "FAIL"
                if silver_threshold is not None and conc_ppm > silver_threshold:
                    impacts["silver"] = "FAIL"
                if bronze_threshold is not None and conc_ppm > bronze_threshold:
                    impacts["bronze"] = "FAIL"
                break
        
        return {
            "cas": cas,
            "impacts": impacts,
            "matched_criterion": matched_criterion,
        }
    
    def evaluate_bom(self, bom_df, epeat_criteria_db: dict = None) -> dict:
        """
        Evaluate entire BOM and determine achievable EPEAT tier.
        評估整個 BOM 並判定可達到的最高 EPEAT 等級。
        Returns overall tier assessment and per-substance breakdown.
        """
        criteria = epeat_criteria_db or self.criteria
        
        substance_results = []
        tier_blockers = {"bronze": [], "silver": [], "gold": []}
        
        for _, row in bom_df.iterrows():
            cas = str(row.get("CAS_No", ""))
            cat = str(row.get("category", row.get("Material", "")))
            conc = float(row.get("Concentration_wt_pct", 0))
            
            result = self.evaluate_substance(cas, cat, conc)
            result["part_name"] = row.get("Part_Name", "")
            result["substance_name"] = row.get("Substance_Name", "")
            substance_results.append(result)
            
            for tier in ["bronze", "silver", "gold"]:
                if result["impacts"][tier] == "FAIL":
                    tier_blockers[tier].append(f"{row.get('Substance_Name', cas)} (CAS: {cas})")
        
        # 判定可達到的最高等級 (Determine maximum achievable tier)
        if not tier_blockers["gold"]:
            max_tier = "Gold 🥇"
            max_tier_color = "#ca8a04"
        elif not tier_blockers["silver"]:
            max_tier = "Silver 🥈"
            max_tier_color = "#6b7280"
        elif not tier_blockers["bronze"]:
            max_tier = "Bronze 🥉"
            max_tier_color = "#b45309"
        else:
            max_tier = "Not Certifiable ❌"
            max_tier_color = "#dc2626"
        
        return {
            "max_achievable_tier": max_tier,
            "max_tier_color": max_tier_color,
            "tier_blockers": tier_blockers,
            "substance_results": substance_results,
        }
