"""
ChemGuard-AI 2.0 Unit Tests (Built with standard library unittest - meets G2 criteria)
"""
import unittest
import sys
import os

# Add parent directory to path so chem_guard can be imported directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from chem_guard.ml_engine import (
    extract_molecular_features,
    RegulatoryRiskClassifier,
    TimeToRestrictionPredictor,
    EPEATImpactScorer
)
from chem_guard.data_manager import (
    get_seed_dataframe,
    SEED_CHEMICALS,
    REGULATORY_LIFECYCLE_DB,
    EPEAT_CRITERIA_DB,
    PFAS_UNIVERSE_DB
)
from chem_guard.bom_scanner import (
    create_sample_bom,
    audit_bom_table,
    simulate_bom_horizon,
    create_annual_decision_matrix
)

class TestChemGuard(unittest.TestCase):
    def test_molecular_feature_extraction_dehp(self):
        smiles = "CCCCC(CC)COC(=O)C1=CC=CC=C1C(=O)OCC(CC)CCCC"
        feats = extract_molecular_features(smiles)
        self.assertGreater(feats["MolWt"], 350.0)
        self.assertEqual(feats["NumFluorine"], 0)
        self.assertEqual(feats["NumAromaticRings"], 1)
        self.assertGreater(feats["LogP"], 4.0)

    def test_molecular_feature_pfas(self):
        smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
        feats = extract_molecular_features(smiles)
        self.assertEqual(feats["NumFluorine"], 15)
        self.assertEqual(feats["NumHalogens"], 15)

    def test_invalid_smiles_handling(self):
        feats = extract_molecular_features("INVALID_SMILES_STRING_123")
        self.assertEqual(feats["MolWt"], 0.0)
        self.assertEqual(feats["NumFluorine"], 0.0)

    def test_classifier_prediction(self):
        df = get_seed_dataframe()
        clf = RegulatoryRiskClassifier()
        clf.fit_on_dataset(df)
        
        # Test high risk substance (DEHP)
        res = clf.predict_substance("CCCCC(CC)COC(=O)C1=CC=CC=C1C(=O)OCC(CC)CCCC")
        self.assertGreaterEqual(res["risk_score"], 0.5)
        self.assertIn("features", res)
        
        # Test low risk substance (Ethanol)
        res_ethanol = clf.predict_substance("CCO")
        self.assertLess(res_ethanol["risk_score"], 0.5)

    def test_bom_audit_thresholds(self):
        df = get_seed_dataframe()
        clf = RegulatoryRiskClassifier()
        clf.fit_on_dataset(df)
        
        bom = create_sample_bom()
        audited = audit_bom_table(bom, clf)
        self.assertEqual(len(audited), len(bom))
        self.assertIn("Audit_Status", audited.columns)
        dehp_row = audited[audited["CAS_No"] == "117-81-7"].iloc[0]
        self.assertIn("NON-COMPLIANT", dehp_row["Audit_Status"])

    def test_time_to_restriction_predictor(self):
        predictor = TimeToRestrictionPredictor()
        predictor.fit_on_lifecycle_data(REGULATORY_LIFECYCLE_DB, SEED_CHEMICALS)
        self.assertTrue(predictor.is_trained)
        
        # Test prediction on a sample lifecycle entry (PFOA or GenX)
        sample_data = REGULATORY_LIFECYCLE_DB.get("13252-13-6", list(REGULATORY_LIFECYCLE_DB.values())[0])
        pred = predictor.predict(sample_data)
        self.assertIn("horizon_class", pred)
        self.assertIn("years_estimate", pred)
        self.assertIn("procurement_action_zh", pred)
        self.assertIn("rd_action_zh", pred)

    def test_epeat_impact_scorer(self):
        scorer = EPEATImpactScorer(EPEAT_CRITERIA_DB)
        bom = create_sample_bom()
        result = scorer.evaluate_bom(bom)
        self.assertIn("max_achievable_tier", result)
        self.assertIn("tier_blockers", result)

    def test_simulate_bom_horizon(self):
        df = get_seed_dataframe()
        clf = RegulatoryRiskClassifier()
        clf.fit_on_dataset(df)
        predictor = TimeToRestrictionPredictor()
        predictor.fit_on_lifecycle_data(REGULATORY_LIFECYCLE_DB, SEED_CHEMICALS)
        
        bom = create_sample_bom()
        horizon_res = simulate_bom_horizon(bom, REGULATORY_LIFECYCLE_DB, predictor, clf)
        self.assertIn("timeline", horizon_res)
        self.assertIn(2026, horizon_res["timeline"])
        self.assertIn(2030, horizon_res["timeline"])

    def test_create_annual_decision_matrix(self):
        df = get_seed_dataframe()
        clf = RegulatoryRiskClassifier()
        clf.fit_on_dataset(df)
        predictor = TimeToRestrictionPredictor()
        predictor.fit_on_lifecycle_data(REGULATORY_LIFECYCLE_DB, SEED_CHEMICALS)
        
        bom = create_sample_bom()
        matrix = create_annual_decision_matrix(bom, REGULATORY_LIFECYCLE_DB, predictor, clf)
        self.assertGreater(len(matrix), 0)
        self.assertIn("CAS_No", matrix.columns)
        self.assertIn("Procurement_Action", matrix.columns)
        self.assertIn("RD_Action", matrix.columns)

if __name__ == "__main__":
    unittest.main()
