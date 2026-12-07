import unittest
import pandas as pd

from pipeline.fetch_nwdp_reservoirs import standardise, canonical_state, state_from_title, canonicalise_state_column, build_quality_audit


class ReservoirIngestionTests(unittest.TestCase):
    def test_daily_storage_state_lgd_code_is_canonicalised(self):
        raw = pd.DataFrame({
            "Station": ["Srisailam"],
            "State LGD Code": [28],
            "State": ["28"],
            "Data Acquisition Time": ["2026-12-01"],
            "Manual Daily Reservoir storage (mcm)": [1250.5],
        })
        out = standardise(raw, "Reservoir Storage Andhra Pradesh", "storage.csv", "Andhra Pradesh")
        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["state"], "Andhra Pradesh")
        self.assertEqual(out.iloc[0]["state_lgd_code"], "28")
        self.assertEqual(out.iloc[0]["metric"], "storage")
        self.assertEqual(out.iloc[0]["unit"], "MCM")
        self.assertAlmostEqual(float(out.iloc[0]["value"]), 1250.5)

    def test_water_level_remains_separate_from_storage(self):
        raw = pd.DataFrame({
            "Station": ["Bargi"],
            "State": ["Madhya Pradesh"],
            "Data Acquisition Time": ["2026-12-01"],
            "Manual Daily Reservoir water level (m)": [412.3],
        })
        out = standardise(raw, "Reservoir Water Level Madhya Pradesh", "level.csv", "Madhya Pradesh")
        self.assertEqual(out.iloc[0]["metric"], "level")
        self.assertEqual(out.iloc[0]["unit"], "metres")
        self.assertAlmostEqual(float(out.iloc[0]["value"]), 412.3)

    def test_discharge_is_ingested_with_its_own_unit(self):
        raw = pd.DataFrame({
            "Station": ["Bargi Dam_1"],
            "State LGD Code": [23],
            "State": ["Madhya Pradesh"],
            "Data Acquisition Time": ["2026-12-01 10:00:00"],
            "Reservoir Discharge (m3/s)": [85.2],
        })
        out = standardise(raw, "Reservoir Discharge Bargi Madhya Pradesh", "discharge.csv", "Madhya Pradesh")
        self.assertEqual(out.iloc[0]["metric"], "discharge")
        self.assertEqual(out.iloc[0]["unit"], "m3/s")
        self.assertAlmostEqual(float(out.iloc[0]["value"]), 85.2)

    def test_discharge_without_explicit_unit_is_rejected(self):
        raw = pd.DataFrame({
            "Station": ["Bargi Dam_1"],
            "State": ["Madhya Pradesh"],
            "Data Acquisition Time": ["2026-12-01"],
            "Reservoir Discharge": [85.2],
        })
        with self.assertRaises(ValueError):
            standardise(raw, "Reservoir Discharge Bargi Madhya Pradesh", "discharge.csv", "Madhya Pradesh")

    def test_state_codes_are_mapped(self):
        self.assertEqual(canonical_state("21"), "Odisha")
        self.assertEqual(canonical_state("29"), "Karnataka")
        self.assertEqual(canonical_state("21.0"), "Odisha")

    def test_cwc_resource_filename_state_tokens_are_mapped(self):
        self.assertEqual(state_from_title("reservior_storage_manual_daily_cwc_od_1970_2025.csv"), "Odisha")
        self.assertEqual(state_from_title("reservior_water_level_manual_daily_cwc_mp_1970_2025.csv"), "Madhya Pradesh")

    def test_vectorised_state_canonicalisation_handles_codes_and_resource_hints(self):
        frame = pd.DataFrame({
            "state": ["28", "21.0", "Reservoir", "Madhya Pradesh"],
            "source_dataset": ["AP Reservoir", "CWC daily", "CWC daily", "CWC MP"],
            "source_resource": ["", "storage_cwc_od_1970.csv", "level_cwc_mp_1970.csv", ""],
        })
        states = canonicalise_state_column(frame).tolist()
        self.assertEqual(states, ["Andhra Pradesh", "Odisha", "Madhya Pradesh", "Madhya Pradesh"])


    def test_quality_audit_excludes_future_dated_observations(self):
        frame = pd.DataFrame({
            "date": ["2026-12-07", "2026-12-08"],
            "value": [100.0, 101.0],
            "state": ["Andhra Pradesh", "Andhra Pradesh"],
            "reservoir": ["Test Dam", "Test Dam"],
            "metric": ["level", "level"],
            "unit": ["metres", "metres"],
        })
        audit, summary = build_quality_audit(frame, as_of="2026-12-07")
        self.assertEqual(summary["future_dated_observations_excluded"], 1)
        self.assertEqual(int(audit.iloc[0]["observation_count"]), 1)
        self.assertEqual(audit.iloc[0]["last_observation"], "2026-12-07")

if __name__ == "__main__":
    unittest.main()
