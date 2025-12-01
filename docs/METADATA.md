---
layout: default
title: Metadata Documentation
---

# Metadata Documentation

| Data Header | Category | Description |
|------------|----------|-------------|
| AccessionNumber | Original | Unique identifier for the medical study accession |
| AgeGroup | Original | Age category/group classification of the patient |
| BatchID | Original | Identifier for the processing batch |
| BatchName | Original | Name or label of the processing batch |
| BodyRegion | Original | The PROTOCOL being conducted for the CT scan. |
| CPT Code | Original | Current Procedural Terminology code for billing |
| CTP Code | Original | Clinical Trial Protocol code |
| Manufacturer | Original | CT scanner manufacturer information |
| Modality | Original | Normally "CT", sometimes with "TP"... |
| NormalizedPatientAgeYears | Calculated | Patient age converted to years as float |
| PatientAge | Original | patient age as recorded, e.g. "56Y" |
| PatientID | Original | Unique patient identifier |
| PatientSex | Original | Patient gender/sex |
| Report | Original | Full radiology report text. Unstructured |
| SeriesId | Original | Unique identifier for the imaging series |
| StudyDate | Original | Date when the study was performed |
| StudyDescription | Original | Description of the imaging study |
| StudyInstanceUID | Original | DICOM study instance unique identifier |
| StudyUID | Original | Study unique identifier |
| adrenal_gland_left_findings | LLM Extracted | Sentences from the report related to left adrenal gland |
| adrenal_gland_right_findings | LLM Extracted | Sentences from the report related to right adrenal gland |
| bladder_findings | LLM Extracted | Sentences from the report related to bladder |
| bones_findings | LLM Extracted | Sentences from the report related to bones |
| colon_findings | LLM Extracted | Sentences from the report related to colon |
| kidney_left_findings | LLM Extracted | Sentences from the report related to left kidney |
| kidney_right_findings | LLM Extracted | Sentences from the report related to right kidney |
| liver_findings | LLM Extracted | Sentences from the report related to liver |
| lung_findings | LLM Extracted | Sentences from the report related to lungs |
| lymph_nodes_findings | LLM Extracted | Sentences from the report related to lymph nodes |
| nii_exists | File Status | Boolean indicating if NIfTI file exists |
| nii_file | File Path | Path to the NIfTI format CT scan file |
| pancreas_findings | LLM Extracted | Sentences from the report related to pancreas |
| parsed_reports_location | File Path | Location of parsed report files |
| portal_vein_findings | LLM Extracted | Sentences from the report related to portal vein |
| portal_vein_and_splenic_vein_findings | LLM Extracted | Incidental findings in portal and splenic veins |
| prostate_findings | LLM Extracted | Incidental findings in prostate |
| renal_findings | LLM Extracted | Incidental findings in renal system |
| report_phrased_path | File Path | Path to phrased report files |
| sacrum_findings | LLM Extracted | Incidental findings in sacrum |
| small_intestine_findings | LLM Extracted | Incidental findings in small intestine |
| spleen_findings | LLM Extracted | Incidental findings in spleen |
| stomach_findings | LLM Extracted | Sentences from the report related to stomach |
| uterus_findings | LLM Extracted | Sentences from the report related to uterus |
| split | Calculated | Dataset split designation (train/test/validation) |
| gallbladder__biliary_findings | LLM Extracted | Incidental findings in gallbladder and biliary system |
| gallbladder_findings | LLM Extracted | Incidental findings in gallbladder |
| example_id | Calculated | Unique example identifier for the dataset. A combination of the series ID and the accession number ([:-3:-1] in the file path) |