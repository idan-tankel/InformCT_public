---
layout: default
title: IFS Annotations Schema
---

# IFS Annotations Schema

In order to deal with the complex LLM response, we use pd.json_normalize, pydantic model for expantions and other data manipulations to "flatten" all the data.

A single row in the results CSV represent ONE LESION, i.e the `file_path` in the output is not necessarily unique, as a single CT scan report can have multiple lesions, and the data is exploded.


Also, take into account that we have multiple files for each *organ*, since there are guidelines specifications regarding the patient risk factors, and things that changes the ground truth.



| Field Name | Description |
|------------|-------------|
| `file_path` | Path to the Nifti file |
| `PatientAge` | Age of the patient in years |
| `raw_response` | Original LLM response data, should be a json string |
| `parsed_response.ground_truth` | The suggested ground truth |
| `parsed_response.recommendation` | Clinical recommendation |
| `parsed_response.explanation` | Detailed explanation |
| `parsed_response.decision_tree_path` | Path through decision tree |
| `parsed_response.organ` | Affected organ |
| `parsed_response.is_patient_information_required` | Whether patient info is needed |
| `parsed_response.patient_high_risk_factors` | High risk factors for patient |
| `parsed_response.patient_low_risk_factors` | Low risk factors for patient |
| `parsed_response.risk_level` | Overall risk assessment level |
| `parsed_response.patient_lesion.patient_lesion_size` | Size of patient lesion |
| `parsed_response.patient_lesion.patient_lesion_units` | Units for lesion measurement |
| `parsed_response.patient_lesion.patient_lesion_size_category` | Category of lesion size |




As we said earlier, a different instruction to the LLM agent would give a different structured output. 