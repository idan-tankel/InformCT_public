The other file in this folder, the `gt.csv`, contain a version of the synthetic ground truth, where the LLM ins instructed to give a structured output (which is mostly present). Later on, it would be automatically parsed. However, this is not *semantically* verified vs. the original report.

In a later pipeline (the one we had used eventually for some downstream tasks, as well as the IF task), the GT generation agent has both syntax tests (using Pydantic framework) and semantic tests (using medical knowledge based rules, access to the original reports and the decision tree). If there is an error in the GT generation process, it would REGENERATE the ground truth for the specific case.

