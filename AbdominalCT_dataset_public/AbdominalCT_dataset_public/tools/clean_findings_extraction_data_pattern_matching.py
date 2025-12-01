import pandas as pd
from ast import literal_eval

# Example usage:
df = pd.read_csv("files/metadata/latest_cleaned.csv")
df.dropna(subset=["nii_file"], inplace=True)
df.query('nii_file != "nan.nii"', inplace=True)

def eval_list(x,replacement_list):
    if not pd.isna(x):
        try:
            values = literal_eval(x)
            # print(values[0])
            if len(values) == 1 and values[0] in replacement_list:
                return pd.NA
            else:
                # could be also normal in the middle of the list
                values = [v for v in values if v.strip(' "\'') not in replacement_list]
                if len(values) == 0:
                    return pd.NA
                else:
                    return str(values)
        except (ValueError, SyntaxError):
            return x
    else:
        return pd.NA

COLUMNS_LIST = [c for c in df.columns if c.endswith("_findings")]
PHRASES_TO_FIX = [
    'doesn\'t appear',
    'doesnt appear',
    'normal',
    'nan',
    'Sure, please provide the medical text for analysis',
    'Please provide the medical text for analysis.',
    'Certainly! Please provide the medical text you would like me to analyze.',
    'Sure, please provide the medical text you would like me to analyze.'
                  ]
# PHRASES_TO_FIX = []
for c in COLUMNS_LIST:
    df[c] = df[c].apply(lambda x: eval_list(x, PHRASES_TO_FIX))
    print(df[c].value_counts(normalize=True, dropna=False).apply(lambda x: round(x * 100, 2)).head(5).to_json(indent=4))
df.to_csv("files/metadata/latest_cleaned_v2.csv", index=False)

# labels_df =
