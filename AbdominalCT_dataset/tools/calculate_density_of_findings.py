import pandas as pd

def get_word_count(value):
    """Count words in a value, return 0 for non-strings"""
    if pd.isna(value) or not isinstance(value, str):
        return 0
    return len(str(value).split(" "))

# Filter each column before value_counts
def get_top_2_one_two_words(df, columns_list):
    results = {}
    
    for col in columns_list:
        # Filter to only 1-2 word values
        # mask = df[col].apply(lambda x: 0 <= get_word_count(x) <= 2)
        # filtered_series = df[col][mask]
        
        # Get value counts of filtered data
        results[col] = df[col].value_counts(normalize=True, dropna=False).apply(lambda x:round(x*100,2)).to_json(indent=4)
    
    return results

# Example usage:
df = pd.read_csv("files/metadata/latest_cleaned.csv").query("split == 'test'")

COLUMNS_LIST = [c for c in df.columns if c.endswith("_findings")]
filtered_results = get_top_2_one_two_words(df, COLUMNS_LIST)
filtered_results_df = pd.DataFrame.from_dict(filtered_results, orient='index')
filtered_results_df.to_json("top_2_one_two_words_findings.json",orient="index",indent=4)
print("Top 2 one or two word findings saved to 'top_2_one_two_words_findings.json'")