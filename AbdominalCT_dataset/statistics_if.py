# calculate the amount of "incidetal" findings
#first,let's get the amounnt of nontrivial extracted finding for each anatomy
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
df = pd.read_csv("files/metadata/latest_cleaned.csv")
available_protocols = df.BodyRegion.apply(lambda x:x.lower()).unique()
COLUMNS_TO_TEST = [c for c in df.columns if c.endswith("_findings")]
COLUMNS_TO_PLOT = [c for c in df.columns if c.endswith("_findings") and c.split("_")[0] in available_protocols]
df.drop_duplicates(subset=(["Report"] + COLUMNS_TO_TEST),inplace=True)
result = df.groupby('BodyRegion')[COLUMNS_TO_PLOT].apply(lambda x: x.notnull().sum())
result.rename(columns={c:"_".join(c.split("_")[:-1]) for c in result.columns}, inplace=True)
result = result.sort_index().sort_index(axis=1)
# Add sum row to the result
result.loc['Total'] = result.sum()
cm = sns.light_palette("lightgray", as_cmap=True)

# Create two separate heatmaps - one for ABDOMEN with different styling
fig, ax = plt.subplots(figsize=(12, 8))

# First, plot all data with the green colormap
sns.heatmap(result, cmap=cm, annot=True, fmt="d", cbar_kws={'label': 'Count'}, ax=ax)

# Then overlay ABDOMEN rows with a different colormap (light gray/blue)

mask = pd.DataFrame(True, index=result.index, columns=result.columns)
mask.loc[(result.index != "ABDOMEN") & (result.index != "Total")] = False

cm_abdomen = sns.light_palette("green", as_cmap=True)

sns.heatmap(result, cmap=cm_abdomen, annot=True, fmt="d", 
           mask=mask, cbar=False, ax=ax,
           annot_kws={'color': 'black', 'weight': 'bold'})

import matplotlib.pyplot as plt
plt.title("Nontrivial Incidental Findings Distribution by protocol; Entire dataset")
plt.ylabel('Original protocol - BodyRegion')
plt.xlabel("non trivial Finding count")
plt.savefig('heatmap.png', dpi=600, bbox_inches='tight')
plt.show()

result.style.background_gradient(cmap=cm)
fig, ax = plt.subplots(figsize=(16, 14))

# Create mask for ABDOMEN rows to leave them uncolored
mask_1d = result.index == "ABDOMEN"

# Apply mask to styled result - subset should specify rows to exclude
non_abdomen_rows = result.index[~mask_1d]
result_styled = result.style.background_gradient(cmap=cm, subset=pd.IndexSlice[non_abdomen_rows, :])
# result_styled.to_excel('styled_result.xlsx', engine='openpyxl')

# Create a new heatmap for the styled result
