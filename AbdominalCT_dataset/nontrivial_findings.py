# calculate the amount of "incidetal" findings
#first,let's get the amounnt of nontrivial extracted finding for each anatomy
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def main():
    df = pd.read_csv("files/metadata/latest_cleaned.csv")
    findings_columns = [c for c in df.columns if c.endswith("_findings")]
    df.drop_duplicates(subset=(["Report"] + findings_columns), inplace=True)
    non_trivial_findings = df[findings_columns].apply(lambda x: x.notnull().sum())
    # Convert to percentages
    non_trivial_percentages = ((non_trivial_findings / len(df)) * 100).round(2)

    non_trivial_percentages.sort_values(ascending=False, inplace=True)
    # Create bar chart
    plt.figure(figsize=(12, 6))
    non_trivial_percentages.plot(kind='bar', color='skyblue', edgecolor='black')
    plt.xlabel('Anatomy Findings')
    plt.ylabel('Percentage of Reports (%)')
    plt.title('Percentage of Non-Trivial Findings by Anatomy out of the Total Reports. Current Test Set. Two series/images that refer for the same report would have the same GT findings, and therefore they were duplicated.')
    plt.xticks(range(len(non_trivial_percentages)), [c.replace("_findings","") for c in non_trivial_percentages.index.to_list()], rotation=45, ha='right')

    # Add value labels on bars
    for i, v in enumerate(non_trivial_percentages):
        plt.text(i, v + 0.5, f'{v:.1f}%', ha='center')

    plt.tight_layout()
    plt.savefig("plots/non_trivial_findings_by_anatomy.png", dpi=600, bbox_inches='tight')

if __name__ == "__main__":
    main()