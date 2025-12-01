import pandas as pd
from argparse import ArgumentParser

def parse_raw_response(df:pd.DataFrame):
    df["raw_response"] = df.raw_response.astype(str).apply(lambda x: eval(x.replace("```json","").replace("```","").strip()))
    expand = pd.json_normalize(df["raw_response"])
    df = df.join(expand,how="inner")
    return df


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-i","--input",type=str,help="synthetic GT")
    parser.add_argument("-o","--output",type=str,help="output")
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    df = parse_raw_response(df=df)
    df.to_csv(args.output, index=False)
    df.set_index("file_path")["risk level"].to_json(f"{args.output}_risk_level.json",orient="index")

