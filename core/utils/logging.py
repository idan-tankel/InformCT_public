import os
import pandas as pd
import json

def write_results_to_a_file(results,file_path):
    mode = "a" if os.path.exists(file_path) else "w"
    if mode == "w":
        if type(results) == list:
            pd.DataFrame(results).to_json(file_path,orient="records",indent=4)
        elif type(results) == dict:
            pd.DataFrame([results]).to_json(file_path,orient="records",indent=4)
    else:
        with open(file_path,mode) as f:
            try:
                if type(results) == list:
                    json.dump(results, f, indent=4)
                elif type(results) == dict:
                    json.dump([results], f, indent=4)
            except TypeError:
                f.write(str(results))
