import os



def prompt_caption(label_name, report_summary, prompt_folder_path):
    # from prompt_folder extract init.txt, final.txt:
    with open(os.path.join(prompt_folder_path, "init.txt"), "r") as f:
        init = f.read()
    with open(os.path.join(prompt_folder_path, "final.txt"), "r") as f:
        final = f.read()

    # read report{ii}.txt and caption{ii}.txt, where ii is index from 0 to possibly many:
    example_reports = []
    example_captions = []
    example_labels = []
    for ii in range(1, 10):
        report_path = os.path.join(prompt_folder_path, f"report_{ii}.txt")
        caption_path = os.path.join(prompt_folder_path, f"caption_{ii}.txt")
        label_path = os.path.join(prompt_folder_path, f"label_{ii}.txt")
        if os.path.exists(report_path):
            with open(report_path, "r") as f:
                report = f.read()
                example_reports.append(report)
            with open(label_path, "r") as f:
                label = f.read()
                example_labels.append(label)
            with open(caption_path, "r") as f:
                caption = f.read()
                example_captions.append(caption)
        else:
            break


    messages = [
        {"role": "user",
         "content": f"{init}"
         },
        {"role": "assistant",
            "content": f"Ok. Can you please provide the first example?"
         },
        {"role": "user",
         "content": f"Sure. Report is: \n {example_reports[0]}:. Label name is: \n {example_labels[0]}. Caption is: \n {example_captions[0]}"
        },
        {"role": "assistant",
            "content": f"Thanks. Can you please provide the second example?"
         },
        {"role": "user",
         "content": f"Sure. Report is: \n {example_reports[1]}:. Label name is: \n {example_labels[1]}. Caption is: \n {example_captions[1]}"
         },
        {"role": "assistant",
         "content": f"Thanks. I got your examples. "
         },
        {"role":"user",
         "content": f"Now, to your task. Report is: {report_summary}. Label name is: {label_name}. {final}"
        }
    ]
    return messages

# main
if __name__ == '__main__':
    prompt_folder = "files/prompts/prompt_v1"
    label_name = "label_name"
    report_summary = "report_summary"
    messages = prompt_caption(label_name, report_summary, prompt_folder)
    print(messages)
