
import sys
# sys.path.append("/home/guy/code/petct_vl/third_party/Merlin")
try:
    from merlin.models import Merlin
    from merlin.data import DataLoader as merlin_dl
except ImportError:
    raise ImportError("could not import merlin from local folder. Check if merlin is installed in site-packages or locally")
from typing import List
import numpy as np
import torch
from tqdm import tqdm


class MerlinModel(Merlin):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def load_data(self, paths, labels):
        datalist = []
        for path in paths:
            for label in labels:
                datalist.append(
                    {
                        "image": [path],
                        "text": label,
                    }
                )
        
        dataloader = merlin_dl(
            datalist=datalist,
            batchsize=self.batch_size,
            cache_dir=None,
            shuffle=False,
            num_workers=self.num_workers,
        )

        return dataloader, datalist



    def image_text_matching(self, scan_paths: List[str], questions: List[str]):
        """image_text_matching _summary_

        Parameters
        ----------
        scan_paths : List[str]
            _description_
        questions : List[str]
            _description_

        Returns
        -------
        _type_
            List[dicts]: Datalist of objects where each key have the similarity scores and the final answer (the argmax similarity)
        """
        dataloader, datalist = self.load_data(scan_paths, questions)
        
        similarities = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Processing batches"):
                outputs = self.model(
                    batch["image"].to(self.device), 
                    batch["text"]
                    )
                image_embeddings = outputs[0]
                text_embeddings = outputs[-1]
                similarity = torch.nn.functional.cosine_similarity(image_embeddings, text_embeddings, dim=1)
                #similarity = similarity.detach().cpu().numpy()
                similarities.extend(similarity)

        # convert the similarity scores to numpy array
        similarities = np.array([similarity.cpu().numpy() for similarity in similarities])

        # append the similarity score to the datalist
        for i in range(len(datalist)):
            datalist[i]["image"] = datalist[i]["image"][0]
            datalist[i]["similarity"] = similarities[i]
            datalist[i]["answer"] = questions[np.argmax[similarities[i]]]
        
        return datalist