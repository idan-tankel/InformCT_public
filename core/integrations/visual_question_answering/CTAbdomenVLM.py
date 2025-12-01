import sys
import os
import torch
from typing import List
import numpy as np
import warnings
from tqdm import tqdm

# sys.path.append('/home/guy/code/IncidentalFindings-RAG-VLM/third_party/Merlin')
import merlin
from merlin.data import DataLoader

warnings.filterwarnings("ignore")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def ensure_same_device(model, *tensors):
    """Ensure model and tensors are on the same device"""
    model_device = next(model.parameters()).device
    return [tensor.to(model_device) if hasattr(tensor, 'to') else tensor for tensor in tensors]

class CTAbdomenVLM:
    def load_model(self):
        raise NotImplementedError("Subclasses should implement this method")

    def image_text_matching(self, nifti_image_path: str, questions: List[str]):
        raise NotImplementedError("Subclasses should implement this method")

class MerlinCTAbdomenVLM(CTAbdomenVLM):
    def __init__(self, batch_size: int = 8, num_workers: int = 4):
        self.model = None
        self.set_heyparams(batch_size=batch_size, num_workers=num_workers)
        self.load_model()

    def load_model(self):
        self.model = merlin.models.Merlin()
        self.model.eval()
        self.model = self.model.to(device)
        print("Merlin model loaded successfully")

    def set_heyparams(self, batch_size: int, num_workers: int):
        """_summary_

        Args:
            batch_size (int): _description_
            num_workers (int): _description_
        """        
        self.batch_size = batch_size
        self.num_workers = num_workers

    def load_data(self, paths, labels):
        datalist = []
        # if the paths or labels are accidently strings, change them back to lists
        if isinstance(paths, str):
            paths = [paths]
        if isinstance(labels,str):
            labels = [labels]
        for path in paths:
            # validate that the path exists.....otherwise dataloader runtime error would be triggered
            if not os.path.exists(path):
                # continue
                # skipping this file
                raise FileNotFoundError(f"Path {path} does not exist")
            for label in labels:
                datalist.append(
                    {
                        "image": [path],
                        "text": label,
                    }
                )
        
        dataloader = DataLoader(
            datalist=datalist,
            batchsize=self.batch_size,
            cache_dir=None,
            shuffle=False,
            num_workers=self.num_workers,
        )

        return dataloader, datalist


    def image_text_matching(self, nifti_image_paths: str, questions: str):
        """
        Expected input:
        nifti_image_paths: List[str]
        questions: List[str]
        """
        dataloader, datalist = self.load_data(nifti_image_paths, questions)
        
        
        similarities = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Processing batches"):
                outputs = self.model(
                    batch["image"].to(device), 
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
        
        return datalist

class FTMerlinCTAbdomenVLM(MerlinCTAbdomenVLM):
    pass

# Example usage
if __name__ == "__main__":
    model = MerlinCTAbdomenVLM()
    model.load_model()

    # Load a sample NIfTI image
    data_dir = os.path.join(os.path.dirname(merlin.__file__), "abct_data")
    nifti_image_path = "third_party/Merlin/merlin/abct_data/image1.nii.gz"

    # Define questions
    questions = [
        "Is there a pericardial cyst?",
        "Is the liver normal?",
        "Are there any renal calculi?"
    ]

    # Perform image-text matching
    similarity = model.image_text_matching(nifti_image_path, questions[0])
    print(f"Similarity scores: {similarity}")