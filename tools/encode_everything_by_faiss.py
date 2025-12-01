import os
import requests
import torch
import faiss
import numpy as np
 
import warnings
import merlin
import pandas as pd
import argparse
 
def main():
    warnings.filterwarnings("ignore")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = merlin.models.Merlin()
    
    print("Merlin model loaded successfully")
    
    model.eval()
    model.cuda()
    
    data_dir = os.path.join(os.path.dirname(merlin.__file__), "abct_data")
    cache_dir = data_dir.replace("abct_data", "abct_data_cache")

    parser = argparse.ArgumentParser(description='Encode data using Merlin model with FAISS')
    parser.add_argument('-s', '--start-index', type=int, default=0)
    parser.add_argument('-e', '--end-index', type=int, default=100)
    parser.add_argument("-b","--batch-size",type=int,default=8)
    parser.add_argument('--metadata-path', type=str, required=True, 
                        help='Path to the metadata CSV file')
    parser.add_argument("-m","--max-index",type=int,default=4000000)
    args = parser.parse_args()

    metadata_path = args.metadata_path

    metadata_df = pd.read_csv(metadata_path)

    metadata_df["example_id"] = metadata_df["nii_file"].astype("str").apply(lambda x:os.sep.join(x.split(os.sep)[-3:-1]))
    
    print(metadata_df["example_id"].head())
    metadata_df.columns = metadata_df.columns.map(str.lower)

    print(metadata_df.columns)
    metadata_df.dropna(subset=["nii_file","report"],axis=0)
    metadata_df = metadata_df[metadata_df["nii_file"].apply(lambda x: os.path.exists(x))]
    print(f"len of metadata_df now is {len(metadata_df)}")
    datalist = metadata_df[["nii_file","report"]].rename(columns={"nii_file":"image","report":"text"}).to_dict("records")

    start_index = args.start_index
    end_index = args.end_index
    batch_size = args.batch_size
    # remember that the end index is not included when slicing the list
    # verify that the last batch would be fixed
    assert end_index > start_index, "End index must be greater than start index"
    # assert (end_index - start_index)/batch_size < 1, "Last batch must be fixed"
    assert (end_index - start_index) % batch_size == 0, "Last batch must be fixed"
    assert 0 <= start_index < len(datalist), "Invalid start index"
    assert 0 < end_index <= len(datalist), "Invalid end index"
    
    datalist = datalist[start_index:end_index]
    
    dataloader = merlin.data.DataLoader(
        datalist=datalist,
        cache_dir=cache_dir,
        batchsize=batch_size,
        shuffle=True,
        num_workers=0,
    )
     
    print("DataLoader loaded successfully")

    # Initialize lists to store all embeddings and metadata
    all_image_embeddings = []
    all_text_embeddings = []
    all_similarities = []
    all_metadata = []
    all_example_ids = []

    print("Starting encoding process...")
    max_index = args.max_index
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx > max_index:
            break
        print(f"Processing batch {batch_idx + 1}...")
        
        # Get embeddings and similarities from the model
        with torch.no_grad():
            outputs = model(
                batch["image"].to(device),
                batch["text"]
            )
            batch_similarities = torch.nn.functional.cosine_similarity(outputs[0], outputs[-1],dim=1).cpu().numpy()
            batch_image_embeddings = outputs[0].cpu().numpy()
            batch_text_embeddings = outputs[-1].cpu().numpy()

        # Store batch results
        all_image_embeddings.append(batch_image_embeddings)
        all_text_embeddings.append(batch_text_embeddings)
        all_similarities.append(batch_similarities)
        
        # Store metadata including example_ids
        # Calculate batch metadata more efficiently
        batch_start_idx = batch_idx * dataloader.batchsize
        batch_end_idx = batch_start_idx + len(batch['image'])
        
        # Get relevant metadata rows for this batch
        batch_metadata_df = metadata_df.iloc[batch_start_idx:batch_end_idx]
        
        # Create batch metadata using apply function
        batch_metadata = []
        for i, (_, row) in enumerate(batch_metadata_df.iterrows()):
            batch_metadata.append({
                'scan_path': row['nii_file'],
                'text': batch['text'][i],
                'example_id': row['example_id'],
                'batch_idx': batch_idx,
                'within_batch_idx': i
            })
        
        all_metadata.extend(batch_metadata)
        all_example_ids.extend(batch_metadata_df['example_id'].tolist())
    

    # Concatenate all embeddings
    print("Concatenating all embeddings...")
    all_image_embeddings = np.vstack(all_image_embeddings)
    all_text_embeddings = np.vstack(all_text_embeddings)
    all_similarities = np.concatenate(all_similarities)

    print(f"Final shapes:")
    print(f"Image embeddings: {all_image_embeddings.shape}")
    print(f"Text embeddings: {all_text_embeddings.shape}")
    print(f"Similarities: {all_similarities.shape}")

    # Create FAISS indices
    print("Creating FAISS indices...")

    # Normalize embeddings for cosine similarity search
    faiss.normalize_L2(all_image_embeddings)
    faiss.normalize_L2(all_text_embeddings)

    # Create indices
    embedding_dim = all_image_embeddings.shape[1]
    image_index = faiss.IndexFlatIP(embedding_dim)  # Inner product for normalized vectors = cosine similarity
    text_index = faiss.IndexFlatIP(embedding_dim)

    # Add embeddings to indices
    image_index.add(all_image_embeddings.astype('float32'))
    text_index.add(all_text_embeddings.astype('float32'))

    print(f"Image index contains {image_index.ntotal} vectors")
    print(f"Text index contains {text_index.ntotal} vectors")

    # Save indices and metadata
    output_dir = f"faiss_indices_{start_index}_{end_index}"
    os.makedirs(output_dir, exist_ok=True)

    faiss.write_index(image_index, os.path.join(output_dir, "image_embeddings.index"))
    faiss.write_index(text_index, os.path.join(output_dir, "text_embeddings.index"))

    # Save embeddings as numpy arrays for later use
    np.save(os.path.join(output_dir, "image_embeddings.npy"), all_image_embeddings)
    np.save(os.path.join(output_dir, "text_embeddings.npy"), all_text_embeddings)
    np.save(os.path.join(output_dir, "similarities.npy"), all_similarities)

    # Save metadata with example_id mapping
    metadata_df_output = pd.DataFrame(all_metadata)
    metadata_df_output.to_csv(os.path.join(output_dir, "embeddings_metadata.csv"), index=False)

    # Create example_id to index mapping for fast lookups
    example_id_to_idx = {example_id: idx for idx, example_id in enumerate(all_example_ids)}
    with open(os.path.join(output_dir, "example_id_mapping.txt"), 'w') as f:
        for example_id, idx in example_id_to_idx.items():
            f.write(f"{example_id},{idx}\n")

    print(f"FAISS indices and embeddings saved to {output_dir}/")
    print(f"- image_embeddings.index: FAISS index for image embeddings")
    print(f"- text_embeddings.index: FAISS index for text embeddings") 
    print(f"- image_embeddings.npy: Raw image embeddings")
    print(f"- text_embeddings.npy: Raw text embeddings")
    print(f"- similarities.npy: Cosine similarities between paired image-text")
    print(f"- embeddings_metadata.csv: Metadata for each embedding")

    # Example: Search for similar images
    print("\n================== Example Search ==================")
    # Search for top 5 most similar images to the first image
    query_embedding = all_image_embeddings[0:1].astype('float32')
    distances, indices = image_index.search(query_embedding, 5)

    print(f"Top 5 most similar images to image 0:")
    for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        print(f"  {i+1}. Image {idx}: similarity = {dist:.4f}")

    # Search for most similar texts to the first image
    distances, indices = text_index.search(query_embedding, 5)
    print(f"Top 5 most similar texts to image 0:")
    for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        print(f"  {i+1}. Text {idx}: similarity = {dist:.4f}")


if __name__ == "__main__":
    main()
    
