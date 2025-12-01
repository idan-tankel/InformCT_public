
from datasets import Dataset

def expand_dataset(dataset: Dataset) -> Dataset:
    """
    Efficiently expand dataset by analyzing features structure upfront.
    """
    current_dataset = dataset
    
    # Keep processing until no more complex features
    while True:
        # Find features that need processing
        list_features = []
        has_dict_features = False
        
        for name, feature in current_dataset.features.items():
            if isinstance(feature, list):
                list_features.append(name)
            elif isinstance(feature, dict):
                has_dict_features = True
        
        # If no complex features, we're done
        if not list_features and not has_dict_features:
            break
        
        # Flatten all dict structures first
        if has_dict_features:
            current_dataset = current_dataset.flatten()
        
        # Explode list features
        for feature in list_features:
            if feature in current_dataset.column_names:
                current_dataset = _explode_feature(current_dataset, feature)
    
    return current_dataset

def _explode_feature(dataset: Dataset, feature_name: str) -> Dataset:
    """
    Explode a list feature in the dataset.
    """
    if feature_name not in dataset.column_names:
        return dataset
    
    # Convert to pandas DataFrame
    df = dataset.to_pandas()
    
    # Explode the list column
    df = df.explode(feature_name).reset_index(drop=True)
    
    # Convert back to dataset
    return Dataset.from_pandas(df)



def recursive_expand(features_to_process,current_dataset):
    while features_to_process:
        for feature in features_to_process:
            if feature in current_dataset.column_names:
                # Get the first non-null example to inspect the structure
                if hasattr(current_dataset.features[feature], 'feature') and current_dataset.features[feature].feature is not None:
                    # This is a Sequence type, get sample from the inner feature
                    sample_data = None
                    for i in range(len(current_dataset)):
                        if current_dataset[i][feature] is not None and len(current_dataset[i][feature]) > 0:
                            sample_data = current_dataset[i][feature][0]
                            break
                elif hasattr(current_dataset.features[feature], 'dtype'):
                    # This is a simple Value type, skip processing
                    features_to_process.remove(feature)
                    continue
                else:
                    # Get sample data for other feature types
                    sample_data = None
                    for i in range(len(current_dataset)):
                        if current_dataset[i][feature] is not None:
                            sample_data = current_dataset[i][feature]
                            break
                
                if sample_data is not None:
                    if isinstance(sample_data, dict):
                        # For dict type, use dataset.flatten()
                        print(f"Flattening dict feature: {feature}")
                        current_dataset = current_dataset.flatten()
                        
                        # Add new nested features to process
                        new_features = [col for col in current_dataset.column_names 
                                    if col.startswith(f"{feature}.") and col not in features_to_process]
                        features_to_process.extend(new_features)
                        # Remove the parent feature since we've drilled down into its components
                        if feature in features_to_process:
                            features_to_process.remove(feature)
                        
                    elif isinstance(sample_data, list):
                        # For list type, convert to pandas and explode
                        print(f"Exploding list feature: {feature}")
                        
                        # Convert to pandas DataFrame
                        df = current_dataset.to_pandas()
                        
                        # Explode the list column
                        df = df.explode(feature).reset_index(drop=True)
                        # Convert back to dataset
                        current_dataset = Dataset.from_pandas(df)
                        
                    # If the exploded feature contains dicts, add it back for processing
                    # that will stay, since the multilvalued column would be a column of dicts
                    # and the feature is still under going process (that is overriding vlauess)
                # Check if the exploded items are still complex objects
    return current_dataset
