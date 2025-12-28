import os
import pandas as pd

def load_imdb_data(base_path):
    data = []
    #Loops through train and test folders
    for split in ["train", "test"]:
        #Loops though sentiment folders
        for sentiment in ["pos", "neg"]:
            folder = os.path.join(base_path, split, sentiment)

            if not os.path.exists(folder):
                raise FileNotFoundError(f"Missing folder: {folder}")

            #Read text files in folder
            for filename in os.listdir(folder):
                file_path = os.path.join(folder, filename)

                with open(file_path, "r", encoding = 'utf-8') as f:
                    review = f.read()
                
                #Assign correct labels to sentiment
                if sentiment == "pos":
                    label = "positive"
                else:
                    label = "negative"

                #Stores review and append data
                data.append({
                    "review": review,
                    "sentiment": label
                })
    
    #Convert data into DataFrame
    return pd.DataFrame(data)