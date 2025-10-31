import pandas as pd
import torch 
from torch.utils.data import Dataset, DataLoader

class SmokeDataset(Dataset):

    def __init__(self, data: list):
        super().__init__()
        self.data = data

    def __getitem__(self, index):
        return self.data[index]
    
    def __len__(self):
        return len(self.data)
    
def one_hot_encode(x, classes: list) -> list:
    try:
        enc = [0] * len(classes)
        idx = classes.index(x)
        enc[idx] = 1
        return enc 
    except Exception as ex:
        print(f"Failed to encode {x} with classes {classes}")
        raise ex

def add_one_hot_encoding(df: pd.DataFrame, values: list, prefix: str = "") -> pd.DataFrame:
    if prefix: prefix = prefix + "_"
    classes = sorted(list(set(values)))
    columns = [f"{prefix}is_{cls}" for cls in classes]
    encs = []
    for val in values:
        enc = one_hot_encode(val, classes)
        encs.append(enc)
    df[columns] = encs
    return df

def normalize(df: pd.DataFrame) -> pd.DataFrame:
    mean = df.mean()
    std = df.std() + 1e-8
    return (df-mean)/std 

def prepare(df: pd.DataFrame) -> pd.DataFrame:
    gender = df["gender"].tolist()
    tartar = df["tartar"].tolist()
    df = df.drop(["ID", "gender", "tartar", "oral"], axis=1)
    df = add_one_hot_encoding(df, gender, "gender")
    df = add_one_hot_encoding(df, tartar, "tartar")
    df = normalize(df)
    return df

def prepare_dataset(x: pd.DataFrame, y: pd.DataFrame, ratio: float) -> SmokeDataset:
    x = prepare(x).values
    y = y["smoking"].tolist()
    data = []
    for x_elem, y_elem in zip(x, y):
        data.append([
            torch.tensor(x_elem, dtype=torch.float32),
            torch.tensor(y_elem, dtype=torch.float32)
        ])
    return SmokeDataset(data[:int(len(data)*ratio)])

def load_datasets(train_ratio: float, test_ratio: float) -> list[Dataset]:
    train_x = pd.read_csv("competition_format/x_train.csv")
    train_y = pd.read_csv("competition_format/y_train.csv")
    
    print("total train len", len(train_x))
    train_dataset = prepare_dataset(train_x, train_y, train_ratio)
    print("loaded train len", len(train_dataset))

    test_x = pd.read_csv("competition_format/x_test.csv")
    test_y = pd.read_csv("competition_format/y_test.csv")
    print("total test len", len(test_x))
    test_dataset = prepare_dataset(test_x, test_y, test_ratio)
    print("loaded test len", len(test_dataset))

    return train_dataset, test_dataset