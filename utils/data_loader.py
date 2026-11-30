import pandas as pd
from pathlib import Path 
# from matrx_operations import prepare_matrix

PROJECT_PATH= Path(__file__).resolve().parent.parent
DIR_DATA=PROJECT_PATH/"data"



def load_and_combine_wine_data():
    red=pd.read_csv(DIR_DATA/"winequality-red.csv",sep=";")
    white=pd.read_csv(DIR_DATA/"winequality-white.csv",sep=";")
    print("red==>",red.shape)
    print("white==>",white.shape)

    # red["wine_type"] = "red"
    # white["wine_type"] = "white"
    data_win=pd.concat([red,white],ignore_index=True)
    
    print("win_data==>",data_win.shape)
    print(data_win.head(5))
    data_win.to_csv(DIR_DATA/"wine_quality.csv",index=False)

def load_wine_data():
    data_win=pd.read_csv(DIR_DATA/"wine_quality.csv")
    print("win_data==>",data_win.shape)
    print(data_win.head(5))
    print(data_win.shape)
    return data_win


def check_missing_values(data):
    print("\n--- Checking for missing values and types in the dataset... ---\n")
    print("Data types:\n",data.dtypes)
    missing_values=data.isna().sum()
    for col in data.columns:
        if missing_values[col]>0:
            print(f"Column {col} has {missing_values[col]} missing values.")
    print("Total Missing values:\n",missing_values)
    
    
def check_data_distribution(data):
    print("\n--- Checking data distribution... ---\n")
    print(data.describe())
    print("\nData distribution by quality:\n",data['quality'].value_counts())
    # print("\nData distribution by type:\n",data['wine_type'].value_counts())
    print("\nData duplicated values:\n",data.duplicated().sum())
    print("\nData duplicated rows:\n",data[data.duplicated()].count())


def validate_data():
    if not (DIR_DATA/"wine_quality.csv").exists():
        load_and_combine_wine_data()
        
    data_win=load_wine_data()
    check_missing_values(data_win)
    check_data_distribution(data_win)
    return data_win
    
    
    


if __name__ == "__main__":
    load_and_combine_wine_data()
    validate_data()
    # load_and_combine_wine_data()