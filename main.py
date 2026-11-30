



from utils.data_loader import validate_data 
from utils.matrx_operations import prepare_matrix


if __name__== "__main__":
    data_win=validate_data()
    matrix_data=prepare_matrix(data_win)
    print("matrix_data==>",matrix_data)