
from utils.data_loader import validate_data 
from utils.matrx_operations import prepare_matrix
from models.svd_model import SVD


if __name__== "__main__":
    data_win=validate_data()
    matrix_data=prepare_matrix(data_win.drop(columns=["quality"]))
    svd_model=SVD(n_components=2)
    reduced_data=svd_model.fit_transform(matrix_data)
    print("feature matrix shape:",matrix_data.shape)
    print("reduced data shape:",reduced_data.shape)
    print("variance explained:",svd_model.evaluation_variance_explained())