from models.pca_model import PCA
from models.svd_model import SVD
from utils.clustering import clustering_metrics, run_kmeans
from utils.data_loader import clean_wine_data, validate_data
from utils.errors import SpectralLearningError, handle_error
from utils.logging_config import get_application_logger
from utils.matrix_operations import prepare_matrix
from utils.visualization import plot_cumulative_variance, plot_reduced_clusters


N_COMPONENTS = 3
N_CLUSTERS = 7


def main() -> tuple:
    """Run the spectral learning workflow from the application entry point."""
    logger = get_application_logger()

    try:
        logger.info("Starting Spectral Learning workflow")
        data = validate_data()
        features, quality_labels, feature_names = clean_wine_data(data)
        X = prepare_matrix(features)

        logger.info("Starting PCA computation with %d components", N_COMPONENTS)
        pca = PCA(n_components=N_COMPONENTS)
        pca_result = pca.fit_transform(X)
        logger.info("PCA computation completed")

        logger.info("Starting SVD computation with %d components", N_COMPONENTS)
        svd = SVD(n_components=N_COMPONENTS)
        svd_result = svd.fit_transform(X)
        logger.info("SVD computation completed")

        pca_variance = pca.evaluation_variance_explained()
        svd_variance = svd.evaluation_variance_explained()

        logger.info("Starting K-means clustering")
        pca_labels, _ = run_kmeans(pca_result, n_clusters=N_CLUSTERS)
        svd_labels, _ = run_kmeans(svd_result, n_clusters=N_CLUSTERS)

        pca_metrics = clustering_metrics(pca_result, pca_labels, quality_labels)
        svd_metrics = clustering_metrics(svd_result, svd_labels, quality_labels)
        logger.info("Clustering completed")

        plot_cumulative_variance(pca_variance, svd_variance)
        plot_reduced_clusters(pca_result, pca_labels, "PCA 2D Clusters", "pca_clusters.png")
        plot_reduced_clusters(svd_result, svd_labels, "SVD 2D Clusters", "svd_clusters.png")

        print("PCA retained variance:", round(float(pca_variance.sum()), 6))
        print("SVD retained variance:", round(float(svd_variance.sum()), 6))
        print("PCA cumulative variance:", pca_variance.cumsum().tolist())
        print("SVD cumulative variance:", svd_variance.cumsum().tolist())
        print("PCA clustering metrics:", pca_metrics)
        print("SVD clustering metrics:", svd_metrics)
        print("Feature names:", feature_names)
        print("Plots saved in: outputs/")

        logger.info("Spectral Learning workflow completed successfully")
        return pca_result, svd_result

    except SpectralLearningError as error:
        print(handle_error(error))
        return (None, None)

    except Exception as error:
        print(handle_error(error))
        return (None, None)


if __name__ == "__main__":
    main()
