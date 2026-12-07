import numpy as np

from smhi_dataloader import ClimateDataBuilder, parse_config



config_path = '/scratch/project_465002687/sirius/src/configs/inference_sets/historical_historical_r2.toml'
date_config = parse_config(config_path=config_path, config_keyword="dates")
preprocessing_config = parse_config(config_path=config_path, config_keyword="preprocessing")
predictor_config = parse_config(config_path=config_path, config_keyword="predictors")
regridded_predictor_config = parse_config(config_path=config_path, config_keyword="regridded")
static_features_config = parse_config(config_path=config_path, config_keyword="static_features")
target_config = parse_config(config_path=config_path, config_keyword="targets")

data_builder = ClimateDataBuilder(
    date_config=date_config,
    preprocessing_config=preprocessing_config,
    predictor_config=predictor_config,
    regridded_predictor_config=regridded_predictor_config,
    static_features_config=static_features_config,
    target_config=target_config
)

data_builder.build_training_set()
indeces = np.sort(np.concatenate([data_builder.train_idx, data_builder.val_idx, data_builder.infer_idx]))

data_builder.write_preprocessed_data(indeces)
