
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
import xgboost as xgb
import mlflow, optuna

from LoadData import load_raw_data, calc_earnings_features
from pathlib import Path


#mlflow ui --host localhost --port 5500 --backend-store-uri sqlite:///mlflow.db

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Database URI (for metrics/params)
TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
# Artifact URI (for models/files) - MUST BE ABSOLUTE
# We use 'file:///' prefix for local file paths
ARTIFACT_ROOT = PROJECT_ROOT / "mlruns"
ARTIFACT_URI = f"file:///{ARTIFACT_ROOT}"

EXPERIMENT_NAME = "TradingExperiment"
# Check if experiment exists to avoid errors on re-runs
mlflow.set_tracking_uri(TRACKING_URI)
experiment_id = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

if not experiment_id:
    # If not found, create it with the specific artifact location
    experiment_id = mlflow.create_experiment(name=EXPERIMENT_NAME, artifact_location=ARTIFACT_URI)

# Set the experiment as active
mlflow.set_experiment(EXPERIMENT_NAME)



mlflow.xgboost.autolog(
    log_input_examples=True,     # you can let this be True if you want
    log_model_signatures=True    # we’ll log signature manually
)

USE_GPU = False
N_TRIALS = 3  # Optuna trials
ES_ROUNDS = 50  # early stopping rounds

X_cols = ['eps_estimate', 'eps_actual', 'eps_surprise_pct', 'Adj Close_before_report']
def create_train_dest_dfs(df, y_col):
    y = df.loc[:, y_col]
    X = df.loc[:, X_cols]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    # Prepare DMatrix format
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)

    return {'X_train': X_train,
            'X_test' : X_test,
            'y_train' : y_train,
            'y_test':y_test,
            'Dtrain': dtrain,
            'Dtest': dtest
            }

maes = []

prices, earnings, financials = load_raw_data()

df = calc_earnings_features(earnings, prices)
test_train_dict = create_train_dest_dfs(df, 'Y pct')

def objective(trial):

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:

        params = {
            "objective": "reg:squarederror",
            "tree_method": "gpu_hist" if USE_GPU else "hist",
            "random_state": 42,
            "n_jobs": -1,

            #TODO why log sometimes used sometimes not
            # search space
            #"n_estimators": trial.suggest_int("n_estimators", 10, 800), # TODO renamed to num_boost_round, is that correct?
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 1, 20),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
            "max_bin": trial.suggest_int("max_bin", 64, 256),
            # XGBoost 3.x: ES & eval metric in CONSTRUCTOR
            #"early_stopping_rounds": ES_ROUNDS,
            "eval_metric": "mae",
        }
#    mlflow.log_params(params)


        #Todo what is the eval set?
        model = xgb.train(dtrain=test_train_dict['Dtrain'],
                          params = params,
                          num_boost_round=trial.suggest_int("num_boost_round", 10, 800),
                          evals=[(test_train_dict['Dtrain'], 'train'), (test_train_dict['Dtest'], 'test')],
                          early_stopping_rounds =  ES_ROUNDS, #TODO co robią early stopping rounds?
                          verbose_eval=False)

        # signature = infer_signature(test_train_dict['X_train'], test_train_dict['y_train'])
        # mlflow.xgboost.log_model(
        #     xgb_model=model,
        #     name="xgb_model_trial",
        #     input_example=test_train_dict['X_train'].head(5),
        #     signature=signature,
        # )


        pred = model.predict(test_train_dict['Dtest'])
        error = mean_absolute_error(test_train_dict['y_test'], pred)

        #mlflow.log_metrics({"error": error})
        # Log the model file
        #mlflow.xgboost.log_model(model, name="xgb_model")
        # Make it easy to retrieve the best-performing child run later
        trial.set_user_attr("run_id", child_run.info.run_id)


        # #TODO what is this prunning
        # #trial.report(float(np.mean(maes)))
        # if trial.should_prune():
        #     print(f"[Trial {trial.number}]")
        #     raise optuna.TrialPruned()
        #
        # #TODO what is the point of calculating average over trials, arent we looking for a trial with best params?
        # mean_mae = float(np.mean(maes))
        # print(f"[Trial {trial.number}] DONE • mean MAE={mean_mae:.4f}")

        return error

with mlflow.start_run(run_name="stock prediction study") as run:

    # Log the experiment settings
    mlflow.log_param("n_trials", N_TRIALS)
    mlflow.set_tag("Model_Type", "XGBoost")
    mlflow.set_tag("Tuning_Library", "Optuna")
    mlflow.set_tag("Objective_Metric", "MAE")

    study = optuna.create_study(direction="minimize", study_name='xgb_tune_stock_pred')
    study.optimize(objective, n_trials=N_TRIALS)
    # Log the best trial and its run ID
    # mlflow.log_metrics({"best_error": study.best_value})
    # if best_run_id := study.best_trial.user_attrs.get("run_id"):
    #     mlflow.log_param("best_child_run_id", best_run_id)
    #
    # # FIND the artifact URI from the best child run
    # best_run_path = f"runs:/{best_run_id}/model"
    #
    # # Manually register the model from the best run artifact location
    # mlflow.register_model(
    #     model_uri=best_run_path,
    #     name="XGBoost_Earnings_Predictor_FINAL"  # Use your desired model name
    # )
#
# def optuna_cb(study, trial):
#     if trial.state.name == "Complete":
#         msg = f"[Optuna] trial {trial.number} done • value={trial.value:.4f} • best={study.best_value:.4f}"
#     else:
#         msg = f"[Optuna] trial {trial.number} state={trial.state}"
#     print(msg)
#
#
# pruner  = optuna.pruners.HyperbandPruner()
# sampler = optuna.samplers.TPESampler(seed=42, multivariate=True)
#
#
#     study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
#     t0 = time.time()
#     study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False, callbacks=[optuna_cb])
#     print(f"Optuna finished in {time.time()-t0:.1f}s • best={study.best_value:.4f}")
#
#     mlflow.log_params(study.best_params)
#     mlflow.log_metric("cv_mae_global_fast", study.best_value)
#
#     # # ---- Final evaluation with best params only (2-week holdout) ----
#     # best_params = {
#     #     **study.best_params,
#     #     "objective": "reg:squarederror",
#     #     "tree_method": "gpu_hist" if USE_GPU else "hist",
#     #     "random_state": 42,
#     #     "n_jobs": -1,
#     #     "early_stopping_rounds": ES_ROUNDS,
#     #     "eval_metric": "mae",
#     # }