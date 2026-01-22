# %% [markdown]
# # 코드

# %%
import pandas as pd
import numpy as np
import xgboost as xgb
import tensorflow as tf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, Activation, Add, GlobalAveragePooling1D, Dense, Multiply, Reshape, Dropout, LSTM
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.svm import SVR

# %%
RANDOM_STATE = 42

# XGBoost 하이퍼파라미터
XGB_PARAMS = {
    'objective': 'reg:absoluteerror',  
    'eval_metric': 'mae',              
    'random_state': RANDOM_STATE,
    'n_estimators': 285,
    'learning_rate': 0.03,
    'max_depth': 6,
    'subsample': 0.55,
    'colsample_bytree': 0.85,
    'min_child_weight': 5,
    'gamma': 0.2
}

# CNN 하이퍼파라미터
CNN_PARAMS = {
    'train_epochs': 100,
    'batch_size': 32,
    'dropout_rate': 0.3,
    'initial_kernel_size': 5,
    'kernel_size_block1': 3,
    'kernel_size_block2': 3,
    'kernel_size_block3': 1,
    'filter_1': 64,
    'filter_2': 128
}

# MLP 하이퍼파라미터
MLP_PARAMS = {
    'dense_units1': 128,
    'dense_units2': 64,
    'dropout_rate': 0.3,
    'train_epochs': 100,
    'batch_size': 32
}

# LSTM 하이퍼파라미터
LSTM_PARAMS = {
    'lstm_units1': 64,
    'lstm_units2': 32,
    'dropout_rate': 0.3,
    'train_epochs': 100,
    'batch_size': 32
}

# LGBM 하이퍼파라미터
LGBM_PARAMS = {
    'random_state': RANDOM_STATE,
    'n_estimators': 100,
    'learning_rate': 0.1,
    'max_depth': 6
}

# SVR 하이퍼파라미터
SVR_PARAMS = {
    'kernel': 'rbf',
    'C': 1.0,
    'epsilon': 0.1
}

# %%
##############################################
# 1. 데이터 로드 및 전처리
##############################################

df = pd.read_csv('train.csv')
test_df = pd.read_csv("test.csv")

# 파생 변수 추가
df['Shucked_Weight_Ratio'] = (df['Shucked Weight'] / df['Weight'])**2

# 파생 변수 추가
test_df['Shucked_Weight_Ratio'] = (test_df['Shucked Weight'] / test_df['Weight']) **2

# 로그 변환 (왜도 보정)
log_cols = ['Weight','Shucked Weight', 'Viscera Weight', 'Shell Weight']
for col in log_cols:
    df[col] = np.log1p(df[col])
    test_df[col] = np.log1p(test_df[col])

# 지수 변환
exp_cols = ['Length', 'Height','Diameter']
for col in exp_cols:
    df[col] = np.expm1(df[col])
    test_df[col] = np.expm1(test_df[col])

df = df.drop(columns=['id','Weight'])
test_df = test_df.drop(columns=['id','Weight'])

y = df['Age']
X = df.drop(columns=['Age'])
test = test_df.copy()

X_vif = pd.get_dummies(X, columns=['Sex'], drop_first=False).astype(float)
vif_raw = pd.DataFrame({
    "feature": X_vif.columns,
    "VIF Factor": [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
})
print("전처리 전 VIF:")
print(vif_raw)


categorical_features = ['Sex']
numeric_features = [col for col in X.columns if col not in categorical_features]
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(), categorical_features)
    ]
)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


X_train_transformed = preprocessor.fit_transform(X_train)
X_test_transformed = preprocessor.transform(X_test)
test_transformed = preprocessor.transform(test)

# %%
print(X.shape,y.shape,test.shape)

# %%
##############################################
# 2. XGBoost 모델 학습 및 평가
##############################################
xgb_model = xgb.XGBRegressor(**XGB_PARAMS)
xgb_model.fit(X_train_transformed,np.log1p(y_train))

y_pred_xgb = xgb_model.predict(X_test_transformed)
y_pred_xgb = np.maximum(1,np.expm1(y_pred_xgb))
mae_xgb = mean_absolute_error(y_test, y_pred_xgb)

r2_xgb = r2_score(y_test, y_pred_xgb)
print("\n=== XGBoost ===")
print("XGBoost 테스트 MAE:", mae_xgb)
print("XGBoost 테스트 R2 Score:", r2_xgb)

# %%
X_train_cnn = np.expand_dims(X_train_transformed, axis=2)
X_test_cnn = np.expand_dims(X_test_transformed, axis=2)

def se_block(input_tensor, ratio=16):
    channel_axis = -1
    filters = int(input_tensor.shape[channel_axis])
    se = GlobalAveragePooling1D()(input_tensor)
    se = Dense(filters // ratio, activation='relu')(se)
    se = Dense(filters, activation='sigmoid')(se)
    se = Reshape((1, filters))(se)
    return Multiply()([input_tensor, se])

def residual_se_block(x, filters, kernel_size, strides=1, use_se=True):
    shortcut = x
    x = Conv1D(filters, kernel_size, padding='same', strides=strides)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv1D(filters, kernel_size, padding='same')(x)
    x = BatchNormalization()(x)
    if use_se:
        x = se_block(x, ratio=16)
    if shortcut.shape[-1] != filters or strides != 1:
        shortcut = Conv1D(filters, kernel_size=1, padding='same', strides=strides)(shortcut)
        shortcut = BatchNormalization()(shortcut)
    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    return x


input_shape = (X_train_cnn.shape[1], X_train_cnn.shape[2]) 
inputs = Input(shape=input_shape)
x = Conv1D(CNN_PARAMS['filter_1'], kernel_size=CNN_PARAMS['initial_kernel_size'], padding='same', strides=1, activation='relu')(inputs)
x = BatchNormalization()(x)
x = residual_se_block(x, filters=CNN_PARAMS['filter_1'], kernel_size=CNN_PARAMS['kernel_size_block1'], strides=1, use_se=True)
x = residual_se_block(x, filters=CNN_PARAMS['filter_2'], kernel_size=CNN_PARAMS['kernel_size_block2'], strides=2, use_se=True)  
x = residual_se_block(x, filters=CNN_PARAMS['filter_2'], kernel_size=CNN_PARAMS['kernel_size_block3'], strides=1, use_se=True)
x = GlobalAveragePooling1D()(x)
x = Dense(64, activation='relu')(x)
x = Dropout(CNN_PARAMS['dropout_rate'])(x)
outputs = Dense(1)(x) 
cnn_model = Model(inputs, outputs)
cnn_model.compile(optimizer='adam', loss='mae')

early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
history = cnn_model.fit(X_train_cnn, np.log1p(y_train),
                        epochs=CNN_PARAMS['train_epochs'],
                        batch_size=CNN_PARAMS['batch_size'],
                        validation_data=(X_test_cnn, np.log1p(y_test)),
                        callbacks=[early_stopping],
                        verbose=1)
y_pred_cnn = cnn_model.predict(X_test_cnn).flatten()
y_pred_cnn = np.maximum(1,np.expm1(y_pred_cnn))
mae_cnn = mean_absolute_error(y_test, y_pred_cnn)
r2_cnn = r2_score(y_test, y_pred_cnn)
print("\n=== CNN ===")
print("CNN 테스트 MAE:", mae_cnn)
print("CNN 테스트 R2 Score:", r2_cnn)

# %%
##############################################
# 4. MLP 모델 학습 및 평가
##############################################
input_shape_mlp = (X_train_transformed.shape[1],)
inputs_mlp = Input(shape=input_shape_mlp)
x = Dense(MLP_PARAMS['dense_units1'], activation='relu')(inputs_mlp)
x = Dropout(MLP_PARAMS['dropout_rate'])(x)
x = Dense(MLP_PARAMS['dense_units2'], activation='relu')(x)
x = Dropout(MLP_PARAMS['dropout_rate'])(x)
outputs_mlp = Dense(1)(x)
mlp_model = Model(inputs_mlp, outputs_mlp)
mlp_model.compile(optimizer='adam', loss='mae')
history_mlp = mlp_model.fit(X_train_transformed, y_train,
                            epochs=MLP_PARAMS['train_epochs'],
                            batch_size=MLP_PARAMS['batch_size'],
                            validation_data=(X_test_transformed, y_test),
                            callbacks=[early_stopping],
                            verbose=1)
y_pred_mlp = mlp_model.predict(X_test_transformed).flatten()
mae_mlp = mean_absolute_error(y_test, y_pred_mlp)
r2_mlp = r2_score(y_test, y_pred_mlp)
print("\n=== MLP ===")
print("MLP 테스트 MAE:", mae_mlp)
print("MLP 테스트 R2 Score:", r2_mlp)

# %%
##############################################
# 5. LSTM 모델 학습 및 평가
##############################################
X_train_lstm = np.expand_dims(X_train_transformed, axis=1)  # (samples, 1, features)
X_test_lstm = np.expand_dims(X_test_transformed, axis=1)
input_shape_lstm = (X_train_lstm.shape[1], X_train_lstm.shape[2])
inputs_lstm = Input(shape=input_shape_lstm)
x = LSTM(LSTM_PARAMS['lstm_units1'], return_sequences=True)(inputs_lstm)
x = Dropout(LSTM_PARAMS['dropout_rate'])(x)
x = LSTM(LSTM_PARAMS['lstm_units2'])(x)
x = Dropout(LSTM_PARAMS['dropout_rate'])(x)
outputs_lstm = Dense(1)(x)
lstm_model = Model(inputs_lstm, outputs_lstm)
lstm_model.compile(optimizer='adam', loss='mae')
history_lstm = lstm_model.fit(X_train_lstm, np.log1p(y_train),
                              epochs=LSTM_PARAMS['train_epochs'],
                              batch_size=LSTM_PARAMS['batch_size'],
                              validation_data=(X_test_lstm, np.log1p(y_test)),
                              callbacks=[early_stopping],
                              verbose=1)
y_pred_lstm = lstm_model.predict(X_test_lstm).flatten()
y_pred_lstm = np.maximum(1,np.expm1(y_pred_lstm))
mae_lstm = mean_absolute_error(y_test, y_pred_lstm)
r2_lstm = r2_score(y_test, y_pred_lstm)
print("\n=== LSTM ===")
print("LSTM 테스트 MAE:", mae_lstm)
print("LSTM 테스트 R2 Score:", r2_lstm)

# %%
##############################################
# 6. LGBM 모델 학습 및 평가
##############################################
lgb_model = lgb.LGBMRegressor(**LGBM_PARAMS)
lgb_model.fit(X_train_transformed, np.log1p(y_train))
y_pred_lgb = lgb_model.predict(X_test_transformed)
y_pred_lgb = np.maximum(1,np.expm1(y_pred_lgb))
mae_lgb = mean_absolute_error(y_test, y_pred_lgb)
r2_lgb = r2_score(y_test, y_pred_lgb)
print("\n=== LGBM ===")
print("LGBM 테스트 MAE:", mae_lgb)
print("LGBM 테스트 R2 Score:", r2_lgb)

# %%
##############################################
# 7. SVR 모델 학습 및 평가
##############################################
svr_model = SVR(**SVR_PARAMS)
svr_model.fit(X_train_transformed, np.log1p(y_train))
y_pred_svr = svr_model.predict(X_test_transformed)
y_pred_svr = np.maximum(1,np.expm1(y_pred_svr))
mae_svr = mean_absolute_error(y_test, y_pred_svr)
r2_svr = r2_score(y_test, y_pred_svr)
print("\n=== SVR ===")
print("SVR 테스트 MAE:", mae_svr)
print("SVR 테스트 R2 Score:", r2_svr)

# %%
##############################################
# 8. 모델 성능 및 무작위 샘플 예측 비교
##############################################
result_df = pd.DataFrame({
    "Model": ["XGBoost", "CNN", "MLP", "LSTM", "LGBM", "SVR"],
    "MAE": [mae_xgb, mae_cnn, mae_mlp, mae_lstm, mae_lgb, mae_svr],
    "R2 Score": [r2_xgb, r2_cnn, r2_mlp, r2_lstm, r2_lgb, r2_svr]
})
print("\n=== Model Performance ===")
print(result_df)

np.random.seed(RANDOM_STATE)
sample_indices = np.random.choice(len(y_test), size=10, replace=False)
comparison_df = pd.DataFrame({
    "Actual Age": y_test.values[sample_indices],
    "XGBoost Prediction": y_pred_xgb[sample_indices],
    "CNN Prediction": y_pred_cnn[sample_indices],
    "MLP Prediction": y_pred_mlp[sample_indices],
    "LSTM Prediction": y_pred_lstm[sample_indices],
    "LGBM Prediction": y_pred_lgb[sample_indices],
    "SVR Prediction": y_pred_svr[sample_indices]
})
print("\n=== Random Sample Predictions vs. Actual ===")
print(comparison_df)

# %%
from sklearn.ensemble import VotingRegressor
##############################################
# 9. 테스트 성능
##############################################
sample_indices = np.random.choice(len(y_test), size=10, replace=False)
comparison_df = pd.DataFrame({
    "Actual Age": y_test.values[sample_indices],
    "XGBoost Prediction": y_pred_xgb[sample_indices],
    "CNN Prediction": y_pred_cnn[sample_indices],
    "MLP Prediction": y_pred_mlp[sample_indices],
    "LSTM Prediction": y_pred_lstm[sample_indices],
    "LGBM Prediction": y_pred_lgb[sample_indices],
    "SVR Prediction": y_pred_svr[sample_indices]

})
print("\n=== Random Sample Predictions vs. Actual ===")
print(comparison_df)

# %%
y_test_pred_xgb = xgb_model.predict(test_transformed)
y_test_pred_xgb = np.maximum(1,np.expm1(y_test_pred_xgb))

y_test_pred = np.round(y_test_pred_xgb).astype(int)

submission_df = pd.read_csv('sample_submission.csv')
submission_df
submission_df['Age'] = y_test_pred
submission_df.to_csv('submission_3.csv',index = False)
submission_df.head(20)

# %%



