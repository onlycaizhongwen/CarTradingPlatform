#!/usr/bin/env python
# coding: utf-8

"""
二手车价格预测 - XGBoost和CatBoost模型融合
按照XGBoost 60% + CatBoost 40%的权重进行融合
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_models():
    """
    加载预训练的XGBoost和CatBoost模型
    """
    print("正在加载预训练模型...")
    
    # 加载XGBoost模型
    xgb_model = xgb.Booster()
    xgb_model.load_model('processed_data/xgboost_enhanced_model.json')
    
    # 加载CatBoost模型
    cat_model = CatBoostRegressor()
    cat_model.load_model('processed_data/fe_catboost_model.cbm')
    
    print("模型加载完成")
    return xgb_model, cat_model

def load_data():
    """
    加载处理后的数据
    """
    print("正在加载处理后的数据...")
    
    # 加载验证集数据
    X_val = joblib.load('processed_data/xgboost_enhanced_X_val.joblib')
    y_val = joblib.load('processed_data/xgboost_enhanced_y_val.joblib')
    
    # 加载CatBoost的验证集数据（特征可能略有不同）
    X_val_cat = joblib.load('processed_data/fe_X_val.joblib')
    
    # 加载测试集数据
    X_test = joblib.load('processed_data/xgboost_enhanced_test_data.joblib')
    test_ids = joblib.load('processed_data/xgboost_enhanced_sale_ids.joblib')
    
    # 加载CatBoost的测试集数据
    X_test_cat = joblib.load('processed_data/fe_test_data.joblib')
    
    # 加载分类特征列表
    cat_features = joblib.load('processed_data/fe_cat_features.joblib')
    
    print("数据加载完成")
    return X_val, y_val, X_val_cat, X_test, test_ids, X_test_cat, cat_features

def blend_predictions(xgb_model, cat_model, X_val, X_val_cat, y_val, X_test, X_test_cat, cat_features):
    """
    融合两个模型的预测结果
    """
    print("正在进行模型预测融合...")
    
    # 创建DMatrix
    dval = xgb.DMatrix(X_val)
    dtest = xgb.DMatrix(X_test)
    
    # 创建CatBoost数据池
    val_pool = Pool(X_val_cat, cat_features=cat_features)
    test_pool = Pool(X_test_cat, cat_features=cat_features)
    
    # XGBoost预测
    xgb_val_pred = xgb_model.predict(dval)
    xgb_test_pred = xgb_model.predict(dtest)
    
    # CatBoost预测
    cat_val_pred = cat_model.predict(val_pool)
    cat_test_pred = cat_model.predict(test_pool)
    
    # 按照权重融合预测结果 (XGBoost 60% + CatBoost 40%)
    blend_val_pred = 0.6 * xgb_val_pred + 0.4 * cat_val_pred
    blend_test_pred = 0.6 * xgb_test_pred + 0.4 * cat_test_pred
    
    print("模型融合完成")
    return blend_val_pred, blend_test_pred, xgb_val_pred, cat_val_pred

def evaluate_model(y_val, blend_val_pred, xgb_val_pred, cat_val_pred):
    """
    评估融合模型性能
    """
    # 计算融合模型评估指标
    blend_mse = mean_squared_error(y_val, blend_val_pred)
    blend_rmse = np.sqrt(blend_mse)
    blend_mae = mean_absolute_error(y_val, blend_val_pred)
    blend_r2 = r2_score(y_val, blend_val_pred)
    
    # 计算XGBoost模型评估指标
    xgb_mse = mean_squared_error(y_val, xgb_val_pred)
    xgb_rmse = np.sqrt(xgb_mse)
    xgb_mae = mean_absolute_error(y_val, xgb_val_pred)
    xgb_r2 = r2_score(y_val, xgb_val_pred)
    
    # 计算CatBoost模型评估指标（需要使用CatBoost的预测值）
    print("\n模型评估结果：")
    print("="*50)
    print("XGBoost模型:")
    print(f"  均方根误差 (RMSE): {xgb_rmse:.2f}")
    print(f"  平均绝对误差 (MAE): {xgb_mae:.2f}")
    print(f"  R2分数: {xgb_r2:.4f}")
    
    print("\n融合模型 (XGBoost 60% + CatBoost 40%):")
    print(f"  均方根误差 (RMSE): {blend_rmse:.2f}")
    print(f"  平均绝对误差 (MAE): {blend_mae:.2f}")
    print(f"  R2分数: {blend_r2:.4f}")
    
    return blend_mae

def save_predictions(test_ids, blend_test_pred):
    """
    保存融合模型的预测结果
    """
    print("\n正在保存融合模型预测结果...")
    
    # 创建提交文件
    submit_data = pd.DataFrame({
        'SaleID': test_ids,
        'price': blend_test_pred
    })
    
    # 保存预测结果
    submit_data.to_csv('blended_model_submit_result.csv', index=False)
    print("融合模型预测结果已保存到 blended_model_submit_result.csv")

def main():
    """
    主函数
    """
    # 加载模型
    xgb_model, cat_model = load_models()
    
    # 加载数据
    X_val, y_val, X_val_cat, X_test, test_ids, X_test_cat, cat_features = load_data()
    
    # 融合预测
    blend_val_pred, blend_test_pred, xgb_val_pred, cat_val_pred = blend_predictions(
        xgb_model, cat_model, X_val, X_val_cat, y_val, X_test, X_test_cat, cat_features)
    
    # 评估模型
    blend_mae = evaluate_model(y_val, blend_val_pred, xgb_val_pred, cat_val_pred)
    
    # 保存预测结果
    save_predictions(test_ids, blend_test_pred)
    
    print(f"\n融合模型在验证集上的MAE: {blend_mae:.2f}")

if __name__ == "__main__":
    main()