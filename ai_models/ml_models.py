import pandas as pd
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

# 模擬數據 (Iris = Demo)
data = load_iris()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 模型定義
models = {
    "SVM": SVC(kernel="rbf", probability=True),
    "DecisionTree": DecisionTreeClassifier(max_depth=5),
    "RandomForest": RandomForestClassifier(n_estimators=100),
    "NeuralNet": MLPClassifier(hidden_layer_sizes=(64,32), max_iter=500),
    "GradientBoosting": GradientBoostingClassifier()
}

# 演算法適用性表
applicability = pd.DataFrame([
    ["SVM", "高維、小樣本影像/光譜數據", "二元分類精準", "新鮮/腐敗檢測"],
    ["Decision Tree", "結構化數據（pH、溫度）", "規則清楚", "簡單食品合格判斷"],
    ["Random Forest", "混合數據（感測器+影像）", "抗噪、穩定", "食品等級分類"],
    ["Neural Networks (CNN/RNN)", "大量影像 / 時序數據", "高度非線性", "霉斑檢測、儲存預測"],
    ["Gradient Boosting (XGBoost)", "結構化數據 + 少量影像特徵", "高精度、快", "食品供應鏈風險預測"],
], columns=["演算法", "適合資料類型", "特點", "食品應用案例"])

# 訓練與評估
if __name__ == "__main__":
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        results.append({"Model": name, "Accuracy": acc})

    results_df = pd.DataFrame(results)
    print("📊 各模型準確率比較：")
    print(results_df)
    print("\n📖 演算法適用性表：")
    print(applicability.to_string(index=False))
