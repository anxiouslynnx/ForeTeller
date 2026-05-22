from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC # Faster than SVC for large data
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time

def train_and_evaluate(X_train, X_test, y_train, y_test):
    # 1. Check data size - if it's massive, sample it for training speed
    if len(X_train) > 30000:
        import numpy as np
        indices = np.random.choice(len(X_train), 10000, replace=False)
        X_train_fast = X_train[indices]
        y_train_fast = y_train.iloc[indices] if hasattr(y_train, 'iloc') else y_train[indices]
    else:
        X_train_fast, y_train_fast = X_train, y_train

    models = {
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1), # n_jobs=-1 uses all CPU cores
        
        # LinearSVC is MUCH faster than SVC(kernel='rbf') for large datasets
        "SVM": CalibratedClassifierCV(LinearSVC(dual=False, max_iter=1000, tol=1e-3)), 
        
        # Reducing max_iter and using a slightly smaller hidden layer
        "ANN": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=100, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        start_time = time.time()
        model.fit(X_train_fast, y_train_fast)
        end_time = time.time()
        
        preds = model.predict(X_test)
        
        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "f1": f1_score(y_test, preds),
            "cm": confusion_matrix(y_test, preds),
            "time": round(end_time - start_time, 4)
        }
    
    return results