from svm import SVM
from sklearn.svm import SVC
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
import pandas as pd

if __name__ == "__main__":
    train = pd.read_csv("lab_ds102/lab4/data/train_worldbank.csv")
    test = pd.read_csv("lab_ds102/lab4/data/test_worldbank.csv")

    features = [
        'tong_gdp', 'ty_le_lam_phat', 'ty_le_that_nghiep', 'ty_le_thuong_mai_tren_gdp', 'ty_le_fdi_tren_gdp',
        'dan_so', 'ty_le_dan_so_do_thi', 'tuoi_tho_trung_binh', 'ty_le_tu_vong_tre_so_sinh', 'ty_le_nguoi_dung_internet', 'ty_le_tiep_can_dien',
        'ty_le_nhap_hoc_trung_hoc', 'luong_phat_thai_co2_binh_quan_dau_nguoi'
    ]

    target = "gdp_binh_quan_dau_nguoi"

    # Nhãn: 1 nếu GDP bình quân đầu người > median của tập train, ngược lại -1
    threshold = train[target].median()

    X_train = train[features].to_numpy()
    y_train = np.where(train[target] > threshold, 1, -1)

    X_test = test[features].to_numpy()
    y_test = np.where(test[target] > threshold, 1, -1)

    # SVM tự cài (Assignment 3)
    model = SVM(C = 1, epochs = 100, lr = 0.001)
    model.fit(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)

    # SVM của sklearn (Assignment 4)
    sk_model = SVC(C = 1, kernel = "linear")
    sk_model.fit(X_train, y_train)
    y_hat = sk_model.predict(X_test)
    sk_metrics = {
        "Precision": precision_score(y_test, y_hat),
        "Recall": recall_score(y_test, y_hat),
        "F1": f1_score(y_test, y_hat)
    }

    print(f"{'Metric':<10} {'SVM (NumPy)':>12} {'SVM (sklearn)':>14}")
    for metric in metrics:
        print(f"{metric:<10} {metrics[metric]:>12.4f} {sk_metrics[metric]:>14.4f}")
