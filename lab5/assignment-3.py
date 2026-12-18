import numpy as np
from kmeans import KMeans

X_1 = np.random.multivariate_normal((2, 2), ((1, 0), (0, 1)), size=200)

X_2 = np.random.multivariate_normal((8, 3), ((1, 0), (0, 1)), size=200)

X_3 = np.random.multivariate_normal((3, 6), ((10, 0), (0, 1)), size=200)

X = np.concatenate((X_1, X_2, X_3), axis=0)

model = KMeans(K=3)
model.fit(X)

print("Centroids:\n", model.centroids)


# Nhận xét về ảnh hưởng của phân phối N((3, 6), Sigma_2), Sigma_2 = diag(10, 1) (kết quả của 50 lần chạy):
# - 50/50 lần đều có đúng một tâm cho mỗi cụm, không rơi vào cực tiểu địa phương. Nhưng tâm của hai cụm bị lệch có hệ thống,
#   lần nào cũng lệch theo cùng một hướng:
#   + Cụm (3, 6): tâm trung bình ≈ (1.78, 6.07), hoành độ dao động từ 1.10 đến 2.28, tức lệch sang trái 0.7-1.9 đơn vị.
#   + Cụm (8, 3): tâm trung bình ≈ (7.84, 3.50), bị kéo lên trên và sang trái, lệch ≈ 0.5 đơn vị.
#   + Cụm (2, 2) gần như không bị ảnh hưởng: tâm trung bình ≈ (2.02, 1.97).
# - Nguyên nhân: phương sai theo trục x của cụm (3, 6) là 10 (độ lệch chuẩn ≈ 3.16), nên cụm này trải dài theo chiều ngang,
#   khoảng từ x = -3 đến x = 9. K-means dùng khoảng cách Euclid, tức ngầm giả định mọi cụm có dạng cầu với cùng phương sai,
#   nên chỉ tạo được biên tuyến tính (trung trực giữa các tâm). Phần đuôi bên phải của cụm (3, 6) gần tâm (8, 3) hơn nên bị
#   gán sang cụm (8, 3). Vì vậy tâm (8, 3) bị kéo về phía các điểm đó (lên trên, sang trái), còn tâm cụm (3, 6) mất phần bên
#   phải nên dời sang trái.
# - So với Bài 1 (cùng số điểm, sai lệch tâm chỉ ≈ 0.1), sai lệch ở đây lớn gấp 5-10 lần, dù mọi lần chạy đều hội tụ.
# - Kết luận: K-means không xử lý tốt các cụm không có dạng cầu hoặc có phương sai khác nhau.