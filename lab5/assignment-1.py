import numpy as np
from kmeans import KMeans

X_1 = np.random.multivariate_normal((2, 2), ((1, 0), (0, 1)), size=200)

X_2 = np.random.multivariate_normal((8, 3), ((1, 0), (0, 1)), size=200)

X_3 = np.random.multivariate_normal((3, 6), ((1, 0), (0, 1)), size=200)

X = np.concatenate((X_1, X_2, X_3), axis=0)

model = KMeans(K=3)
model.fit(X)

print("Centroids:\n", model.centroids)


# Nhận xét về ảnh hưởng của việc khởi tạo tâm ngẫu nhiên (kết quả của 50 lần chạy):
# - 44/50 lần (88%) K-means hội tụ về nghiệm đúng: mỗi tâm thật (2, 2), (8, 3), (3, 6) có đúng một tâm tìm được ở gần,
#   sai lệch trung bình ≈ 0.09, lớn nhất ≈ 0.25 (do dữ liệu sinh ngẫu nhiên khác nhau giữa các lần chạy).
# - 6/50 lần (12%) K-means rơi vào cực tiểu địa phương, các lần đều có cùng một dạng:
#   + 2 tâm cùng nằm trong cụm (8, 3) và chia đôi cụm này, ví dụ [7.01, 2.12] và [8.31, 3.56].
#   + Tâm còn lại nằm ở khoảng (2.5, 4.0), giữa hai cụm (2, 2) và (3, 6), tức là gộp hai cụm này làm một.
# - Nguyên nhân: EM chỉ đảm bảo J giảm dần đến một cực tiểu địa phương, không đảm bảo cực tiểu toàn cục. Khi 2 tâm khởi tạo
#   rơi vào cùng cụm (8, 3), mỗi tâm vẫn "giữ" được một nửa cụm này. Cụm (8, 3) lại ở xa hai cụm còn lại, nên bước E/M không
#   kéo được tâm nào sang (2, 2) hoặc (3, 6). Thuật toán dừng vì tâm không còn thay đổi, dù kết quả sai.
# - Ngoài ra, thứ tự nhãn của các cụm thay đổi giữa các lần chạy (cùng một cụm thật có thể là cụm 0, 1 hoặc 2).
# - Kết luận: kết quả của K-means phụ thuộc vào cách khởi tạo tâm. Nên chạy nhiều lần với các khởi tạo khác nhau và chọn
#   nghiệm có J nhỏ nhất, hoặc khởi tạo các tâm xa nhau (k-means++).
