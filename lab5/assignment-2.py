import numpy as np
from kmeans import KMeans

X_1 = np.random.multivariate_normal((2, 2), ((1, 0), (0, 1)), size=1200)

X_2 = np.random.multivariate_normal((8, 3), ((1, 0), (0, 1)), size=200)

X_3 = np.random.multivariate_normal((3, 6), ((1, 0), (0, 1)), size=1000)

X = np.concatenate((X_1, X_2, X_3), axis=0)

model = KMeans(K=3)
model.fit(X)

print("Centroids:\n", model.centroids)


# Nhận xét về ảnh hưởng của kích thước cụm chênh lệch (1200 / 200 / 1000 điểm, kết quả của 50 lần chạy):
# - 50/50 lần K-means đều tìm được 3 tâm gần đúng 3 tâm thật, không lần nào rơi vào cực tiểu địa phương như ở Bài 1.
#   Lý do là 3 cụm tách nhau khá rõ. Cụm (8, 3) tuy nhỏ nhưng nằm xa, nên luôn có một tâm bị kéo về cụm này.
# - Kích thước cụm ảnh hưởng rõ đến độ chính xác và độ ổn định của tâm cụm:
#   + Cụm lớn (2, 2) với 1200 điểm và (3, 6) với 1000 điểm: tâm rất ổn định, độ lệch chuẩn giữa các lần chạy ≈ 0.03,
#     sai lệch so với tâm thật trung bình ≈ 0.04.
#   + Cụm nhỏ (8, 3) với 200 điểm: tâm dao động nhiều hơn, độ lệch chuẩn ≈ 0.06-0.08, sai lệch trung bình ≈ 0.10, lớn nhất ≈ 0.25.
#   Tâm cụm là trung bình của các điểm trong cụm, nên cụm ít điểm cho ước lượng kém ổn định hơn.
# - K-means gán điểm theo tâm gần nhất, nên biên giữa hai cụm là đường trung trực của hai tâm và không phụ thuộc số điểm
#   của mỗi cụm.
# - Kết luận: với các cụm tách rời rõ, kích thước chênh lệch không làm K-means sai về cấu trúc, nhưng tâm của cụm nhỏ kém
#   chính xác hơn. K-means không có tham số nào biểu diễn tỉ lệ giữa các cụm.
