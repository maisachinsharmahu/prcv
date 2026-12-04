import tensorflow as tf
from sklearn.svm import SVC

tf.random.set_seed(1)
(x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.mnist.load_data()
x_tr, x_te = x_tr / 255.0, x_te / 255.0

svm = SVC(kernel="rbf", gamma="scale", C=5).fit(x_tr[:10000].reshape(10000, -1), y_tr[:10000])
print(f"SVM accuracy: {svm.score(x_te.reshape(len(x_te), -1), y_te) * 100:.2f} %")

cnn = tf.keras.Sequential([
    tf.keras.layers.Input((28, 28, 1)),
    tf.keras.layers.Conv2D(32, 3, activation="relu"), tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"), tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(), tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(10, activation="softmax"),
])
cnn.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
cnn.fit(x_tr[..., None], y_tr, epochs=3, batch_size=128, verbose=0)
print(f"CNN accuracy: {cnn.evaluate(x_te[..., None], y_te, verbose=0)[1] * 100:.2f} %")
