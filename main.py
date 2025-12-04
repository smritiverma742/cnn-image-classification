import tensorflow as tf
from src.model import build_cnn
from src.train import train_model
from src.evaluate import evaluate_model
from src.visualize import plot_training, show_misclassified

def load_dataset():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    
    x_train, x_test = x_train/255.0, x_test/255.0
    y_train = y_train.flatten()
    y_test = y_test.flatten()

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train)).batch(64)
    val_ds   = tf.data.Dataset.from_tensor_slices((x_test[:5000], y_test[:5000])).batch(64)
    test_ds  = (x_test[5000:], y_test[5000:])

    return train_ds, val_ds, test_ds, x_test, y_test

def main():
    class_names = ["airplane","automobile","bird","cat","deer",
                   "dog","frog","horse","ship","truck"]

    train_ds, val_ds, (test_imgs, test_labels), x_test, y_test = load_dataset()

    model = build_cnn((32,32,3), 10)
    print(model.summary())

    history = train_model(model, train_ds, val_ds, epochs=10)

    plot_training(history)

    acc, prec, rec, cm = evaluate_model(model, test_imgs, test_labels)
    print("\nTest Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)
    print("Confusion Matrix:\n", cm)

    show_misclassified(model, x_test[:2000], y_test[:2000], class_names)


if __name__ == "__main__":
    main()
