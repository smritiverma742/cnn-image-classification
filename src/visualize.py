import matplotlib.pyplot as plt
import numpy as np

def plot_training(history):
    plt.figure(figsize=(10,4))
    
    plt.subplot(1,2,1)
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Accuracy over Epochs')
    plt.legend(['train', 'val'])

    plt.subplot(1,2,2)
    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('Loss over Epochs')
    plt.legend(['train', 'val'])

    plt.show()


def show_misclassified(model, images, labels, class_names):
    preds = model.predict(images)
    preds_cls = np.argmax(preds, axis=1)

    wrong_idx = np.where(preds_cls != labels)[0][:9]

    plt.figure(figsize=(8,8))
    for i, idx in enumerate(wrong_idx):
        plt.subplot(3,3,i+1)
        plt.imshow(images[idx])
        plt.title(f"Pred: {class_names[preds_cls[idx]]}\nTrue: {class_names[labels[idx]]}")
        plt.axis('off')

    plt.show()
