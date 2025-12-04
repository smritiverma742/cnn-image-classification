import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

def evaluate_model(model, test_images, test_labels):
    predictions = model.predict(test_images)
    preds = np.argmax(predictions, axis=1)

    acc = accuracy_score(test_labels, preds)
    prec = precision_score(test_labels, preds, average='macro')
    rec = recall_score(test_labels, preds, average='macro')
    cm = confusion_matrix(test_labels, preds)

    return acc, prec, rec, cm
